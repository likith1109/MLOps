"""Local deployment policy and file-unit fixtures; never synthetic production references."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import pytest
import yaml

from src.monitoring.config import load_settings
from src.monitoring.drift import load_drift_settings
from src.monitoring.metrics import load_metrics_settings
from src.monitoring.prepare_local_deployment import (
    copy_verified,
    host_path,
    prepare_container,
    private_directory,
)
from src.monitoring.references import load_reference_settings
from src.monitoring.simulation import load_simulation_settings

ROOT = Path(__file__).resolve().parents[2]
PARAMS = ROOT / "configs/phase3-local-demo/params.yaml"


class ComposeLoader(yaml.SafeLoader):
    """Read the already-used Compose override sequence tag without unsafe constructors."""


ComposeLoader.add_constructor("!override", lambda loader, node: loader.construct_sequence(node))


@pytest.fixture
def policy():
    """The actual reviewed deployment policy, never a synthetic cohort substitute."""
    return yaml.safe_load(PARAMS.read_text())


def test_complete_deployment_settings_use_root_approved_train(policy, monkeypatch):
    """Every existing component loader accepts the full config with immutable approval."""
    for name in ("MLOPS_MONITORING_DB", "MLOPS_REFERENCE_DIR"):
        monkeypatch.delenv(name, raising=False)
    approval = yaml.safe_load((ROOT / "params.yaml").read_text(encoding="utf-8-sig"))
    store = load_settings(PARAMS)
    reference = load_reference_settings(PARAMS)
    drift = load_drift_settings(PARAMS)
    simulation = load_simulation_settings(PARAMS)
    metrics = load_metrics_settings(PARAMS)
    assert reference.expected_sha256 == approval["phase2_experiments"]["train_sha256"]
    assert reference.partition == "train" and reference.max_questions is None
    assert reference.dataset_path == Path(policy["phase2_validation"]["train_path"])
    assert store.database_path.parent == reference.reference_dir.parent
    assert store.database_path.is_relative_to(
        Path(policy["phase3_local_deployment"]["container"]["state_volume_root"])
    )
    assert reference.dataset_path.is_relative_to(
        Path(policy["phase3_local_deployment"]["container"]["input_volume_root"])
    )
    assert drift.minimum_sample_size > 0 and simulation.workers == 1
    assert approval["phase2_api"]["expected_model_version"] in metrics.model_versions
    assert (
        policy["phase3_monitoring"]["reference_bindings"] == {}
    )  # No invented model-class distributions.
    assert "tests/" not in str(reference.dataset_path)
    assert not str(store.database_path).startswith("/tmp/")


def test_override_preserves_isolation_and_read_only_inputs(policy):
    override = yaml.load(
        (PARAMS.parent / "compose.override.yaml").read_text(), Loader=ComposeLoader
    )
    base = yaml.safe_load((ROOT / "compose.yaml").read_text())
    backend = override["services"]["backend"]
    setup = override["services"]["monitoring-setup"]
    assert backend["image"] == "interview-backend:phase3demo"
    assert backend["ports"] == ["127.0.0.1:18000:8000"]
    assert (
        backend["environment"]["MLOPS_MONITORING_PARAMS"] == "/etc/interview-monitoring/params.yaml"
    )
    assert (
        backend["environment"]["MLOPS_MONITORING_DB"]
        == policy["phase3_monitoring"]["database_path"]
    )
    assert (
        backend["environment"]["MLOPS_REFERENCE_DIR"]
        == policy["phase3_monitoring"]["reference"]["reference_dir"]
    )
    assert "MLOPS_ADMIN_TOKEN" not in backend["environment"]
    assert (
        base["services"]["backend"]["environment"]["MLOPS_ADMIN_TOKEN"] == "${MLOPS_ADMIN_TOKEN:-}"
    )
    assert any(
        value == "monitoring_inputs:/runtime/monitoring-input:ro" for value in backend["volumes"]
    )
    assert any(
        "params.yaml:/etc/interview-monitoring/params.yaml:ro,Z" in value
        for value in backend["volumes"]
    )
    assert backend["volumes"][0] == "${PHASE3_MODEL_COPY}:/app/${COMPOSE_MODEL_BUNDLE}:ro,Z"
    assert "governance_data:/runtime/governance" in backend["volumes"]
    assert "monitoring_data:/runtime/monitoring" in backend["volumes"]
    assert setup["network_mode"] == "none" and setup["user"] == "0:0"
    assert setup["profiles"] == ["monitoring-setup"]
    assert setup["cap_drop"] == ["ALL"] and set(setup["cap_add"]) == {"CHOWN", "DAC_OVERRIDE"}
    assert not any("governance" in value or "MODEL_COPY" in value for value in setup["volumes"])
    assert "monitoring_inputs:/runtime/monitoring-input" in setup["volumes"]
    assert setup["environment"]["MONITORING_RUNTIME_UID"] == "${COMPOSE_BACKEND_UID:-10001}"
    assert setup["environment"]["MONITORING_RUNTIME_GID"] == "${COMPOSE_BACKEND_GID:-10001}"
    assert override["volumes"] == {"monitoring_inputs": {}}
    for name in ("frontend", "mlops-dashboard", "prometheus", "grafana"):
        assert "environment" not in override["services"][name]


def test_setup_helper_is_packaged_without_private_dataset():
    ignore = (ROOT / ".dockerignore").read_text()
    dockerfile = (ROOT / "src/api/Dockerfile").read_text()
    assert "!src/monitoring/*.py" in ignore
    assert "**/*.parquet" in ignore
    assert "src/monitoring/ /app/src/monitoring/" in dockerfile
    assert not any(
        "train.parquet" in line and line.startswith("COPY") for line in dockerfile.splitlines()
    )
    assert "runtime/" in (ROOT / ".gitignore").read_text()


def test_private_copy_is_create_only_checksum_verified_and_idempotent(tmp_path):
    source = tmp_path / "unit-input"
    source.write_bytes(b"explicit synthetic FILE-unit bytes, not a dataset")
    private = tmp_path / "private"
    private_directory(private, os.geteuid(), os.getegid())
    target = private / "input"
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    copy_verified(source, target, digest, os.geteuid(), os.getegid())
    first = target.stat()
    copy_verified(source, target, digest, os.geteuid(), os.getegid())
    assert target.read_bytes() == source.read_bytes()
    assert target.stat().st_ino == first.st_ino
    assert target.stat().st_mode & 0o777 == 0o600
    assert private.stat().st_mode & 0o777 == 0o700


def test_checksum_failure_never_installs_unapproved_input(tmp_path):
    source = tmp_path / "unit-input"
    source.write_bytes(b"unit-only input")
    private = tmp_path / "private"
    private_directory(private, os.geteuid(), os.getegid())
    target = private / "input"
    with pytest.raises(ValueError, match="checksum"):
        copy_verified(
            source, target, hashlib.sha256(b"other bytes").hexdigest(), os.geteuid(), os.getegid()
        )
    assert not target.exists()


@pytest.mark.parametrize("kind", ["permissive", "symlink"])
def test_setup_does_not_repair_or_follow_existing_unsafe_paths(tmp_path, kind):
    target = tmp_path / "private"
    if kind == "permissive":
        target.mkdir(mode=0o755)
    else:
        other = tmp_path / "other"
        other.mkdir(mode=0o700)
        target.symlink_to(other, target_is_directory=True)
    before = target.lstat()
    with pytest.raises(ValueError, match="monitoring"):
        private_directory(target, os.geteuid(), os.getegid())
    assert target.lstat().st_mode == before.st_mode


def test_existing_different_input_is_never_overwritten(tmp_path):
    source = tmp_path / "unit-input"
    source.write_bytes(b"new FILE-unit bytes")
    private = tmp_path / "private"
    private_directory(private, os.geteuid(), os.getegid())
    target = private / "input"
    target.write_bytes(b"old FILE-unit bytes")
    target.chmod(0o600)
    with pytest.raises(ValueError, match="checksum"):
        copy_verified(
            source,
            target,
            hashlib.sha256(source.read_bytes()).hexdigest(),
            os.geteuid(),
            os.getegid(),
        )
    assert target.read_bytes() == b"old FILE-unit bytes"


def test_container_setup_scopes_permissions_and_preserves_other_state(
    policy, tmp_path, monkeypatch
):
    """A file-unit fixture tests volume layout; actual references are validated separately."""
    state = tmp_path / "state"
    inputs = tmp_path / "inputs"
    state.mkdir()
    inputs.mkdir()
    unrelated = state / "existing-state"
    unrelated.write_bytes(b"existing metadata")
    before = unrelated.stat()
    source = tmp_path / "unit-input"
    source.write_bytes(b"explicit FILE-unit fixture, not monitoring reference rows")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    policy["phase2_experiments"]["train_sha256"] = digest
    policy["phase2_validation"]["train_path"] = str(inputs / "isolated" / "train.parquet")
    monitor = policy["phase3_monitoring"]
    monitor["reference"].update(
        expected_sha256=digest,
        dataset_path=policy["phase2_validation"]["train_path"],
        reference_dir=str(state / "isolated" / "references"),
    )
    monitor["database_path"] = str(state / "isolated" / "predictions.sqlite3")
    container = policy["phase3_local_deployment"]["container"]
    container.update(
        training_source=str(source), input_volume_root=str(inputs), state_volume_root=str(state)
    )
    uid = os.geteuid() or container["runtime_uid"]
    monkeypatch.setenv(container["uid_environment"], str(uid))
    monkeypatch.setenv(container["gid_environment"], str(os.getegid()))
    params = tmp_path / "params.yaml"
    params.write_text(yaml.safe_dump(policy))
    prepare_container(params)
    prepare_container(params)
    assert Path(policy["phase2_validation"]["train_path"]).read_bytes() == source.read_bytes()
    assert (state / "isolated").stat().st_mode & 0o777 == 0o700
    assert (state / "isolated" / "references").stat().st_mode & 0o777 == 0o700
    assert (
        unrelated.stat().st_mode == before.st_mode
        and unrelated.read_bytes() == b"existing metadata"
    )
    assert not Path(monitor["database_path"]).exists()  # Only runtime creates the DB.
    monitor["reference"]["reference_dir"] = str(tmp_path / "outside")
    params.write_text(yaml.safe_dump(policy))
    with pytest.raises(ValueError, match="volume"):
        prepare_container(params)


@pytest.mark.parametrize("value", ["${PHASE3_UNSET_PATH}", "", "relative/model"])
def test_private_host_paths_fail_closed(value, monkeypatch):
    """Missing path configuration cannot silently select a workstation fallback."""
    monkeypatch.delenv("PHASE3_UNSET_PATH", raising=False)
    with pytest.raises(ValueError):
        host_path(value)


def test_private_host_paths_expand_environment(tmp_path, monkeypatch):
    """Teammates supply their own absolute private paths without source edits."""
    monkeypatch.setenv("PHASE3_TEST_HOST_PATH", str(tmp_path))
    assert host_path("${PHASE3_TEST_HOST_PATH}/bundle") == tmp_path / "bundle"


def test_shared_template_has_only_portable_private_path_placeholders(policy):
    """The public handoff cannot embed a teammate's private workstation paths."""
    host = policy["phase3_local_deployment"]["host"]
    assert host["training_source"] == "${PHASE3_TRAINING_SOURCE}"
    assert host["model_bundle"] == "${PHASE3_MODEL_COPY}"
    text = (PARAMS.parent / "environment.example").read_text()
    assert "PHASE3_TRAINING_SOURCE=/absolute/path/" in text
    assert "PHASE3_MODEL_COPY=/absolute/path/" in text
    assert "/home/" not in text
    assert "GRAFANA_URL=http://localhost:13000" in text
    assert "PROMETHEUS_URL=http://localhost:19090" in text
