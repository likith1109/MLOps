"""Prepare only the isolated local monitoring inputs and private volume leaves.

Host mode verifies the original train file/model manifest read-only, stages a
private copy inside this worktree and installs its reviewed local override.
Container mode is an offline one-shot setup job; it never opens governance or
model state and never changes existing files/directories to bypass permissions.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import os
import sys
import tempfile
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import yaml

LOGGER = logging.getLogger(__name__)


def _private(path: Path, uid: int, gid: int, *, directory: bool) -> None:
    """Require the exact private owner/mode without chmod/chown of existing data."""
    if path.is_symlink() or (not path.is_dir() if directory else not path.is_file()):
        raise ValueError("Unsafe private monitoring path")
    stat = path.stat()
    if (
        stat.st_uid != uid
        or stat.st_gid != gid
        or stat.st_mode & 0o777 != (0o700 if directory else 0o600)
    ):
        raise ValueError("Existing monitoring path needs reviewed owner/private mode")


def private_directory(path: Path, uid: int, gid: int) -> None:
    """Create only one new leaf in an existing parent; reject unsafe existing leaves."""
    if not path.exists() and not path.is_symlink():
        path.mkdir(mode=0o700)
        if (uid, gid) != (os.geteuid(), os.getegid()):
            os.chown(path, uid, gid)
    _private(path, uid, gid, directory=True)


def copy_verified(source: Path, target: Path, expected_sha256: str, uid: int, gid: int) -> None:
    """Verify bytes before writing and create-only; never overwrite a different dataset."""
    data = source.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected_sha256:
        raise ValueError("Approved training checksum mismatch")
    _private(target.parent, uid, gid, directory=True)
    if target.exists() or target.is_symlink():
        _private(target, uid, gid, directory=False)
        if hashlib.sha256(target.read_bytes()).hexdigest() != expected_sha256:
            raise ValueError("Existing monitoring input checksum mismatch")
        return
    descriptor = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(descriptor, "wb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
        if (uid, gid) != (os.geteuid(), os.getegid()):
            os.fchown(stream.fileno(), uid, gid)
    _private(target, uid, gid, directory=False)


def _read(params_path: Path) -> dict:
    """Read the complete local deployment policy, not test or root-only defaults."""
    cfg = yaml.safe_load(params_path.read_text(encoding="utf-8-sig"))
    if (
        cfg["phase2_experiments"]["train_sha256"]
        != cfg["phase3_monitoring"]["reference"]["expected_sha256"]
    ):
        raise ValueError("Monitoring reference approval mismatch")
    return cfg


def host_path(value: str) -> Path:
    """Resolve explicitly provisioned host paths; reject unset environment placeholders."""
    expanded = os.path.expandvars(value)
    if "$" in expanded or not expanded.strip():
        raise ValueError("Required private host path environment variable is unset")
    path = Path(expanded).expanduser()
    if not path.is_absolute():
        raise ValueError("Private host paths must be absolute")
    return path


def prepare_host(params_path: Path) -> None:
    """Stage verified private input and the reviewed override, leaving originals untouched."""
    cfg = _read(params_path)
    deployment = cfg["phase3_local_deployment"]
    root = (params_path.resolve().parent / deployment["project_root"]).resolve()
    if root != Path(__file__).resolve().parents[2]:
        raise ValueError("Host preparation must target this isolated worktree")
    approval = yaml.safe_load(
        (params_path.parent / deployment["approval_params"]).read_text(encoding="utf-8-sig")
    )
    expected = approval["phase2_experiments"]["train_sha256"]
    if cfg["phase2_experiments"]["train_sha256"] != expected:
        raise ValueError("Dataset differs from independent repository approval")
    model = host_path(deployment["host"]["model_bundle"]) / approval["phase2_api"]["manifest_filename"]
    if (
        hashlib.sha256(model.read_bytes()).hexdigest()
        != approval["phase2_api"]["expected_manifest_sha256"]
    ):
        raise ValueError("Private model manifest differs from immutable B0 pin")
    source = host_path(deployment["host"]["training_source"])
    if hashlib.sha256(source.read_bytes()).hexdigest() != expected:
        raise ValueError("Approved training checksum mismatch")
    target = (params_path.parent / deployment["host"]["staged_training"]).absolute()
    if not target.resolve().is_relative_to(root / "runtime"):
        raise ValueError("Staged private input must stay inside this worktree runtime directory")
    (root / "runtime").mkdir(mode=0o700, exist_ok=True)
    private_directory(target.parent, os.geteuid(), os.getegid())
    copy_verified(source, target, expected, os.geteuid(), os.getegid())
    template = (params_path.parent / deployment["compose"]["override_template"]).resolve()
    output = Path(deployment["compose"]["override_output"])
    if output.is_symlink() or (output.exists() and output.stat().st_uid != os.geteuid()):
        raise ValueError("Unsafe local override output")
    with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(template.read_bytes())
    try:
        temporary.chmod(0o644)
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    LOGGER.info(
        "Verified training input and B0 manifest; private input staged; isolated override installed"
    )


def _inside(path: Path, root: Path) -> None:
    """Reject mount-root replacement, symlinks and paths outside the assigned volume."""
    if (
        path.is_symlink()
        or path.resolve() == root.resolve()
        or not path.resolve().is_relative_to(root.resolve())
    ):
        raise ValueError("Monitoring setup path escapes its assigned volume")


def prepare_container(params_path: Path) -> None:
    """Initialize only new private leaves using the actual backend UID/GID configuration."""
    cfg = _read(params_path)
    policy = cfg["phase3_local_deployment"]["container"]
    uid = int(os.environ.get(policy["uid_environment"], policy["runtime_uid"]))
    gid = int(os.environ.get(policy["gid_environment"], policy["runtime_gid"]))
    if uid <= 0 or gid < 0:
        raise ValueError("Monitoring runtime must be non-root")
    state_root = Path(policy["state_volume_root"])
    input_root = Path(policy["input_volume_root"])
    if not state_root.is_dir() or not input_root.is_dir():
        raise ValueError("Project-scoped monitoring volumes must be mounted")
    state = Path(cfg["phase3_monitoring"]["database_path"]).parent
    references = Path(cfg["phase3_monitoring"]["reference"]["reference_dir"])
    target = Path(cfg["phase2_validation"]["train_path"])
    if str(target) != cfg["phase3_monitoring"]["reference"]["dataset_path"]:
        raise ValueError("Train input and reference paths differ")
    for path, root in ((state, state_root), (references, state_root), (target.parent, input_root)):
        _inside(path, root)
    private_directory(state, uid, gid)
    private_directory(references, uid, gid)
    private_directory(target.parent, uid, gid)
    copy_verified(
        Path(policy["training_source"]), target, cfg["phase2_experiments"]["train_sha256"], uid, gid
    )
    LOGGER.info(
        "Verified training input and private monitoring volume leaves prepared for non-root runtime"
    )


def main() -> None:
    """Perform an explicit host or one-shot container preparation, never both implicitly."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--params", required=True, type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--host", action="store_true")
    mode.add_argument("--container", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    (prepare_host if args.host else prepare_container)(args.params)


if __name__ == "__main__":
    main()
