"""Verify the real local B0 app and approved reference using temporary state only."""

from __future__ import annotations

import argparse
import json
import logging
import os
import secrets
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import yaml

from src.monitoring.prepare_local_deployment import host_path, private_directory

LOGGER = logging.getLogger(__name__)


def _value(text: str, name: str, labels: dict[str, str]) -> float:
    """Read exactly one actual exported observation, without inventing a number."""
    from prometheus_client.parser import text_string_to_metric_families

    values = [
        sample.value
        for family in text_string_to_metric_families(text)
        for sample in family.samples
        if sample.name == name and sample.labels == labels
    ]
    if len(values) != 1:
        raise ValueError("Expected exactly one actual monitoring observation")
    return values[0]


def validate(params_path: Path) -> dict:
    """Load the real verified B0 and exercise the authoritative application in isolation."""
    from fastapi.testclient import TestClient

    cfg = yaml.safe_load(params_path.read_text())
    deployment = cfg["phase3_local_deployment"]
    approval = yaml.safe_load(
        (params_path.parent / deployment["approval_params"]).read_text(encoding="utf-8-sig")
    )
    if approval["phase3_governance"]["registry_sync_targets"]:
        raise ValueError("Local validation requires Registry synchronization disabled")
    work = (params_path.parent / deployment["host"]["validation_directory"]).resolve()
    private_directory(work, os.geteuid(), os.getegid())
    with tempfile.TemporaryDirectory(dir=work) as directory:
        temporary = Path(directory)
        return _application_check(cfg, approval, deployment, params_path, temporary, TestClient)


def _application_check(
    cfg: dict,
    approval: dict,
    deployment: dict,
    params_path: Path,
    temporary: Path,
    client_type: type,
) -> dict:
    """Translate deployment mounts to approved host inputs without changing any live state."""
    staged = (params_path.parent / deployment["host"]["staged_training"]).resolve()
    monitoring = cfg["phase3_monitoring"]
    cfg["phase2_validation"]["train_path"] = str(staged)
    monitoring["reference"]["dataset_path"] = str(staged)
    monitoring["database_path"] = str(temporary / Path(monitoring["database_path"]).name)
    monitoring["reference"]["reference_dir"] = str(
        temporary / Path(monitoring["reference"]["reference_dir"]).name
    )
    local_params = temporary / params_path.name
    local_params.write_text(yaml.safe_dump(cfg))
    environment = {
        "INTERVIEW_MODEL_BUNDLE": str(host_path(deployment["host"]["model_bundle"])),
        "INTERVIEW_MODEL_CATALOG": "",
        "MLOPS_GOVERNANCE_DB": str(
            temporary / Path(approval["phase3_governance"]["database"]).name
        ),
        "MLOPS_MONITORING_PARAMS": str(local_params),
        "MLOPS_MONITORING_DB": monitoring["database_path"],
        "MLOPS_REFERENCE_DIR": monitoring["reference"]["reference_dir"],
        "MLOPS_ADMIN_TOKEN": secrets.token_urlsafe(),
        "MLOPS_ADMIN_SERVICE_ID": "isolated-monitoring-validation",
    }
    with patch.dict(os.environ, environment):
        from src.api.app import create_app, read_settings
        from src.monitoring.drift import DriftAssessor, load_drift_settings
        from src.monitoring.references import (
            bind_model_reference,
            load_reference_settings,
            prepare_reference,
        )

        application = create_app(read_settings())
        with client_type(application) as client:
            headers = {"Authorization": "Bearer " + environment["MLOPS_ADMIN_TOKEN"]}
            if client.get("/health").json()["model_ready"] is not True:
                raise ValueError("Verified B0 runtime did not initialize")
            if (
                client.get("/metrics").status_code != 401
                or client.get("/monitoring/status").status_code != 401
            ):
                raise ValueError("Administrator authentication must remain enforced")
            status = client.get("/monitoring/status", headers=headers)
            exposition = client.get("/metrics", headers=headers)
            if status.status_code != 200 or exposition.status_code != 200:
                raise ValueError("Actual monitoring binding did not initialize")
            runtime = application.state.capture_runtime()
            ref_settings = load_reference_settings(local_params)
            vocabulary, reference = prepare_reference(ref_settings)
            bound = bind_model_reference(
                reference,
                model_version=runtime.model_version,
                runtime_manifest_sha256=runtime.manifest_sha256,
            )
            if status.json()["reference_dataset_id"] != bound.reference_id:
                raise ValueError("Runtime-bound reference identity mismatch")
            prediction = client.post("/predict", json=approval["phase2_api"]["example_request"])
            prediction.raise_for_status()
            actual = prediction.json()
            records = client.get("/monitoring/predictions", headers=headers).json()
            if (
                records["total"] != 1
                or records["items"][0]["model_version"] != actual["model_version"]
            ):
                raise ValueError("Prediction monitoring attribution mismatch")
            metrics = application.state.metrics_provider()
            events = metrics.store.read_prediction_window(
                model_version=runtime.model_version,
                source="user",
                feature_schema_version=monitoring["feature_schema_version"],
                limit=monitoring["drift"]["window_size"],
            )
            assessment = DriftAssessor(
                load_drift_settings(local_params), ref_settings.reference_dir
            ).assess_and_persist(
                metrics.store,
                bound,
                events,
                model_version=runtime.model_version,
                runtime_manifest_sha256=runtime.manifest_sha256,
                vocabulary_digest=vocabulary.vocabulary_digest,
            )
            observed = client.get("/metrics", headers=headers)
            observed.raise_for_status()
            labels = {
                "model_version": actual["model_version"],
                "predicted_quality": actual["predicted_quality"],
                "source": "user",
            }
            count = _value(observed.text, "interview_predictions_total", labels)
            active = _value(
                observed.text, "interview_active_model", {"model_version": actual["model_version"]}
            )
            ready = _value(observed.text, "interview_monitoring_ready", {})
            if count != records["total"] or ready != 1 or active != 1:
                raise ValueError("Actual exporter counters/readiness mismatch")
            return {
                "scope": "local real-B0 application; temporary state; not Docker",
                "reference_rows": len(reference.features),
                "dataset_sha256": reference.dataset_sha256,
                "reference_id": bound.reference_id,
                "model_version": actual["model_version"],
                "predicted_quality": actual["predicted_quality"],
                "prediction_observations": count,
                "monitoring_ready": ready,
                "metrics_http_status": observed.status_code,
                "status_http_status": status.status_code,
                "data_drift_status": assessment.data_drift_status,
                "prediction_drift_status": assessment.prediction_drift_status,
            }


def main() -> None:
    """Run only the temporary local verification; never recreate containers or promote models."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--params", required=True, type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    LOGGER.info(
        "real_local_monitoring_validation %s", json.dumps(validate(args.params), sort_keys=True)
    )


if __name__ == "__main__":
    main()
