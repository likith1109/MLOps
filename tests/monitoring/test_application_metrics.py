"""Actual app-factory metrics integration; predictor fixtures are not model results."""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient
from prometheus_client.parser import text_string_to_metric_families
from test_phase3_prediction_handoff import FixturePredictor

from src.api import app as api
from src.monitoring.metrics_routes import create_metrics_router
from src.monitoring.references import ReferenceSettings

TOKEN = "test-only-application-metrics-credential"
AUTH = {"Authorization": "Bearer " + TOKEN}


@pytest.fixture
def app_environment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> FixturePredictor:
    """Isolate governance/config and reuse the existing explicit predictor fixture."""
    for name in (
        "MLOPS_MONITORING_PARAMS",
        "MLOPS_DEMO_MONITORING_PARAMS",
        "MLOPS_MONITORING_DB",
        "MLOPS_REFERENCE_DIR",
        "INTERVIEW_MODEL_CATALOG",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("MLOPS_GOVERNANCE_DB", str(tmp_path / "governance.sqlite3"))
    monkeypatch.setenv("MLOPS_ADMIN_TOKEN", TOKEN)
    predictor = FixturePredictor()
    monkeypatch.setattr(api, "load_predictor", lambda *args: predictor)
    return predictor


def metric_value(response, name: str, **labels: str) -> float:
    """Parse real Prometheus exposition and require the exact requested series."""
    matches = [
        sample.value
        for family in text_string_to_metric_families(response.text)
        for sample in family.samples
        if sample.name == name and sample.labels == labels
    ]
    assert len(matches) == 1
    return matches[0]


def configure_monitoring(
    reference_settings: ReferenceSettings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Use a checksum-verified synthetic train fixture and private test-only storage."""
    directory = reference_settings.dataset_path.parent
    config = yaml.safe_load(Path(__file__).with_name("stage1_params.yaml").read_text())
    config["phase2_validation"]["train_path"] = str(reference_settings.dataset_path)
    config["phase2_experiments"]["train_sha256"] = reference_settings.expected_sha256
    config["phase3_monitoring"]["reference"].update(
        expected_sha256=reference_settings.expected_sha256,
        dataset_path=str(reference_settings.dataset_path),
    )
    metrics = yaml.safe_load(Path(__file__).with_name("metrics_params.yaml").read_text())
    config["phase3_monitoring"]["metrics"] = metrics["phase3_monitoring"]["metrics"]
    path = directory / "application-params.yaml"
    path.write_text(yaml.safe_dump(config))
    monkeypatch.setenv("MLOPS_MONITORING_PARAMS", str(path))


def test_actual_application_exports_authenticated_metrics_and_observations(
    app_environment: FixturePredictor,
    reference_settings: ReferenceSettings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """App startup exposes one route and keeps the existing inference/logging hooks."""
    configure_monitoring(reference_settings, monkeypatch)
    application = api.create_app()
    assert "/metrics" in application.openapi()["paths"]
    with TestClient(application) as client:
        assert client.get("/health").json()["model_ready"] is True
        assert client.get("/metrics").status_code == 401
        denied = client.get("/metrics", headers={"Authorization": "Bearer wrong"})
        assert denied.status_code == 401
        assert denied.headers["www-authenticate"] == "Bearer"
        initial = client.get("/metrics", headers=AUTH)
        assert initial.status_code == 200
        assert initial.headers["content-type"].startswith("text/plain;")
        assert metric_value(initial, "interview_active_model", model_version="1.0.0") == 1
        assert metric_value(initial, "interview_monitoring_ready") == 1
        prediction = client.post(
            "/predict", json=api.load_params()["phase2_api"]["example_request"]
        )
        assert prediction.status_code == 200
        actual = prediction.json()
        assert app_environment.calls == 1
        observed = client.get("/metrics", headers=AUTH)
        assert (
            metric_value(
                observed,
                "interview_predictions_total",
                model_version=actual["model_version"],
                predicted_quality=actual["predicted_quality"],
                source="user",
            )
            == 1
        )
        assert (
            metric_value(
                observed,
                "interview_inference_duration_seconds_count",
                model_version=actual["model_version"],
                source="user",
            )
            == 1
        )
        records = client.get("/monitoring/predictions", headers=AUTH).json()
        assert records["total"] == 1
        assert records["items"][0]["model_version"] == actual["model_version"]
        assert records["items"][0]["predicted_quality"] == actual["predicted_quality"]
        assert (
            metric_value(
                client.get("/metrics", headers=AUTH),
                "interview_predictions_total",
                model_version=actual["model_version"],
                predicted_quality=actual["predicted_quality"],
                source="user",
            )
            == 1
        )
        assert app_environment.calls == 1
    # Re-entering lifespan must not append a second metrics route or exporter.
    with TestClient(application) as client:
        assert client.get("/metrics", headers=AUTH).status_code == 200
        assert client.get("/metrics?source=user", headers=AUTH).status_code == 422
    # The pinned FastAPI version stores included routers hierarchically. Use
    # public OpenAPI generation rather than assuming a flattened routes list.
    application.openapi_schema = None
    with warnings.catch_warnings(record=True) as emitted:
        warnings.simplefilter("always", UserWarning)
        assert "/metrics" in application.openapi()["paths"]
    assert not any("Duplicate Operation ID" in str(item.message) for item in emitted)


@pytest.mark.parametrize("startup", ["unconfigured", "failed"])
def test_missing_monitoring_never_hides_route_or_bypasses_auth(
    app_environment: FixturePredictor,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    startup: str,
) -> None:
    """Optional monitoring failure returns 503 after auth, while inference survives."""
    if startup == "failed":
        monkeypatch.setenv("MLOPS_MONITORING_PARAMS", str(tmp_path / "missing-config.yaml"))
    application = api.create_app()
    with TestClient(application) as client:
        assert client.get("/metrics").status_code == 401
        assert client.get("/metrics", headers={"Authorization": "Bearer wrong"}).status_code == 401
        unavailable = client.get("/metrics", headers=AUTH)
        assert unavailable.status_code == 503
        assert unavailable.json()["detail"]["code"] == "service_unavailable"
        assert "missing-config" not in unavailable.text
        assert client.get("/health").json()["model_ready"] is True
        assert (
            client.post(
                "/predict", json=api.load_params()["phase2_api"]["example_request"]
            ).status_code
            == 200
        )
        assert app_environment.calls == 1
        monkeypatch.delenv("MLOPS_ADMIN_TOKEN")
        assert client.get("/metrics", headers=AUTH).status_code == 401


def test_mounting_metrics_does_not_import_optional_prometheus_vendor(
    app_environment: FixturePredictor,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The minimal inference environment can expose an authenticated degraded route."""
    monkeypatch.setitem(sys.modules, "prometheus_client", None)
    application = api.create_app()
    with TestClient(application) as client:
        assert client.get("/metrics").status_code == 401
        assert client.get("/metrics", headers=AUTH).status_code == 503
        assert client.get("/health").json()["model_ready"] is True


def test_provider_requires_exactly_one_dependency() -> None:
    """Reject ambiguous/missing construction dependencies without changing auth."""
    with pytest.raises(ValueError, match="exactly one"):
        create_metrics_router()
    with pytest.raises(ValueError, match="exactly one"):
        create_metrics_router(object(), metrics_provider=lambda: None)
