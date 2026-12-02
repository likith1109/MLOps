"""Protected scraping, actual exposition and no changes to Phase 2 validation."""

from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.monitoring.metrics import MetricsUnavailable
from src.monitoring.metrics_demo import create_metrics_demo_app
from src.monitoring.metrics_routes import create_metrics_router

from .test_metrics import metric_environment as metric_environment
from .test_metrics import metric_settings as metric_settings
from .test_metrics import values

TOKEN = "explicit-unit-fixture-secret-not-a-deployment-credential"
AUTH = {"Authorization": "Bearer " + TOKEN}


@pytest.fixture
def client(metric_environment):
    exporter, _ = metric_environment
    app = FastAPI()
    app.include_router(create_metrics_router(exporter, token_provider=lambda: TOKEN))
    with TestClient(app) as client:
        yield client


@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"Authorization": "Bearer wrong"},
        {"Authorization": "Basic abc"},
        {"Authorization": "Bearer"},
    ],
)
def test_authorize_before_parsing(client, headers):
    response = client.request(
        "GET", "/metrics?model_version=untrusted", headers=headers, content=b"PRIVATE_INVALID_JSON"
    )
    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"
    assert response.json()["detail"]["code"] == "authentication_required"
    assert "PRIVATE" not in response.text


def test_exposition_type_and_scrapes_never_count_as_inference(client, metric_environment):
    exporter, _ = metric_environment
    for _ in range(3):
        response = client.get("/metrics", headers=AUTH)
        assert response.status_code == 200
        assert response.headers["content-type"] == exporter.content_type
        assert response.headers["cache-control"] == "no-store"
        assert "interview_monitoring_ready 1.0" in response.text
    assert values(exporter, "interview_predictions_total") == []
    assert values(exporter, "interview_prediction_errors_total") == []


@pytest.mark.parametrize(
    "path,body",
    [
        ("/metrics?limit=50", b""),
        ("/metrics?source=user", b""),
        ("/metrics", b"{}"),
        ("/metrics", b"private"),
    ],
)
def test_metrics_has_no_query_or_body(client, path, body):
    response = client.request("GET", path, headers=AUTH, content=body)
    assert response.status_code == 422
    assert response.json() == {
        "detail": {"code": "invalid_request", "message": "Request validation failed."}
    }


def test_missing_secret_fails_closed(metric_environment, monkeypatch):
    exporter, _ = metric_environment
    monkeypatch.delenv("MLOPS_ADMIN_TOKEN", raising=False)
    app = FastAPI()
    app.include_router(create_metrics_router(exporter))
    with TestClient(app) as client:
        assert client.get("/metrics", headers=AUTH).status_code == 401


def test_render_failure_is_sanitized(client, metric_environment):
    exporter, _ = metric_environment
    with patch.object(exporter, "render", side_effect=MetricsUnavailable("private-filepath")):
        response = client.get("/metrics", headers=AUTH)
    assert response.status_code == 503
    assert response.json()["detail"]["code"] == "service_unavailable"
    assert "private-filepath" not in response.text


def test_metrics_demo_has_no_fake_runtime_predictions_or_job_recovery(tmp_path, monkeypatch):
    from src.monitoring.config import load_settings
    from src.monitoring.schemas import SimulationJob
    from src.monitoring.storage import SQLiteStore

    base = yaml.safe_load(Path(__file__).with_name("params.yaml").read_text())
    metric = yaml.safe_load(Path(__file__).with_name("metrics_params.yaml").read_text())
    base["phase3_monitoring"]["metrics"] = metric["phase3_monitoring"]["metrics"]
    params = tmp_path / "params.yaml"
    params.write_text(yaml.safe_dump(base))
    store = SQLiteStore(load_settings(params))
    store.initialize()
    job = SimulationJob(
        run_id="existing-real-job-fixture",
        status="queued",
        processed=0,
        total=1,
        model_version="1.0.0",
        result_id=None,
        error_code=None,
    )
    store.insert_job(
        job, source="simulation_normal", scenario=None, seed=42, created_at="2026-12-01T00:00:00Z"
    )
    monkeypatch.setenv("MLOPS_ADMIN_TOKEN", TOKEN)
    with TestClient(create_metrics_demo_app(params)) as client:
        response = client.get("/metrics", headers=AUTH)
        assert response.status_code == 200
        assert "interview_monitoring_ready 0.0" in response.text
        assert "interview_active_model{" not in response.text
        assert "interview_predictions_total{" not in response.text
        assert store.get_job(job.run_id).status == "queued"


def test_mounting_metrics_preserves_actual_predict_validation(metric_environment, tmp_path, monkeypatch):
    from src.api.app import create_app, read_settings

    exporter, _ = metric_environment
    app = create_app(replace(read_settings(), bundle=tmp_path / "unavailable-private-bundle"))
    monkeypatch.setenv("MLOPS_ADMIN_TOKEN", TOKEN)
    app.dependency_overrides[app.state.metrics_provider] = lambda: exporter
    with TestClient(app) as client:
        response = client.post("/predict", json={"candidate_answer": "private-answer"})
        assert response.status_code == 422
        assert isinstance(response.json()["detail"], list)
        assert "private-answer" not in response.text
        assert client.get("/metrics", headers=AUTH).status_code == 200
