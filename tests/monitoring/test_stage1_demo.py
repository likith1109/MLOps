"""Standalone demo has real routes and explicit degraded state, never fake inference."""

from pathlib import Path

import yaml
from fastapi.testclient import TestClient

from src.monitoring.demo import create_demo_app


def test_standalone_demo_fail_closed_and_no_inference(reference_settings, tmp_path, monkeypatch):
    data = yaml.safe_load(Path(__file__).with_name("stage1_params.yaml").read_text())
    data["phase2_experiments"]["train_sha256"] = reference_settings.expected_sha256
    reference = data["phase3_monitoring"]["reference"]
    reference["expected_sha256"] = reference_settings.expected_sha256
    data["phase3_monitoring"]["database_path"] = str(tmp_path / "demo-private" / "events.sqlite3")
    params = tmp_path / "params.yaml"
    params.write_text(yaml.safe_dump(data))
    monkeypatch.setenv("MLOPS_ADMIN_TOKEN", "test-only-secret")
    app = create_demo_app(params)
    with TestClient(app) as client:
        assert client.get("/monitoring/status").status_code == 401
        auth = {"Authorization": "Bearer test-only-secret"}
        status = client.get("/monitoring/status", headers=auth)
        assert status.status_code == 200
        assert status.json()["model_version"] is None
        assert status.json()["data_drift_status"] == "unavailable"
        response = client.post(
            "/monitoring/run-normal", headers=auth, json={"batch_size": 100, "seed": 42}
        )
        assert response.status_code == 503
        assert client.get("/monitoring/predictions", headers=auth).json()["total"] == 0
        assert client.get("/monitoring/history", headers=auth).json()["total"] == 0
        assert client.post("/monitoring/reset", headers=auth).status_code == 200
