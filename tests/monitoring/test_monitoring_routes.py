"""Every secure monitoring route, strict validation and unchanged Phase 2 handlers."""

from dataclasses import replace
from datetime import datetime, timedelta, timezone
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api.monitoring_routes import create_monitoring_router

from .stage1_fixtures import wait_job

TOKEN = "test-only-monitoring-token-never-a-deployment-secret"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
ROUTES = [
    ("GET", "/predictions"),
    ("POST", "/run-normal"),
    ("POST", "/induce-drift"),
    ("GET", "/runs/unknown"),
    ("GET", "/status"),
    ("GET", "/history"),
    ("POST", "/reset"),
]


@pytest.fixture
def client(job_environment):
    manager, _, _ = job_environment
    app = FastAPI()
    app.include_router(create_monitoring_router(manager, token_provider=lambda: TOKEN))
    with TestClient(app) as client:
        yield client


@pytest.mark.parametrize("method,path", ROUTES)
@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"Authorization": "Bearer wrong"},
        {"Authorization": "Basic abc"},
        {"Authorization": "Bearer"},
        {"Authorization": "Bearer 秘密"},
    ],
)
def test_all_routes_authorize_before_validation(client, method, path, headers):
    if any(not value.isascii() for value in headers.values()):
        headers = [(key.encode(), value.encode()) for key, value in headers.items()]
    response = client.request(method, "/monitoring" + path, headers=headers, content=b"{invalid")
    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"
    assert response.json()["detail"]["code"] == "authentication_required"
    assert TOKEN not in response.text


def test_missing_server_secret_fails_closed(job_environment, monkeypatch):
    manager, _, _ = job_environment
    monkeypatch.delenv("MLOPS_ADMIN_TOKEN", raising=False)
    app = FastAPI()
    app.include_router(create_monitoring_router(manager))
    with TestClient(app) as client:
        assert client.get("/monitoring/status", headers=AUTH).status_code == 401


def test_token_rotation_and_duplicate_authorization(job_environment):
    manager, _, _ = job_environment
    secret = [TOKEN]
    app = FastAPI()
    app.include_router(create_monitoring_router(manager, token_provider=lambda: secret[0]))
    with TestClient(app) as client:
        assert client.get("/monitoring/status", headers=AUTH).status_code == 200
        secret[0] = "different-test-only-token"
        assert client.get("/monitoring/status", headers=AUTH).status_code == 401
        headers = [
            ("Authorization", "Bearer " + secret[0]),
            ("Authorization", "Bearer " + secret[0]),
        ]
        assert client.get("/monitoring/status", headers=headers).status_code == 401


@pytest.mark.parametrize(
    "path,body",
    [
        ("/run-normal", {}),
        ("/run-normal", {"batch_size": True, "seed": 42}),
        ("/run-normal", {"batch_size": 201, "seed": 42}),
        ("/run-normal", {"batch_size": 1.0, "seed": 42}),
        ("/run-normal", {"batch_size": "1", "seed": 42}),
        ("/run-normal", {"batch_size": 1, "seed": -1}),
        ("/run-normal", {"batch_size": 1, "seed": 4294967296}),
        ("/induce-drift", {"batch_size": 1, "seed": 42}),
        ("/induce-drift", {"batch_size": 1, "seed": 42, "scenario": "arbitrary_script"}),
        ("/reset", None),
        ("/reset", []),
        ("/reset", {"force": True}),
    ],
)
def test_invalid_body_envelope(client, path, body):
    import json

    response = client.post("/monitoring" + path, headers=AUTH, content=json.dumps(body))
    assert response.status_code == 422
    assert response.json() == {
        "detail": {"code": "invalid_request", "message": "Request validation failed."}
    }


@pytest.mark.parametrize(
    "field",
    [
        "model_version",
        "runtime",
        "runtime_snapshot",
        "ground_truth",
        "source",
        "batch_id",
        "candidate_answer",
        "user_id",
        "idempotency_key",
    ],
)
@pytest.mark.parametrize("path", ["/run-normal", "/induce-drift"])
def test_trusted_metadata_injection_rejected(client, field, path):
    body = {"batch_size": 1, "seed": 42, field: "untrusted-sensitive-value"}
    if path == "/induce-drift":
        body["scenario"] = "short_answers"
    response = client.post("/monitoring" + path, headers=AUTH, json=body)
    assert response.status_code == 422
    assert "untrusted-sensitive" not in response.text


@pytest.mark.parametrize(
    "path",
    [
        "/predictions?limit=0",
        "/predictions?limit=201",
        "/history?offset=-1",
        "/history?offset=1.5",
        "/predictions?limit=true",
        "/predictions?limit=1&limit=2",
        "/predictions?model_version=x%27%20OR%201=1",
        "/predictions?source=public",
        "/predictions?predicted_quality=great",
        "/predictions?start_time=2026-01-01",
        "/predictions?start_time=2026-12-01T00:00:00Z&end_time=2026-11-01T00:00:00Z",
        "/predictions?user_id=private",
        "/status?limit=1",
        "/status?source=USER",
        "/history?scenario=short_answers",
        "/runs/unknown?source=user",
    ],
)
def test_query_validation_sanitized(client, path):
    response = client.get("/monitoring" + path, headers=AUTH)
    assert response.status_code == 422
    assert response.json()["detail"] == {
        "code": "invalid_request",
        "message": "Request validation failed.",
    }


@pytest.mark.parametrize(
    "scenario",
    [
        "short_answers",
        "long_answers",
        "unrelated_answers",
        "vocabulary_shift",
        "quality_distribution_shift",
    ],
)
def test_approved_scenario_routes(client, job_environment, scenario):
    manager, _, _ = job_environment
    accepted = client.post(
        "/monitoring/induce-drift",
        headers=AUTH,
        json={"batch_size": 35, "seed": 42, "scenario": scenario},
    )
    assert accepted.status_code == 202
    assert set(accepted.json()) == {"run_id", "status", "model_version"}
    assert accepted.json()["status"] == "queued"
    job = wait_job(manager, accepted.json()["run_id"])
    assert job.status == "completed"
    response = client.get("/monitoring/runs/" + job.run_id, headers=AUTH)
    assert response.json() == job.to_dict()
    history = client.get("/monitoring/history?source=simulation_drift", headers=AUTH).json()
    assert history["total"] == 1
    assert history["items"][0]["scenario"] == scenario
    assert history["items"][0]["sample_size"] == 35


def test_route_lifecycle_capacity_reset_history(client, job_environment):
    manager, executor, _ = job_environment
    executor.block = True
    first = client.post("/monitoring/run-normal", headers=AUTH, json={"batch_size": 5, "seed": 42})
    assert first.status_code == 202
    assert executor.entered.wait(5)
    assert (
        client.post("/monitoring/reset", headers=AUTH).json()["detail"]["code"] == "simulation_busy"
    )
    assert client.post("/monitoring/reset", headers=AUTH).status_code == 409
    second = client.post("/monitoring/run-normal", headers=AUTH, json={"batch_size": 5, "seed": 42})
    assert second.status_code == 202  # Identical public body is a separate intentional job.
    third = client.post("/monitoring/run-normal", headers=AUTH, json={"batch_size": 5, "seed": 42})
    assert third.status_code == 429
    assert third.json()["detail"]["code"] == "job_capacity_exceeded"
    executor.release.set()
    wait_job(manager, first.json()["run_id"])
    wait_job(manager, second.json()["run_id"])
    status = client.get("/monitoring/status?source=simulation_normal", headers=AUTH).json()
    assert status["data_drift_status"] == "insufficient_data"
    assert not {"result_id", "source", "scenario", "window"} & status.keys()
    assert (
        client.get("/monitoring/history?source=simulation_normal&limit=1", headers=AUTH).json()[
            "total"
        ]
        == 2
    )
    reset = client.post("/monitoring/reset", headers=AUTH, json={})
    assert reset.status_code == 200 and set(reset.json()) == {"status", "reset_at"}
    assert (
        client.get("/monitoring/status?source=simulation_normal", headers=AUTH).json()[
            "sample_size"
        ]
        == 0
    )
    assert client.get("/monitoring/predictions", headers=AUTH).json()["total"] == 10
    assert client.get("/monitoring/history", headers=AUTH).json()["total"] == 2


def test_predictions_filters_pages_and_time_boundaries(client, job_environment, event):
    manager, _, _ = job_environment
    timestamp = datetime.now(timezone.utc)
    for i in range(3):
        manager.store.append_prediction(
            replace(
                event,
                prediction_id=str(uuid4()),
                timestamp=(timestamp + timedelta(seconds=i)).isoformat(),
            ),
            None,
        )
    response = client.get(
        "/monitoring/predictions",
        headers=AUTH,
        params={
            "model_version": "1.0.0",
            "predicted_quality": "Good",
            "source": "user",
            "limit": 1,
            "start_time": timestamp.isoformat(),
            "end_time": (timestamp + timedelta(seconds=2)).isoformat(),
        },
    )
    assert response.status_code == 200
    page = response.json()
    assert page["total"] == 2 and len(page["items"]) == 1
    assert page["items"][0]["timestamp"] == (timestamp + timedelta(seconds=1)).strftime(
        "%Y-%m-%dT%H:%M:%S.%fZ"
    )
    assert set(page["items"][0]) == set(event.to_dict())
    assert client.get("/monitoring/predictions?offset=50", headers=AUTH).json() == {
        "items": [],
        "total": 3,
        "limit": 50,
        "offset": 50,
    }


def test_unknown_run_version_and_no_model(client, job_environment):
    manager, executor, _ = job_environment
    assert client.get("/monitoring/runs/missing", headers=AUTH).status_code == 404
    assert client.get("/monitoring/status?model_version=missing", headers=AUTH).status_code == 404
    executor.active = None
    response = client.post(
        "/monitoring/run-normal", headers=AUTH, json={"batch_size": 1, "seed": 42}
    )
    assert response.status_code == 503
    status = client.get("/monitoring/status", headers=AUTH).json()
    assert status["model_version"] is None and status["data_drift_status"] == "unavailable"
    assert status["drifted_feature_count"] is None


def test_unexpected_errors_do_not_expose_private_details(client, job_environment, monkeypatch):
    manager, _, _ = job_environment

    def fail(**kwargs):
        raise RuntimeError("/private/artifact token=secret raw answer")

    monkeypatch.setattr(manager.store, "list_history", fail)
    response = client.get("/monitoring/history", headers=AUTH)
    assert response.status_code == 500
    assert response.json() == {
        "detail": {
            "code": "internal_error",
            "message": "The monitoring operation could not be completed.",
        }
    }
    assert "private" not in response.text


def test_router_validation_handler_is_local(client):
    # An unrelated route still receives FastAPI's normal list-style 422 detail.
    @client.app.get("/phase2-validation-probe")
    def probe(value: int):
        return value

    response = client.get("/phase2-validation-probe?value=invalid")
    assert response.status_code == 422
    assert isinstance(response.json()["detail"], list)
    assert not client.app.exception_handlers.get(Exception)


@pytest.mark.parametrize("path", ["/run-normal", "/induce-drift"])
def test_post_query_metadata_rejected(client, path):
    body = {"batch_size": 1, "seed": 42}
    if path == "/induce-drift":
        body["scenario"] = "short_answers"
    response = client.post(
        "/monitoring" + path + "?model_version=untrusted", headers=AUTH, json=body
    )
    assert response.status_code == 422


def test_mounted_router_preserves_actual_phase2_validation(job_environment, tmp_path):
    from src.api.app import create_app, read_settings

    manager, _, _ = job_environment
    app = create_app(replace(read_settings(), bundle=tmp_path / "deliberately-unavailable-model"))
    app.include_router(create_monitoring_router(manager, token_provider=lambda: TOKEN))
    with TestClient(app) as client:
        prediction = client.post(
            "/predict", json={"candidate_answer": "do-not-echo-private-answer"}
        )
        assert prediction.status_code == 422
        assert isinstance(prediction.json()["detail"], list)
        assert "do-not-echo-private-answer" not in prediction.text
        monitoring = client.post(
            "/monitoring/run-normal", headers=AUTH, json={"batch_size": False, "seed": 42}
        )
        assert monitoring.status_code == 422
        assert monitoring.json()["detail"] == {
            "code": "invalid_request",
            "message": "Request validation failed.",
        }
        assert client.get("/health").json() == {"status": "ok", "model_ready": False}


def test_degraded_storage_error_envelope(client, job_environment, monkeypatch):
    from src.monitoring.storage import StorageError

    manager, _, _ = job_environment

    def fail(**kwargs):
        raise StorageError("storage_unavailable")

    monkeypatch.setattr(manager.store, "list_predictions", fail)
    response = client.get("/monitoring/predictions", headers=AUTH)
    assert response.status_code == 503
    assert response.json()["detail"]["code"] == "service_unavailable"


def test_page_tie_breaker_and_source_version_isolation(client, job_environment, event):
    manager, _, _ = job_environment
    ids = sorted(str(uuid4()) for _ in range(4))
    for index, event_id in enumerate(ids):
        manager.store.append_prediction(
            replace(
                event,
                prediction_id=event_id,
                model_version="2.0.0" if index == 0 else "1.0.0",
                source="simulation_normal" if index == 1 else "user",
                batch_id="test-batch" if index == 1 else None,
            ),
            None,
        )
    response = client.get(
        "/monitoring/predictions?model_version=1.0.0&source=user&limit=1", headers=AUTH
    ).json()
    assert response["total"] == 2
    assert response["items"][0]["prediction_id"] == ids[-1]
    next_page = client.get(
        "/monitoring/predictions?model_version=1.0.0&source=user&limit=1&offset=1", headers=AUTH
    ).json()
    assert next_page["total"] == 2
    assert next_page["items"][0]["prediction_id"] == ids[-2]


def test_large_pagination_values_are_safe(client):
    response = client.get("/monitoring/predictions", headers=AUTH, params={"offset": str(10**100)})
    assert response.status_code == 200
    assert response.json()["items"] == []
    invalid = client.get("/monitoring/history", headers=AUTH, params={"limit": "9" * 5000})
    assert invalid.status_code == 422
