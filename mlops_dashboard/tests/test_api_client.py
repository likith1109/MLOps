"""Unit tests for the server-side MLOps backend API client and spec contracts."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import Mock, patch

import pytest
import requests

from mlops_dashboard.api_client import BackendAPIClient, DashboardAPIError
from mlops_dashboard.config import DashboardSettings, load_settings

PARAMS_FILE = Path(__file__).resolve().parents[1] / "params.yaml"


@pytest.fixture
def settings(monkeypatch: pytest.MonkeyPatch) -> DashboardSettings:
    """Provide clean test settings with isolated distinct tokens."""
    for name in (
        "MLOPS_DASHBOARD_PARAMS",
        "BACKEND_URL",
        "BACKEND_TIMEOUT_SECONDS",
        "GRAFANA_URL",
        "PROMETHEUS_URL",
        "WANDB_DASHBOARD_URL",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("MLOPS_ADMIN_TOKEN", "admin-bearer-token-xyz")
    monkeypatch.setenv("MLOPS_DASHBOARD_ACCESS_TOKEN", "gate-access-token-123")
    return load_settings(PARAMS_FILE)


def _mock_response(status_code: int, body: object) -> Mock:
    response = Mock(status_code=status_code)
    response.json.return_value = body
    return response


def test_public_routes_omit_admin_bearer_header(settings: DashboardSettings) -> None:
    """Public /health and /model/info do not unnecessarily transmit MLOPS_ADMIN_TOKEN."""
    client = BackendAPIClient(settings)
    with patch(
        "mlops_dashboard.api_client.requests.request",
        return_value=_mock_response(200, {"status": "ok", "model_ready": True}),
    ) as req:
        health = client.get_health()
    assert health == {"status": "ok", "model_ready": True}
    req.assert_called_once_with(
        method="GET",
        url="http://localhost:8000/health",
        headers={},
        params=None,
        json=None,
        timeout=15.0,
        allow_redirects=False,
    )


def test_admin_routes_inject_bearer_token_and_params(settings: DashboardSettings) -> None:
    """Model, governance, and monitoring endpoints send Authorization Bearer server-side."""
    client = BackendAPIClient(settings)
    with patch(
        "mlops_dashboard.api_client.requests.request",
        return_value=_mock_response(200, {"items": [], "total": 0, "limit": 25, "offset": 5}),
    ) as req:
        audit = client.get_governance_audit(
            limit=25, offset=5, model_version="1.0.0", action="promotion"
        )
    assert audit["total"] == 0
    req.assert_called_once_with(
        method="GET",
        url="http://localhost:8000/governance/audit",
        headers={"Authorization": "Bearer admin-bearer-token-xyz"},
        params={"limit": 25, "offset": 5, "model_version": "1.0.0", "action": "promotion"},
        json=None,
        timeout=15.0,
        allow_redirects=False,
    )


def test_promote_and_rollback_payloads(settings: DashboardSettings) -> None:
    """Promotion and rollback send exact expected_active_version and trimmed reasons."""
    client = BackendAPIClient(settings)
    with patch(
        "mlops_dashboard.api_client.requests.request",
        return_value=_mock_response(
            200,
            {
                "status": "success",
                "previous_model_version": "1.0.0",
                "active_model_version": "2.0.0",
                "audit_id": "evt-1",
                "registry_sync_status": "synced",
            },
        ),
    ) as req:
        res = client.promote_model(
            model_version=" 2.0.0 ",
            reason="  Approved release  ",
            expected_active_version="1.0.0",
        )
    assert res["active_model_version"] == "2.0.0"
    assert req.call_args.kwargs["json"] == {
        "model_version": "2.0.0",
        "reason": "Approved release",
        "expected_active_version": "1.0.0",
    }

    with patch(
        "mlops_dashboard.api_client.requests.request",
        return_value=_mock_response(
            200,
            {
                "status": "success",
                "previous_model_version": None,
                "active_model_version": "1.0.0",
                "audit_id": "evt-2",
                "registry_sync_status": "not_configured",
            },
        ),
    ) as req:
        rb = client.rollback_model(reason="Recover degraded state", expected_active_version=None)
    assert rb["active_model_version"] == "1.0.0"
    assert req.call_args.kwargs["json"] == {
        "reason": "Recover degraded state",
        "expected_active_version": None,
    }


def test_monitoring_simulation_and_status_contracts(settings: DashboardSettings) -> None:
    """Monitoring endpoints pass documented parameters and accept 202 run jobs."""
    client = BackendAPIClient(settings)
    with patch(
        "mlops_dashboard.api_client.requests.request",
        return_value=_mock_response(
            202, {"run_id": "run-123", "status": "queued", "model_version": "1.0.0"}
        ),
    ) as req:
        job = client.induce_drift(scenario="unrelated_answers", batch_size=50, seed=7)
    assert job["run_id"] == "run-123"
    assert req.call_args.kwargs["url"] == "http://localhost:8000/monitoring/induce-drift"
    assert req.call_args.kwargs["json"] == {
        "scenario": "unrelated_answers",
        "batch_size": 50,
        "seed": 7,
    }


def test_error_envelope_parsing_and_secret_redaction(settings: DashboardSettings) -> None:
    """Structured detail.code/message errors are preserved and tokens are redacted."""
    client = BackendAPIClient(settings)
    err_resp = _mock_response(
        409,
        {
            "detail": {
                "code": "model_not_approved",
                "message": "Model is candidate only; admin-bearer-token-xyz leaked in error",
            }
        },
    )
    with patch("mlops_dashboard.api_client.requests.request", return_value=err_resp):
        with pytest.raises(DashboardAPIError) as exc_info:
            client.promote_model(
                model_version="2.0.0",
                reason="Test",
                expected_active_version="1.0.0",
            )
    assert exc_info.value.status_code == 409
    assert exc_info.value.code == "model_not_approved"
    assert "admin-bearer-token-xyz" not in exc_info.value.message
    assert "[REDACTED]" in exc_info.value.message


def test_404_marks_endpoint_unavailable_and_redirect_rejected(
    settings: DashboardSettings,
) -> None:
    """404 surfaces endpoint_unavailable for unmerged Phase 3 routes; 3xx redirects fail."""
    client = BackendAPIClient(settings)
    with patch(
        "mlops_dashboard.api_client.requests.request",
        return_value=_mock_response(404, {"detail": "Not Found"}),
    ):
        with pytest.raises(DashboardAPIError) as exc_info:
            client.get_active_model()
    assert exc_info.value.endpoint_unavailable is True
    assert exc_info.value.status_code == 404

    with patch(
        "mlops_dashboard.api_client.requests.request",
        return_value=_mock_response(307, {}),
    ):
        with pytest.raises(DashboardAPIError, match="redirect"):
            client.list_models()


@pytest.mark.parametrize(
    "exc,expected_code",
    [
        (requests.Timeout(), "timeout"),
        (requests.ConnectionError(), "connection_error"),
        (requests.RequestException(), "request_error"),
    ],
)
def test_transport_failures(
    settings: DashboardSettings,
    exc: Exception,
    expected_code: str,
) -> None:
    """Transport exceptions map to sanitized DashboardAPIError codes."""
    client = BackendAPIClient(settings)
    with patch("mlops_dashboard.api_client.requests.request", side_effect=exc):
        with pytest.raises(DashboardAPIError) as exc_info:
            client.get_health()
    assert exc_info.value.code == expected_code


def test_client_side_input_guards(settings: DashboardSettings) -> None:
    """Invalid reasons, pagination bounds, and unknown drift scenarios fail before HTTP."""
    client = BackendAPIClient(settings)
    with patch("mlops_dashboard.api_client.requests.request") as req:
        with pytest.raises(DashboardAPIError):
            client.promote_model(model_version="2.0.0", reason="   ", expected_active_version="1.0.0")
        with pytest.raises(DashboardAPIError):
            client.promote_model(
                model_version="2.0.0", reason="x" * 501, expected_active_version="1.0.0"
            )
        with pytest.raises(DashboardAPIError):
            client.induce_drift(scenario="unsupported_scenario")
        with pytest.raises(DashboardAPIError):
            client.get_governance_audit(limit=201)
        with pytest.raises(DashboardAPIError):
            client.get_monitoring_run("bad/id")
    req.assert_not_called()


def test_remaining_monitoring_and_model_methods(settings: DashboardSettings) -> None:
    """Verify /model/info, /models/evaluation, /monitoring/*, and /monitoring/reset contracts."""
    client = BackendAPIClient(settings)
    with patch(
        "mlops_dashboard.api_client.requests.request",
        return_value=_mock_response(
            200,
            {
                "model_version": "1.0.0",
                "supported_classes": ["Poor", "Needs Improvement", "Good", "Excellent"],
                "question_used_as_feature": False,
                "limitations": [],
            },
        ),
    ) as req:
        info = client.get_model_info()
    assert info["model_version"] == "1.0.0"
    assert req.call_args.kwargs["headers"] == {}

    with patch(
        "mlops_dashboard.api_client.requests.request",
        return_value=_mock_response(200, {"items": []}),
    ) as req:
        client.get_model_evaluations(model_version="1.0.0")
    assert req.call_args.kwargs["params"] == {"model_version": "1.0.0"}

    with patch(
        "mlops_dashboard.api_client.requests.request",
        return_value=_mock_response(200, {"data_drift_status": "insufficient_data"}),
    ) as req:
        client.get_monitoring_status(model_version="1.0.0", source="user")
    assert req.call_args.kwargs["params"] == {"model_version": "1.0.0", "source": "user"}

    with patch(
        "mlops_dashboard.api_client.requests.request",
        return_value=_mock_response(200, {"items": [], "total": 0, "limit": 50, "offset": 0}),
    ) as req:
        client.get_monitoring_predictions(
            limit=20,
            offset=40,
            model_version="1.0.0",
            predicted_quality="Good",
            source="simulation_normal",
            start_time="2026-12-01T00:00:00Z",
            end_time="2026-12-02T00:00:00Z",
        )
    assert req.call_args.kwargs["params"]["predicted_quality"] == "Good"
    assert req.call_args.kwargs["params"]["offset"] == 40

    with patch(
        "mlops_dashboard.api_client.requests.request",
        return_value=_mock_response(200, {"items": [], "total": 0, "limit": 50, "offset": 0}),
    ) as req:
        client.get_monitoring_history(model_version="1.0.0", source="simulation_drift")
    assert req.call_args.kwargs["params"] == {
        "model_version": "1.0.0",
        "source": "simulation_drift",
        "limit": 50,
        "offset": 0,
    }

    with patch(
        "mlops_dashboard.api_client.requests.request",
        return_value=_mock_response(
            202, {"run_id": "norm-1", "status": "queued", "model_version": "1.0.0"}
        ),
    ) as req:
        run_norm = client.run_normal_monitoring(batch_size=100, seed=42)
    assert run_norm["run_id"] == "norm-1"
    assert req.call_args.kwargs["json"] == {"batch_size": 100, "seed": 42}

    with patch(
        "mlops_dashboard.api_client.requests.request",
        return_value=_mock_response(200, {"status": "reset", "reset_at": "2026-12-01T00:00:00Z"}),
    ) as req:
        reset_res = client.reset_monitoring()
    assert reset_res["status"] == "reset"
    assert req.call_args.kwargs["json"] == {}
