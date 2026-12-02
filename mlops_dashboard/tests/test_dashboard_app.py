"""Headless Streamlit AppTest coverage for MLOps dashboard gate and all pages."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import Mock, patch

import pytest
from streamlit.testing.v1 import AppTest

APP_FILE = Path(__file__).resolve().parents[1] / "app.py"


@pytest.fixture
def dashboard_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Configure distinct server-side secrets for dashboard AppTest runs."""
    for name in (
        "MLOPS_DASHBOARD_PARAMS",
        "BACKEND_URL",
        "BACKEND_TIMEOUT_SECONDS",
        "GRAFANA_URL",
        "PROMETHEUS_URL",
        "WANDB_DASHBOARD_URL",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("MLOPS_ADMIN_TOKEN", "server-admin-secret-stage3")
    monkeypatch.setenv("MLOPS_DASHBOARD_ACCESS_TOKEN", "gate-access-secret-stage3")


def _resp(status_code: int, payload: dict) -> Mock:
    mock = Mock(status_code=status_code)
    mock.json.return_value = payload
    return mock


def _unlock(app: AppTest) -> AppTest:
    app.text_input(key="gate_token_input").set_value("gate-access-secret-stage3")
    app.button[0].click().run()
    return app


def _assert_no_secrets_leaked(app: AppTest) -> None:
    rendered = " ".join(
        [
            *(x.value for x in app.markdown),
            *(x.value for x in app.caption),
            *(x.value for x in app.warning),
            *(x.value for x in app.error),
            *(x.value for x in app.success),
            *(x.value for x in app.info),
        ]
    )
    assert "server-admin-secret-stage3" not in rendered
    assert "gate-access-secret-stage3" not in rendered


def test_fail_closed_when_tokens_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Missing tokens halt startup before rendering controls or making API calls."""
    monkeypatch.delenv("MLOPS_ADMIN_TOKEN", raising=False)
    monkeypatch.delenv("MLOPS_DASHBOARD_ACCESS_TOKEN", raising=False)
    with patch("mlops_dashboard.api_client.requests.request") as req:
        app = AppTest.from_file(APP_FILE).run()
    req.assert_not_called()
    assert not app.exception
    assert any("fail-closed" in item.value for item in app.error)
    assert not app.sidebar.radio


def test_access_gate_blocks_unauthenticated_and_rejects_wrong_token(
    dashboard_env: None,
) -> None:
    """Unauthenticated sessions see only the gate and trigger zero backend calls."""
    with patch("mlops_dashboard.api_client.requests.request") as req:
        app = AppTest.from_file(APP_FILE).run()
        assert not app.exception
        assert not app.sidebar.radio
        assert any("Administrator access required" in item.value for item in app.info)

        app.text_input(key="gate_token_input").set_value("wrong-token")
        app.button[0].click().run()
    req.assert_not_called()
    assert any("Invalid dashboard access token" in item.value for item in app.error)
    assert not app.sidebar.radio


def test_authenticated_overview_and_sign_out(dashboard_env: None) -> None:
    """Valid token unlocks Overview, handles 404 /models/active, and supports sign out."""
    def fake_request(method: str, url: str, **kwargs: object) -> Mock:
        if url.endswith("/health"):
            return _resp(200, {"status": "ok", "model_ready": True})
        if url.endswith("/models/active"):
            return _resp(404, {"detail": "Not Found"})
        if url.endswith("/model/info"):
            return _resp(
                200,
                {
                    "model_version": "1.0.0",
                    "supported_classes": ["Poor", "Needs Improvement", "Good", "Excellent"],
                    "question_used_as_feature": False,
                    "limitations": ["Question text is accepted but is not a predictive feature."],
                },
            )
        raise AssertionError(f"Unexpected URL {url}")

    with patch("mlops_dashboard.api_client.requests.request", side_effect=fake_request):
        app = _unlock(AppTest.from_file(APP_FILE, default_timeout=10).run())

    assert not app.exception
    assert any(item.value == "System Overview" for item in app.title)
    assert any(item.value == "1.0.0" for item in app.metric)
    assert any("endpoint unavailable" in item.value for item in app.warning)
    _assert_no_secrets_leaked(app)

    with patch("mlops_dashboard.api_client.requests.request") as req:
        app.sidebar.button(key="sign_out_dashboard").click().run()
    req.assert_not_called()
    assert not app.sidebar.radio
    assert any("Administrator access required" in item.value for item in app.info)


def test_models_registry_evaluation_promotion_and_rollback(dashboard_env: None) -> None:
    """Models & Governance page renders registry, N/A metrics, matrix, promotion, and rollback."""
    active_state = {"version": "1.0.0", "previous": None}
    calls: list[tuple[str, str, object]] = []

    def fake_request(method: str, url: str, **kwargs: object) -> Mock:
        calls.append((method, url, kwargs.get("json")))
        if url.endswith("/health"):
            return _resp(200, {"status": "ok", "model_ready": True})
        if url.endswith("/model/info"):
            return _resp(
                200,
                {
                    "model_version": active_state["version"],
                    "supported_classes": ["Poor", "Needs Improvement", "Good", "Excellent"],
                    "question_used_as_feature": False,
                    "limitations": [],
                },
            )
        if url.endswith("/models"):
            return _resp(
                200,
                {
                    "models": [
                        {
                            "model_version": "1.0.0",
                            "configuration_id": "B0",
                            "algorithm": "RandomForestClassifier",
                            "registry_artifact": "aroramahek21/model:v0",
                            "approval_status": "approved",
                            "available_locally": True,
                            "is_active": active_state["version"] == "1.0.0",
                        },
                        {
                            "model_version": "2.0.0",
                            "configuration_id": "P3-C1",
                            "algorithm": "LinearSVC",
                            "registry_artifact": None,
                            "approval_status": "approved",
                            "available_locally": True,
                            "is_active": active_state["version"] == "2.0.0",
                        },
                    ]
                },
            )
        if url.endswith("/models/active"):
            return _resp(
                200,
                {
                    "model_version": active_state["version"],
                    "configuration_id": "B0" if active_state["version"] == "1.0.0" else "P3-C1",
                    "previous_model_version": active_state["previous"],
                    "persisted_target_version": active_state["version"],
                    "activated_at": "2026-12-01T10:00:00Z",
                    "model_ready": True,
                    "registry_sync_status": "not_configured",
                },
            )
        if url.endswith("/models/evaluation"):
            return _resp(
                200,
                {
                    "items": [
                        {
                            "model_version": "1.0.0",
                            "evaluation_split": "test",
                            "dataset_split_id": "mohler-reused-test-v1",
                            "accuracy": None,
                            "macro_f1": 0.3925,
                            "weighted_f1": 0.541,
                            "balanced_accuracy": None,
                            "per_class_metrics": [
                                {
                                    "quality_class": "Poor",
                                    "precision": None,
                                    "recall": 0.1,
                                    "f1": None,
                                    "support": 10,
                                }
                            ],
                            "confusion_matrix": [
                                [1, 2, 3, 4],
                                [0, 5, 2, 1],
                                [0, 1, 8, 2],
                                [0, 0, 2, 9],
                            ],
                            "wandb_run_url": None,
                        }
                    ]
                },
            )
        if url.endswith("/models/promote"):
            active_state["previous"] = "1.0.0"
            active_state["version"] = "2.0.0"
            return _resp(
                200,
                {
                    "status": "success",
                    "previous_model_version": "1.0.0",
                    "active_model_version": "2.0.0",
                    "audit_id": "audit-promo-1",
                    "registry_sync_status": "not_configured",
                },
            )
        if url.endswith("/models/rollback"):
            active_state["previous"] = "2.0.0"
            active_state["version"] = "1.0.0"
            return _resp(
                200,
                {
                    "status": "success",
                    "previous_model_version": "2.0.0",
                    "active_model_version": "1.0.0",
                    "audit_id": "audit-rb-1",
                    "registry_sync_status": "not_configured",
                },
            )
        raise AssertionError(f"Unexpected URL {url}")

    with patch("mlops_dashboard.api_client.requests.request", side_effect=fake_request):
        app = _unlock(AppTest.from_file(APP_FILE, default_timeout=10).run())
        app.sidebar.radio(key="dashboard_navigation").set_value("Models & Governance").run()

        assert not app.exception
        # Verify unavailable metrics render as N/A, never zero.
        assert any(m.label == "Accuracy" and m.value == "N/A" for m in app.metric)
        assert any(m.label == "Macro-F1" and m.value == "0.3925" for m in app.metric)
        assert len(app.dataframe) >= 3  # Registry, per-class metrics, confusion matrix

        # Attempt promotion without confirmation box -> blocked without calling POST /models/promote.
        app.selectbox(key="promote_target_version_select").set_value("2.0.0")
        app.text_area(key="promote_reason_input").set_value("Approved candidate P3-C1")
        app.button(key="promote_submit_button").click().run()
        assert not any(url.endswith("/models/promote") for _, url, _ in calls)
        assert any("confirmation box" in w.value for w in app.warning)

        # Confirm promotion -> calls POST /models/promote with expected_active_version="1.0.0".
        app.checkbox(key="promote_confirm_checkbox").check()
        app.button(key="promote_submit_button").click().run()
        promo_calls = [c for c in calls if c[1].endswith("/models/promote")]
        assert len(promo_calls) == 1
        assert promo_calls[0][2] == {
            "model_version": "2.0.0",
            "reason": "Approved candidate P3-C1",
            "expected_active_version": "1.0.0",
        }
        assert any("audit-promo-1" in s.value for s in app.success)

        # Rollback -> calls POST /models/rollback with expected_active_version="2.0.0".
        app.text_area(key="rollback_reason_input").set_value("Rollback demonstration")
        app.checkbox(key="rollback_confirm_checkbox").check()
        app.button(key="rollback_submit_button").click().run()
        rb_calls = [c for c in calls if c[1].endswith("/models/rollback")]
        assert len(rb_calls) == 1
        assert rb_calls[0][2] == {
            "reason": "Rollback demonstration",
            "expected_active_version": "2.0.0",
        }
        assert any("audit-rb-1" in s.value for s in app.success)
        _assert_no_secrets_leaked(app)


def test_monitoring_drift_simulations_predictions_and_reset(dashboard_env: None) -> None:
    """Monitoring page handles status, simulations, run progress, prediction logs, and reset."""
    calls: list[tuple[str, str, object]] = []

    def fake_request(method: str, url: str, **kwargs: object) -> Mock:
        calls.append((method, url, kwargs.get("json")))
        if url.endswith("/health"):
            return _resp(200, {"status": "ok", "model_ready": True})
        if url.endswith("/models/active"):
            return _resp(404, {"detail": "Not Found"})
        if url.endswith("/model/info"):
            return _resp(
                200,
                {
                    "model_version": "1.0.0",
                    "supported_classes": ["Poor", "Needs Improvement", "Good", "Excellent"],
                    "question_used_as_feature": False,
                    "limitations": [],
                },
            )
        if url.endswith("/monitoring/status"):
            return _resp(
                200,
                {
                    "model_version": "1.0.0",
                    "data_drift_status": "insufficient_data",
                    "prediction_drift_status": "insufficient_data",
                    "drifted_feature_count": None,
                    "total_monitored_features": 6,
                    "drifted_feature_share": None,
                    "sample_size": 12,
                    "reference_dataset_id": "mohler-train-v1",
                    "feature_schema_version": "1.0.0",
                    "last_checked_at": "2026-12-01T11:00:00Z",
                    "features": [
                        {
                            "name": "lexical_similarity",
                            "statistical_method": "wasserstein",
                            "score": 0.04,
                            "threshold": 0.1,
                            "drift_detected": False,
                        }
                    ],
                    "performance": {
                        "labeled_sample_count": 0,
                        "accuracy": None,
                        "macro_f1": None,
                        "per_class_recall": None,
                    },
                },
            )
        if url.endswith("/monitoring/history"):
            return _resp(
                200,
                {
                    "items": [
                        {
                            "result_id": "hist-1",
                            "model_version": "1.0.0",
                            "source": "simulation_drift",
                            "scenario": "unrelated_answers",
                            "data_drift_status": "drift_detected",
                            "prediction_drift_status": "drift_detected",
                            "sample_size": 100,
                            "drifted_feature_share": 0.5,
                            "reference_dataset_id": "mohler-train-v1",
                            "feature_schema_version": "1.0.0",
                            "window": {
                                "start_time": "2026-12-01T10:00:00Z",
                                "end_time": "2026-12-01T10:05:00Z",
                                "max_predictions": 100,
                            },
                        }
                    ],
                    "total": 1,
                    "limit": 50,
                    "offset": 0,
                },
            )
        if url.endswith("/monitoring/predictions"):
            return _resp(
                200,
                {
                    "items": [
                        {
                            "prediction_id": "pred-uuid-1",
                            "timestamp": "2026-12-01T11:00:00Z",
                            "model_version": "1.0.0",
                            "predicted_quality": "Good",
                            "latency_ms": 14.2,
                            "candidate_word_count": 10,
                            "candidate_char_count": 55,
                            "reference_word_count": 12,
                            "reference_char_count": 68,
                            "lexical_similarity": 0.45,
                            "lexical_oov_ratio": 0.1,
                            "feature_schema_version": "1.0.0",
                            "source": "user",
                            "scenario": None,
                            "batch_id": None,
                            "ground_truth": None,
                            "status": "success",
                            "error_code": None,
                        }
                    ],
                    "total": 1,
                    "limit": 50,
                    "offset": 0,
                },
            )
        if url.endswith("/monitoring/induce-drift"):
            return _resp(202, {"run_id": "run-drift-77", "status": "queued", "model_version": "1.0.0"})
        if url.endswith("/monitoring/runs/run-drift-77"):
            return _resp(
                200,
                {
                    "run_id": "run-drift-77",
                    "status": "completed",
                    "processed": 100,
                    "total": 100,
                    "model_version": "1.0.0",
                    "result_id": "hist-2",
                    "error_code": None,
                },
            )
        if url.endswith("/monitoring/reset"):
            return _resp(200, {"status": "reset", "reset_at": "2026-12-01T12:00:00Z"})
        raise AssertionError(f"Unexpected URL {url}")

    with patch("mlops_dashboard.api_client.requests.request", side_effect=fake_request):
        app = _unlock(AppTest.from_file(APP_FILE, default_timeout=10).run())
        app.sidebar.radio(key="dashboard_navigation").set_value("Monitoring & Drift").run()

        assert not app.exception
        assert any(m.label == "Data Drift" and m.value == "insufficient_data" for m in app.metric)
        assert any(m.label == "Accuracy" and m.value == "N/A" for m in app.metric)

        # Trigger drift induction -> check run status -> reset (guarded by confirmation).
        app.selectbox(key="sim_drift_scenario").set_value("unrelated_answers")
        app.button(key="sim_drift_submit").click().run()
        assert any("run-drift-77" in s.value for s in app.success)

        app.button(key="sim_check_run_status").click().run()
        assert any(m.label == "Run Status" and m.value == "completed" for m in app.metric)

        app.button(key="sim_reset_submit").click().run()
        assert not any(url.endswith("/monitoring/reset") for _, url, _ in calls)
        app.checkbox(key="sim_reset_confirm_checkbox").check()
        app.button(key="sim_reset_submit").click().run()
        assert any(url.endswith("/monitoring/reset") for _, url, _ in calls)
        assert any("reset_at" in s.value for s in app.success)
        _assert_no_secrets_leaked(app)


def test_audit_trail_filtering_and_pagination(dashboard_env: None) -> None:
    """Audit Trail page passes filters/offsets and renders audit table cleanly."""
    audit_queries: list[dict] = []

    def fake_request(method: str, url: str, **kwargs: object) -> Mock:
        if url.endswith("/health"):
            return _resp(200, {"status": "ok", "model_ready": True})
        if url.endswith("/models/active"):
            return _resp(404, {"detail": "Not Found"})
        if url.endswith("/model/info"):
            return _resp(
                200,
                {
                    "model_version": "1.0.0",
                    "supported_classes": ["Poor", "Needs Improvement", "Good", "Excellent"],
                    "question_used_as_feature": False,
                    "limitations": [],
                },
            )
        if url.endswith("/governance/audit"):
            params = dict(kwargs.get("params") or {})
            audit_queries.append(params)
            offset = int(params.get("offset", 0))
            return _resp(
                200,
                {
                    "items": [
                        {
                            "audit_id": f"evt-{offset}",
                            "timestamp": "2026-12-01T10:00:00Z",
                            "action": "promotion",
                            "actor": "dashboard-service",
                            "previous_model_version": "1.0.0",
                            "requested_model_version": "2.0.0",
                            "resulting_model_version": "2.0.0",
                            "reason": "Evaluated release",
                            "outcome": "success",
                            "error_code": None,
                            "registry_sync_status": "synced",
                        }
                    ],
                    "total": 120,
                    "limit": 50,
                    "offset": offset,
                },
            )
        raise AssertionError(f"Unexpected URL {url}")

    with patch("mlops_dashboard.api_client.requests.request", side_effect=fake_request):
        app = _unlock(AppTest.from_file(APP_FILE, default_timeout=10).run())
        app.sidebar.radio(key="dashboard_navigation").set_value("Audit Trail").run()
        assert not app.exception
        assert len(app.dataframe) == 1
        assert audit_queries[-1]["offset"] == 0

        app.button(key="gov_audit_next").click().run()
        assert audit_queries[-1]["offset"] == 50
        _assert_no_secrets_leaked(app)


def test_degraded_recovery_and_conflict_errors(dashboard_env: None) -> None:
    """Degraded backend state allows null-precondition recovery and surfaces 409 conflicts."""
    def fake_request(method: str, url: str, **kwargs: object) -> Mock:
        if url.endswith("/health"):
            return _resp(200, {"status": "ok", "model_ready": False})
        if url.endswith("/model/info"):
            return _resp(503, {"detail": {"code": "model_unavailable", "message": "Bundle missing"}})
        if url.endswith("/models/active"):
            return _resp(
                200,
                {
                    "model_version": None,
                    "configuration_id": None,
                    "previous_model_version": "1.0.0",
                    "persisted_target_version": "2.0.0",
                    "activated_at": None,
                    "model_ready": False,
                    "registry_sync_status": "failed",
                },
            )
        if url.endswith("/models"):
            return _resp(200, {"models": []})
        if url.endswith("/models/evaluation"):
            return _resp(200, {"items": []})
        if url.endswith("/models/promote"):
            assert kwargs["json"]["expected_active_version"] is None
            return _resp(
                409,
                {"detail": {"code": "model_not_approved", "message": "Candidate not approved."}},
            )
        raise AssertionError(f"Unexpected URL {url}")

    with patch("mlops_dashboard.api_client.requests.request", side_effect=fake_request):
        app = _unlock(AppTest.from_file(APP_FILE, default_timeout=10).run())
        assert any("degraded mode" in w.value for w in app.warning)

        app.sidebar.radio(key="dashboard_navigation").set_value("Models & Governance").run()
        app.text_input(key="promote_target_version_text").set_value("2.0.0")
        app.text_area(key="promote_reason_input").set_value("Attempt recovery")
        app.checkbox(key="promote_confirm_checkbox").check()
        app.button(key="promote_submit_button").click().run()
        assert any("model_not_approved" in w.value for w in app.warning)
        _assert_no_secrets_leaked(app)
