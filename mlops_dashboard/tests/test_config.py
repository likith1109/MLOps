"""Focused unit tests for MLOps dashboard configuration and fail-closed security."""

from __future__ import annotations

from pathlib import Path

import pytest

from mlops_dashboard.config import (
    ConfigurationError,
    load_settings,
    verify_dashboard_access_token,
)

DASHBOARD_DIR = Path(__file__).resolve().parents[1]
PARAMS_FILE = DASHBOARD_DIR / "params.yaml"


@pytest.fixture
def valid_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Provide distinct, non-empty required tokens and clean optional overrides."""
    for name in (
        "MLOPS_DASHBOARD_PARAMS",
        "BACKEND_URL",
        "BACKEND_TIMEOUT_SECONDS",
        "GRAFANA_URL",
        "PROMETHEUS_URL",
        "WANDB_DASHBOARD_URL",
        "WANDB_REGISTRY_MODEL",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("MLOPS_ADMIN_TOKEN", "test-admin-secret-alpha")
    monkeypatch.setenv("MLOPS_DASHBOARD_ACCESS_TOKEN", "test-gate-secret-beta")


def test_load_settings_valid_and_repr_hides_secrets(valid_env: None) -> None:
    """Valid settings load cleanly and repr never leaks configured tokens."""
    settings = load_settings(PARAMS_FILE)
    assert settings.backend_url == "http://localhost:8000"
    assert settings.timeout_seconds == 15.0
    assert settings.grafana_url == "http://localhost:3000"
    assert settings.prometheus_url == "http://localhost:9090"
    assert settings.wandb_dashboard_url is None
    assert settings.quality_labels == ("Poor", "Needs Improvement", "Good", "Excellent")

    rendered = repr(settings)
    assert "test-admin-secret-alpha" not in rendered
    assert "test-gate-secret-beta" not in rendered


@pytest.mark.parametrize("missing_var", ["MLOPS_ADMIN_TOKEN", "MLOPS_DASHBOARD_ACCESS_TOKEN"])
@pytest.mark.parametrize("value", [None, "", "   "])
def test_fail_closed_when_required_secret_missing(
    valid_env: None,
    monkeypatch: pytest.MonkeyPatch,
    missing_var: str,
    value: str | None,
) -> None:
    """Absent or blank required tokens fail closed without exposing defaults."""
    if value is None:
        monkeypatch.delenv(missing_var, raising=False)
    else:
        monkeypatch.setenv(missing_var, value)
    with pytest.raises(ConfigurationError, match=missing_var):
        load_settings(PARAMS_FILE)


def test_reject_identical_admin_and_gate_tokens(
    valid_env: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Admin API token and dashboard access gate token must remain distinct."""
    shared = "shared-secret-not-allowed"
    monkeypatch.setenv("MLOPS_ADMIN_TOKEN", shared)
    monkeypatch.setenv("MLOPS_DASHBOARD_ACCESS_TOKEN", shared)
    with pytest.raises(ConfigurationError, match="separate tokens") as exc_info:
        load_settings(PARAMS_FILE)
    assert shared not in str(exc_info.value)


@pytest.mark.parametrize(
    "env_name,bad_value",
    [
        ("BACKEND_URL", "ftp://backend:8000"),
        ("BACKEND_URL", "http://user:pass@backend:8000"),
        ("BACKEND_URL", "http://backend:8000?token=abc"),
        ("BACKEND_TIMEOUT_SECONDS", "0"),
        ("BACKEND_TIMEOUT_SECONDS", "nan"),
        ("GRAFANA_URL", "http://admin:secret@localhost:3000"),
        ("PROMETHEUS_URL", "not-a-url"),
    ],
)
def test_invalid_url_and_timeout_rejected(
    valid_env: None,
    monkeypatch: pytest.MonkeyPatch,
    env_name: str,
    bad_value: str,
) -> None:
    """Malformed or credential-bearing URLs and invalid timeouts are rejected."""
    monkeypatch.setenv(env_name, bad_value)
    with pytest.raises(ConfigurationError):
        load_settings(PARAMS_FILE)


def test_env_overrides_and_constant_time_token_verification(
    valid_env: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Environment overrides work and access verification rejects incorrect tokens."""
    monkeypatch.setenv("BACKEND_URL", "http://backend:8000/")
    monkeypatch.setenv("BACKEND_TIMEOUT_SECONDS", "25")
    monkeypatch.setenv("GRAFANA_URL", "http://localhost:3300/")
    monkeypatch.setenv("WANDB_DASHBOARD_URL", "https://wandb.ai/org/project?workspace=user")

    settings = load_settings(PARAMS_FILE)
    assert settings.backend_url == "http://backend:8000"
    assert settings.timeout_seconds == 25.0
    assert settings.grafana_url == "http://localhost:3300"
    assert settings.wandb_dashboard_url == "https://wandb.ai/org/project?workspace=user"

    assert verify_dashboard_access_token("test-gate-secret-beta", settings) is True
    assert verify_dashboard_access_token("  test-gate-secret-beta  ", settings) is True
    assert verify_dashboard_access_token("test-admin-secret-alpha", settings) is False
    assert verify_dashboard_access_token("", settings) is False
