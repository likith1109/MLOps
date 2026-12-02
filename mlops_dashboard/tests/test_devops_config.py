"""Validation checks for Docker Compose, GHCR, workflows, .env.example, and ASGI boundary."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import requests
import yaml

ROOT = Path(__file__).resolve().parents[2]


class _ResetAwareLoader(yaml.SafeLoader):
    """YAML loader supporting Docker Compose !reset overrides."""


_ResetAwareLoader.add_constructor(
    "!reset", lambda loader, node: None
)


def _load_yaml(path: Path) -> dict[str, Any]:
    return yaml.load(path.read_text(encoding="utf-8"), Loader=_ResetAwareLoader)


def test_compose_services_ports_profiles_and_security() -> None:
    """compose.yaml preserves Phase 2 services and adds Phase 3 services safely."""
    data = _load_yaml(ROOT / "compose.yaml")
    services = data["services"]
    assert set(services) == {"backend", "frontend", "mlops-dashboard", "prometheus", "grafana"}

    expected_ports = {
        "backend": "127.0.0.1:8000:8000",
        "frontend": "127.0.0.1:8501:8501",
        "mlops-dashboard": "127.0.0.1:8502:8502",
        "prometheus": "127.0.0.1:9090:9090",
        "grafana": "127.0.0.1:3000:3000",
    }
    for name, port_mapping in expected_ports.items():
        svc = services[name]
        assert port_mapping in svc["ports"]
        assert "no-new-privileges:true" in svc["security_opt"]
        assert "ALL" in svc["cap_drop"]

    # Interview frontend must never receive admin tokens.
    frontend_env = services["frontend"]["environment"]
    assert "MLOPS_ADMIN_TOKEN" not in frontend_env
    assert "MLOPS_DASHBOARD_ACCESS_TOKEN" not in frontend_env

    # Dashboard depends on backend healthy and consumes service DNS.
    dash = services["mlops-dashboard"]
    assert dash["depends_on"]["backend"]["condition"] == "service_healthy"
    assert dash["environment"]["BACKEND_URL"] == "http://backend:8000"

    # Prometheus and Grafana stay gated behind monitoring profile and mount Person 2's configs.
    for mon_svc in ("prometheus", "grafana"):
        assert services[mon_svc]["profiles"] == ["monitoring"]
    assert "./monitoring/prometheus/prometheus.yml:/etc/prometheus/prometheus.yml:ro" in services["prometheus"]["volumes"]
    assert "./monitoring/grafana/grafana.ini:/etc/grafana/grafana.ini:ro" in services["grafana"]["volumes"]
    assert "mlops_admin_token" in services["prometheus"]["secrets"]
    assert "grafana_admin_password" in services["grafana"]["secrets"]
    assert "mlops_admin_token" in data["secrets"]
    assert "grafana_admin_password" in data["secrets"]

    grafana_env = services["grafana"]["environment"]
    assert grafana_env["INTERVIEW_PROMETHEUS_URL"] == "http://prometheus:9090"
    assert grafana_env["GF_AUTH_ANONYMOUS_ENABLED"] == "false"
    assert grafana_env["GF_USERS_ALLOW_SIGN_UP"] == "false"

    # Persistent volumes declared at top-level.
    for vol_name in ("governance_data", "monitoring_data", "prometheus_data", "grafana_data"):
        assert vol_name in data["volumes"]


def test_compose_ghcr_includes_mlops_dashboard() -> None:
    """compose.ghcr.yaml overrides backend, frontend, and mlops-dashboard with GHCR images."""
    data = _load_yaml(ROOT / "compose.ghcr.yaml")
    services = data["services"]
    assert set(services) == {"backend", "frontend", "mlops-dashboard"}
    for name in ("backend", "frontend", "mlops-dashboard"):
        assert f"/${{GHCR_REPOSITORY:?Set lowercase owner/repository}}/{name}:" in services[name]["image"]
        assert services[name]["build"] is None


def test_env_example_contains_placeholders_without_real_secrets() -> None:
    """Shared .env.example covers Spec Section 18 variables using safe placeholders."""
    text = (ROOT / ".env.example").read_text(encoding="utf-8")
    required_keys = (
        "COMPOSE_MODEL_BUNDLE",
        "COMPOSE_BACKEND_UID",
        "COMPOSE_BACKEND_GID",
        "INTERVIEW_MODEL_BUNDLE",
        "INTERVIEW_MODEL_CATALOG",
        "MLOPS_GOVERNANCE_DB",
        "MLOPS_MONITORING_DB",
        "MLOPS_REFERENCE_DIR",
        "MLOPS_ADMIN_SERVICE_ID",
        "MLOPS_ADMIN_TOKEN",
        "MLOPS_DASHBOARD_ACCESS_TOKEN",
        "BACKEND_URL",
        "BACKEND_TIMEOUT_SECONDS",
        "FRONTEND_MODE",
        "GRAFANA_URL",
        "PROMETHEUS_URL",
        "GF_SECURITY_ADMIN_PASSWORD",
        "WANDB_API_KEY",
        "WANDB_BASE_URL",
        "WANDB_ENTITY",
        "WANDB_PROJECT",
        "WANDB_REGISTRY_MODEL",
        "WANDB_DASHBOARD_URL",
    )
    parsed: dict[str, str] = {}
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        key, _, val = stripped.partition("=")
        parsed[key] = val
    for key in required_keys:
        assert key in parsed
    assert parsed["MLOPS_ADMIN_TOKEN"].startswith("REPLACE_")
    assert parsed["MLOPS_DASHBOARD_ACCESS_TOKEN"].startswith("REPLACE_")
    assert parsed["GF_SECURITY_ADMIN_PASSWORD"].startswith("REPLACE_")
    assert parsed["WANDB_API_KEY"].startswith("REPLACE_")


def test_workflows_dockerignore_and_delivery_allowlist_consistent() -> None:
    """CI/delivery YAML parses cleanly, preserves Frontend CI, and ships public dashboard files."""
    ci = _load_yaml(ROOT / ".github/workflows/frontend-ci.yml")
    delivery = _load_yaml(ROOT / ".github/workflows/ghcr-delivery.yml")

    assert ci["name"] == "Frontend CI"
    assert "phase-3-integration" in ci["on"]["push"]["branches"]
    assert "mlops_dashboard/**" in ci["on"]["push"]["paths"]
    assert "mlops_dashboard/**" in ci["on"]["pull_request"]["paths"]
    assert "Frontend CI" in delivery["on"]["workflow_run"]["workflows"]

    matrix_components = {item["component"] for item in delivery["jobs"]["publish"]["strategy"]["matrix"]["include"]}
    assert matrix_components == {"frontend", "backend", "mlops-dashboard"}

    delivery_text = (ROOT / ".github/workflows/ghcr-delivery.yml").read_text(encoding="utf-8")
    dockerignore_text = (ROOT / ".dockerignore").read_text(encoding="utf-8")
    runtime_files = (
        "mlops_dashboard/Dockerfile",
        "mlops_dashboard/requirements.txt",
        "mlops_dashboard/__init__.py",
        "mlops_dashboard/app.py",
        "mlops_dashboard/views.py",
        "mlops_dashboard/api_client.py",
        "mlops_dashboard/config.py",
        "mlops_dashboard/params.yaml",
    )
    for rel in runtime_files:
        assert rel in delivery_text
        assert f"!{rel}" in dockerignore_text
    for phase3_rel in (
        "requirements-phase3-monitoring.txt",
        "src/api/model_management.py",
        "src/api/monitoring_binding.py",
        "src/api/monitoring_routes.py",
        "src/governance/store.py",
        "src/monitoring",
        "src/models/phase3",
        "frontend/components.py",
        "frontend/.streamlit/config.toml",
    ):
        assert phase3_rel in delivery_text
        assert f"!{phase3_rel}" in dockerignore_text
    assert "mlops_dashboard/tests" not in delivery_text


def test_dashboard_client_against_live_asgi_backend_contract(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Dashboard client communicates cleanly with actual FastAPI ASGI lifecycle on Phase 2/3 boundary."""
    fastapi = pytest.importorskip("fastapi")
    _ = fastapi
    from dataclasses import replace

    from fastapi.testclient import TestClient

    from mlops_dashboard.api_client import BackendAPIClient, DashboardAPIError
    from mlops_dashboard.config import load_settings
    from src.api.app import create_app, read_settings

    monkeypatch.setenv("MLOPS_ADMIN_TOKEN", "asgi-test-admin-token")
    monkeypatch.setenv("MLOPS_DASHBOARD_ACCESS_TOKEN", "asgi-test-gate-token")
    monkeypatch.setenv("MLOPS_ADMIN_SERVICE_ID", "asgi-test-dashboard-service")
    monkeypatch.setenv("MLOPS_GOVERNANCE_DB", str(tmp_path / "governance.sqlite3"))
    monkeypatch.delenv("INTERVIEW_MODEL_CATALOG", raising=False)
    monkeypatch.delenv("MLOPS_MONITORING_PARAMS", raising=False)
    dash_settings = load_settings(ROOT / "mlops_dashboard/params.yaml")
    client = BackendAPIClient(dash_settings)

    api_settings = replace(read_settings(), bundle=tmp_path / "missing-bundle")
    with TestClient(create_app(api_settings)) as asgi_client:
        # Unauthenticated admin route must fail closed with HTTP 401.
        assert asgi_client.get("/models/active").status_code == 401

        def route_to_asgi(method: str, url: str, **kwargs: Any) -> requests.Response:
            path = url.removeprefix(dash_settings.backend_url)
            resp = asgi_client.request(
                method,
                path,
                headers=kwargs.get("headers"),
                params=kwargs.get("params"),
                json=kwargs.get("json"),
            )
            out = requests.Response()
            out.status_code = resp.status_code
            out._content = resp.content
            return out

        with patch("mlops_dashboard.api_client.requests.request", side_effect=route_to_asgi):
            health = client.get_health()
            assert health == {"status": "ok", "model_ready": False}

            with pytest.raises(DashboardAPIError) as model_info_err:
                client.get_model_info()
            assert model_info_err.value.status_code == 503
            assert model_info_err.value.code == "model_unavailable"

            active = client.get_active_model()
            assert active["model_version"] is None
            assert active["model_ready"] is False

            catalog = client.list_models()
            assert catalog["models"][0]["model_version"] == "1.0.0"

            audit = client.get_governance_audit()
            assert audit["items"] == []
            assert audit["total"] == 0
