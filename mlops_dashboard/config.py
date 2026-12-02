"""Configuration loading and fail-closed secret validation for the MLOps dashboard."""

from __future__ import annotations

from dataclasses import dataclass, field
import hmac
import math
import os
from pathlib import Path
from urllib.parse import urlsplit

import yaml

VALID_LOG_LEVELS = frozenset({"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"})


class ConfigurationError(ValueError):
    """Raised when required dashboard secrets or settings are missing or invalid."""


@dataclass(frozen=True)
class DashboardSettings:
    """Validated runtime configuration for the MLOps administration dashboard."""

    title: str
    subtitle: str
    log_level: str
    backend_url: str
    timeout_seconds: float
    poll_interval_seconds: float
    default_page_limit: int
    max_page_limit: int
    max_reason_chars: int
    default_simulation_batch_size: int
    default_simulation_seed: int
    admin_token: str = field(repr=False)
    dashboard_access_token: str = field(repr=False)
    grafana_url: str | None
    prometheus_url: str | None
    wandb_dashboard_url: str | None
    wandb_registry_model: str | None
    quality_labels: tuple[str, ...]
    drift_scenarios: tuple[str, ...]
    monitoring_sources: tuple[str, ...]
    audit_actions: tuple[str, ...]


def _validate_http_url(raw_url: str, name: str, *, allow_query_or_fragment: bool = False) -> str:
    """Validate an HTTP(S) URL without embedded credentials."""
    cleaned = raw_url.strip().rstrip("/")
    parsed = urlsplit(cleaned)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ConfigurationError(f"{name} must be a valid HTTP(S) URL")
    if parsed.username or parsed.password:
        raise ConfigurationError(f"{name} must not contain embedded credentials")
    if not allow_query_or_fragment and (parsed.query or parsed.fragment):
        raise ConfigurationError(f"{name} must not contain a query string or fragment")
    try:
        _ = parsed.port
    except ValueError as exc:
        raise ConfigurationError(f"{name} contains an invalid port") from exc
    return cleaned


def _optional_url(env_name: str, default_value: str | None) -> str | None:
    """Resolve an optional external UI URL override without storing empty strings."""
    raw = os.environ.get(env_name)
    value = default_value if raw is None else raw.strip()
    if not value:
        return None
    return _validate_http_url(value, env_name, allow_query_or_fragment=True)


def _require_secret(env_name: str) -> str:
    """Read a required secret environment variable and fail closed when absent."""
    value = os.environ.get(env_name)
    if value is None or not value.strip():
        raise ConfigurationError(
            f"Missing required secret environment variable: {env_name}."
        )
    return value.strip()


def load_settings(path: Path | None = None) -> DashboardSettings:
    """Load non-secret YAML defaults and required server-side runtime secrets."""
    config_path = path or Path(
        os.environ.get("MLOPS_DASHBOARD_PARAMS", Path(__file__).with_name("params.yaml"))
    )
    try:
        data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ConfigurationError("Dashboard params file must parse to a YAML mapping")

        app_cfg = data["app"]
        backend_cfg = data["backend"]
        links_cfg = data.get("external_links", {})
        conv_cfg = data["conventions"]

        backend_url = _validate_http_url(
            os.environ.get("BACKEND_URL", str(backend_cfg["url"])),
            "BACKEND_URL",
            allow_query_or_fragment=False,
        )
        timeout_seconds = float(
            os.environ.get("BACKEND_TIMEOUT_SECONDS", backend_cfg["timeout_seconds"])
        )
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ConfigurationError("BACKEND_TIMEOUT_SECONDS must be positive and finite")

        poll_interval_seconds = float(app_cfg["poll_interval_seconds"])
        if not math.isfinite(poll_interval_seconds) or poll_interval_seconds <= 0:
            raise ConfigurationError("poll_interval_seconds must be positive and finite")

        default_page_limit = int(app_cfg["default_page_limit"])
        max_page_limit = int(app_cfg["max_page_limit"])
        max_reason_chars = int(app_cfg["max_reason_chars"])
        default_simulation_batch_size = int(app_cfg["default_simulation_batch_size"])
        default_simulation_seed = int(app_cfg["default_simulation_seed"])
        if not 1 <= default_page_limit <= max_page_limit:
            raise ConfigurationError("default_page_limit must be between 1 and max_page_limit")
        if max_reason_chars <= 0:
            raise ConfigurationError("max_reason_chars must be positive")
        if default_simulation_batch_size <= 0:
            raise ConfigurationError("default_simulation_batch_size must be positive")
        if not 0 <= default_simulation_seed <= 4294967295:
            raise ConfigurationError("default_simulation_seed must be in 0..4294967295")

        log_level = str(app_cfg["log_level"]).upper()
        if log_level not in VALID_LOG_LEVELS:
            raise ConfigurationError("invalid log_level")

        admin_token = _require_secret("MLOPS_ADMIN_TOKEN")
        dashboard_access_token = _require_secret("MLOPS_DASHBOARD_ACCESS_TOKEN")
        if hmac.compare_digest(
            admin_token.encode("utf-8"), dashboard_access_token.encode("utf-8")
        ):
            raise ConfigurationError(
                "MLOPS_DASHBOARD_ACCESS_TOKEN and MLOPS_ADMIN_TOKEN must be separate tokens."
            )

        grafana_url = _optional_url("GRAFANA_URL", links_cfg.get("grafana_url"))
        prometheus_url = _optional_url("PROMETHEUS_URL", links_cfg.get("prometheus_url"))
        wandb_dashboard_url = _optional_url(
            "WANDB_DASHBOARD_URL", links_cfg.get("wandb_dashboard_url")
        )
        raw_registry = os.environ.get(
            "WANDB_REGISTRY_MODEL", links_cfg.get("wandb_registry_model") or ""
        ).strip()
        wandb_registry_model = raw_registry or None

        return DashboardSettings(
            title=str(app_cfg["title"]),
            subtitle=str(app_cfg["subtitle"]),
            log_level=log_level,
            backend_url=backend_url,
            timeout_seconds=timeout_seconds,
            poll_interval_seconds=poll_interval_seconds,
            default_page_limit=default_page_limit,
            max_page_limit=max_page_limit,
            max_reason_chars=max_reason_chars,
            default_simulation_batch_size=default_simulation_batch_size,
            default_simulation_seed=default_simulation_seed,
            admin_token=admin_token,
            dashboard_access_token=dashboard_access_token,
            grafana_url=grafana_url,
            prometheus_url=prometheus_url,
            wandb_dashboard_url=wandb_dashboard_url,
            wandb_registry_model=wandb_registry_model,
            quality_labels=tuple(conv_cfg["quality_labels"]),
            drift_scenarios=tuple(conv_cfg["drift_scenarios"]),
            monitoring_sources=tuple(conv_cfg["monitoring_sources"]),
            audit_actions=tuple(conv_cfg["audit_actions"]),
        )
    except ConfigurationError:
        raise
    except (OSError, KeyError, TypeError, AttributeError, ValueError, yaml.YAMLError) as exc:
        raise ConfigurationError(f"Invalid dashboard configuration: {exc}") from exc


def verify_dashboard_access_token(submitted_token: str, settings: DashboardSettings) -> bool:
    """Perform constant-time verification against the server-side access token."""
    if not isinstance(submitted_token, str):
        return False
    candidate = submitted_token.strip()
    if not candidate:
        return False
    return hmac.compare_digest(
        candidate.encode("utf-8"),
        settings.dashboard_access_token.encode("utf-8"),
    )
