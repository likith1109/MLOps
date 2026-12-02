"""Server-side HTTP client for shared FastAPI Phase 2 & Phase 3 endpoints."""

from __future__ import annotations

import logging
from typing import Any

import requests

from mlops_dashboard.config import DashboardSettings

LOGGER = logging.getLogger(__name__)


class DashboardAPIError(Exception):
    """Sanitized operational or contract failure returned from backend communication."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        code: str = "api_error",
        endpoint_unavailable: bool = False,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.endpoint_unavailable = endpoint_unavailable


def _sanitize_text(text: str, settings: DashboardSettings) -> str:
    """Scrub configured secrets so tokens never surface in errors or logs."""
    cleaned = text
    for secret in (settings.admin_token, settings.dashboard_access_token):
        if secret and secret in cleaned:
            cleaned = cleaned.replace(secret, "[REDACTED]")
    return cleaned


def _parse_error_response(
    response: requests.Response,
    settings: DashboardSettings,
) -> DashboardAPIError:
    """Convert Phase 2/Phase 3 HTTP error responses into sanitized DashboardAPIError."""
    status = response.status_code
    code = {
        401: "authentication_required",
        403: "forbidden",
        404: "not_found",
        409: "state_conflict",
        422: "invalid_request",
        429: "job_capacity_exceeded",
        500: "internal_error",
        503: "service_unavailable",
    }.get(status, f"http_{status}")
    message = f"Backend returned HTTP {status}."
    try:
        payload = response.json()
    except ValueError:
        payload = None

    if isinstance(payload, dict) and "detail" in payload:
        detail = payload["detail"]
        if isinstance(detail, dict):
            raw_code = detail.get("code")
            raw_msg = detail.get("message")
            if isinstance(raw_code, str) and raw_code.strip():
                code = raw_code.strip()
            if isinstance(raw_msg, str) and raw_msg.strip():
                message = _sanitize_text(raw_msg.strip(), settings)
        elif isinstance(detail, list) and detail:
            first = detail[0]
            if isinstance(first, dict) and isinstance(first.get("msg"), str):
                message = _sanitize_text(first["msg"].strip(), settings)

    endpoint_unavailable = status in {404, 501}
    return DashboardAPIError(
        message,
        status_code=status,
        code=code,
        endpoint_unavailable=endpoint_unavailable,
    )


class BackendAPIClient:
    """Server-side REST client injecting MLOPS_ADMIN_TOKEN only for admin operations."""

    def __init__(self, settings: DashboardSettings) -> None:
        self._settings = settings

    def _request(
        self,
        method: str,
        path: str,
        *,
        require_admin: bool = True,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Execute a single non-redirecting HTTP call and return decoded JSON dict."""
        url = f"{self._settings.backend_url}{path}"
        headers: dict[str, str] = {}
        if require_admin:
            headers["Authorization"] = f"Bearer {self._settings.admin_token}"

        clean_params = (
            {key: value for key, value in params.items() if value is not None}
            if params
            else None
        )

        try:
            response = requests.request(
                method=method,
                url=url,
                headers=headers,
                params=clean_params,
                json=json_body,
                timeout=self._settings.timeout_seconds,
                allow_redirects=False,
            )
        except requests.Timeout as exc:
            LOGGER.warning("Backend request timed out for %s %s", method, path)
            raise DashboardAPIError(
                "Backend request timed out. Check FastAPI responsiveness and timeout settings.",
                code="timeout",
            ) from exc
        except requests.ConnectionError as exc:
            LOGGER.warning("Backend connection failed for %s %s", method, path)
            raise DashboardAPIError(
                "Cannot reach the FastAPI backend. Check BACKEND_URL and that the backend service is running.",
                code="connection_error",
            ) from exc
        except requests.RequestException as exc:
            LOGGER.warning(
                "Backend request failed for %s %s (%s)", method, path, type(exc).__name__
            )
            raise DashboardAPIError(
                "Backend HTTP request failed due to a transport error.",
                code="request_error",
            ) from exc

        if 300 <= response.status_code < 400:
            raise DashboardAPIError(
                "Backend returned a redirect response, which is disallowed for administrative calls.",
                status_code=response.status_code,
                code="redirect_disallowed",
            )
        if not 200 <= response.status_code < 300:
            raise _parse_error_response(response, self._settings)

        try:
            data = response.json()
        except ValueError as exc:
            raise DashboardAPIError(
                "Backend returned invalid JSON.",
                status_code=response.status_code,
                code="invalid_json",
            ) from exc

        if not isinstance(data, dict):
            raise DashboardAPIError(
                "Unexpected backend response structure: expected a JSON object.",
                status_code=response.status_code,
                code="invalid_response_schema",
            )
        return data

    # --- Phase 2 public endpoints ---

    def get_health(self) -> dict[str, Any]:
        """GET /health — application liveness and startup model readiness."""
        return self._request("GET", "/health", require_admin=False)

    def get_model_info(self) -> dict[str, Any]:
        """GET /model/info — public active model metadata and limitations."""
        return self._request("GET", "/model/info", require_admin=False)

    # --- Person 1 model management & governance endpoints ---

    def list_models(self) -> dict[str, Any]:
        """GET /models — catalog of registered/local model versions."""
        return self._request("GET", "/models", require_admin=True)

    def get_active_model(self) -> dict[str, Any]:
        """GET /models/active — active runtime, persisted target, and registry sync state."""
        return self._request("GET", "/models/active", require_admin=True)

    def get_model_evaluations(self, model_version: str | None = None) -> dict[str, Any]:
        """GET /models/evaluation — stored evaluation summaries."""
        params = {"model_version": model_version} if model_version else None
        return self._request("GET", "/models/evaluation", require_admin=True, params=params)

    def promote_model(
        self,
        *,
        model_version: str,
        reason: str,
        expected_active_version: str | None,
    ) -> dict[str, Any]:
        """POST /models/promote — activate an eligible approved model version."""
        trimmed_version = model_version.strip()
        if not trimmed_version:
            raise DashboardAPIError("model_version must not be empty.", code="invalid_request")
        trimmed_reason = self._validate_reason(reason)
        payload = {
            "model_version": trimmed_version,
            "reason": trimmed_reason,
            "expected_active_version": expected_active_version,
        }
        return self._request("POST", "/models/promote", require_admin=True, json_body=payload)

    def rollback_model(
        self,
        *,
        reason: str,
        expected_active_version: str | None,
    ) -> dict[str, Any]:
        """POST /models/rollback — restore the previous eligible approved model version."""
        trimmed_reason = self._validate_reason(reason)
        payload = {
            "reason": trimmed_reason,
            "expected_active_version": expected_active_version,
        }
        return self._request("POST", "/models/rollback", require_admin=True, json_body=payload)

    def get_governance_audit(
        self,
        *,
        limit: int | None = None,
        offset: int = 0,
        model_version: str | None = None,
        action: str | None = None,
    ) -> dict[str, Any]:
        """GET /governance/audit — paginated newest-first audit records."""
        resolved_limit = limit if limit is not None else self._settings.default_page_limit
        self._validate_pagination(resolved_limit, offset)
        return self._request(
            "GET",
            "/governance/audit",
            require_admin=True,
            params={
                "limit": resolved_limit,
                "offset": offset,
                "model_version": model_version or None,
                "action": action or None,
            },
        )

    # --- Person 2 monitoring & drift endpoints ---

    def get_monitoring_status(
        self,
        *,
        model_version: str | None = None,
        source: str | None = None,
    ) -> dict[str, Any]:
        """GET /monitoring/status — drift & labeled performance status for a partition."""
        return self._request(
            "GET",
            "/monitoring/status",
            require_admin=True,
            params={
                "model_version": model_version or None,
                "source": source or None,
            },
        )

    def get_monitoring_predictions(
        self,
        *,
        limit: int | None = None,
        offset: int = 0,
        model_version: str | None = None,
        predicted_quality: str | None = None,
        source: str | None = None,
        start_time: str | None = None,
        end_time: str | None = None,
    ) -> dict[str, Any]:
        """GET /monitoring/predictions — privacy-safe prediction telemetry log."""
        resolved_limit = limit if limit is not None else self._settings.default_page_limit
        self._validate_pagination(resolved_limit, offset)
        return self._request(
            "GET",
            "/monitoring/predictions",
            require_admin=True,
            params={
                "limit": resolved_limit,
                "offset": offset,
                "model_version": model_version or None,
                "predicted_quality": predicted_quality or None,
                "source": source or None,
                "start_time": start_time or None,
                "end_time": end_time or None,
            },
        )

    def get_monitoring_history(
        self,
        *,
        model_version: str | None = None,
        source: str | None = None,
        limit: int | None = None,
        offset: int = 0,
    ) -> dict[str, Any]:
        """GET /monitoring/history — timestamped drift assessment history."""
        resolved_limit = limit if limit is not None else self._settings.default_page_limit
        self._validate_pagination(resolved_limit, offset)
        return self._request(
            "GET",
            "/monitoring/history",
            require_admin=True,
            params={
                "model_version": model_version or None,
                "source": source or None,
                "limit": resolved_limit,
                "offset": offset,
            },
        )

    def run_normal_monitoring(self, *, batch_size: int = 100, seed: int = 42) -> dict[str, Any]:
        """POST /monitoring/run-normal — start a baseline-like simulation batch."""
        self._validate_simulation_params(batch_size, seed)
        return self._request(
            "POST",
            "/monitoring/run-normal",
            require_admin=True,
            json_body={"batch_size": batch_size, "seed": seed},
        )

    def induce_drift(
        self,
        *,
        scenario: str,
        batch_size: int = 100,
        seed: int = 42,
    ) -> dict[str, Any]:
        """POST /monitoring/induce-drift — start an asynchronous drift simulation batch."""
        if scenario not in self._settings.drift_scenarios:
            raise DashboardAPIError(
                f"Unsupported drift scenario: {scenario}.",
                code="invalid_request",
            )
        self._validate_simulation_params(batch_size, seed)
        return self._request(
            "POST",
            "/monitoring/induce-drift",
            require_admin=True,
            json_body={"scenario": scenario, "batch_size": batch_size, "seed": seed},
        )

    def get_monitoring_run(self, run_id: str) -> dict[str, Any]:
        """GET /monitoring/runs/{run_id} — poll simulation job progress."""
        cleaned_id = run_id.strip()
        if not cleaned_id or "/" in cleaned_id:
            raise DashboardAPIError("Invalid run_id.", code="invalid_request")
        return self._request("GET", f"/monitoring/runs/{cleaned_id}", require_admin=True)

    def reset_monitoring(self) -> dict[str, Any]:
        """POST /monitoring/reset — start a fresh simulation monitoring window."""
        return self._request("POST", "/monitoring/reset", require_admin=True, json_body={})

    # --- Internal validation helpers ---

    def _validate_reason(self, reason: str) -> str:
        trimmed = reason.strip() if isinstance(reason, str) else ""
        if not trimmed or len(trimmed) > self._settings.max_reason_chars:
            raise DashboardAPIError(
                f"Reason must be a non-empty string up to {self._settings.max_reason_chars} characters.",
                code="invalid_request",
            )
        return trimmed

    def _validate_pagination(self, limit: int, offset: int) -> None:
        if not 1 <= limit <= self._settings.max_page_limit:
            raise DashboardAPIError(
                f"limit must be between 1 and {self._settings.max_page_limit}.",
                code="invalid_request",
            )
        if offset < 0:
            raise DashboardAPIError("offset must be non-negative.", code="invalid_request")

    def _validate_simulation_params(self, batch_size: int, seed: int) -> None:
        if batch_size <= 0:
            raise DashboardAPIError("batch_size must be a positive integer.", code="invalid_request")
        if not 0 <= seed <= 4294967295:
            raise DashboardAPIError(
                "seed must be an integer between 0 and 4294967295.",
                code="invalid_request",
            )
