"""Isolated administrator-only monitoring router; no Phase 2 app/global handlers.

Person 1 mounts create_monitoring_router(manager) and owns manager lifecycle.
Authentication runs before body/query validation. No production adapter is built
here, and no request can submit trusted source, labels, snapshots or versions.
"""

from __future__ import annotations

import os
import secrets
from collections.abc import Callable
from typing import TYPE_CHECKING, Literal

from fastapi import APIRouter, Depends, Request
from fastapi.exceptions import RequestValidationError
from fastapi.routing import APIRoute
from fastapi.security import HTTPBearer
from pydantic import BaseModel, ConfigDict, Field, StrictInt, ValidationError
from starlette.responses import JSONResponse

from src.monitoring.errors import MonitoringError
from src.monitoring.schemas import QUALITY_CLASSES, SOURCES, identifier, utc_timestamp
from src.monitoring.storage import StorageConflict, StorageError

if TYPE_CHECKING:
    from src.monitoring.jobs import JobManager

_MESSAGES = {
    "authentication_required": "Administrator authentication is required.",
    "not_found": "The requested monitoring resource was not found.",
    "invalid_request": "Request validation failed.",
    "simulation_busy": "A simulation job is queued or running.",
    "state_conflict": "The monitoring state conflicts with this operation.",
    "job_capacity_exceeded": "Simulation job capacity has been reached.",
    "service_unavailable": "The monitoring service is unavailable.",
    "internal_error": "The monitoring operation could not be completed.",
}
_BEARER = HTTPBearer(auto_error=False)


class NormalRequest(BaseModel):
    """Public workload only; no trusted inference or telemetry metadata."""

    model_config = ConfigDict(extra="forbid")
    batch_size: StrictInt = Field(gt=0)
    seed: StrictInt = Field(ge=0, le=4294967295)


class DriftRequest(NormalRequest):
    """Frozen scenario names; accept no arbitrary text to transform or predict."""

    scenario: Literal[
        "short_answers",
        "long_answers",
        "unrelated_answers",
        "vocabulary_shift",
        "quality_distribution_shift",
    ]


class ResetRequest(BaseModel):
    """Reset accepts an empty object only (or no HTTP body)."""

    model_config = ConfigDict(extra="forbid")


def _error(code: str, status: int) -> JSONResponse:
    """Build the shared error envelope using only static reviewed messages."""
    return JSONResponse(
        {"detail": {"code": code, "message": _MESSAGES[code]}},
        status_code=status,
        headers={"WWW-Authenticate": "Bearer"} if status == 401 else None,
    )


def _query(request: Request, allowed: set[str]) -> dict:
    """Strictly parse query strings without echoing malicious inputs or SQL."""
    pairs = list(request.query_params.multi_items())
    if any(key not in allowed for key, _ in pairs) or len({key for key, _ in pairs}) != len(pairs):
        raise MonitoringError("invalid_request", 422)
    values: dict = dict(pairs)
    for key, default, minimum, maximum in (("limit", 50, 1, 200), ("offset", 0, 0, None)):
        if key not in allowed:
            continue
        value = values.get(key, str(default))
        values[key] = _page_number(value, minimum, maximum)
    try:
        _validate_filters(values)
    except ValueError:
        raise MonitoringError("invalid_request", 422) from None
    return values


def _page_number(value: str, minimum: int, maximum: int | None) -> int:
    """Parse bounded limit/nonnegative offset without leaking integer-parser errors."""
    if not value.isascii() or not value.isdecimal():
        raise MonitoringError("invalid_request", 422)
    try:
        number = int(value)
    except ValueError:
        raise MonitoringError("invalid_request", 422) from None
    if number < minimum or (maximum is not None and number > maximum):
        raise MonitoringError("invalid_request", 422)
    return number


def _validate_filters(values: dict) -> None:
    """Validate exact version/class/source identifiers and UTC range semantics."""
    if "model_version" in values:
        identifier(values["model_version"])
    if "source" in values and values["source"] not in SOURCES:
        raise MonitoringError("invalid_request", 422)
    if "predicted_quality" in values and values["predicted_quality"] not in QUALITY_CLASSES:
        raise MonitoringError("invalid_request", 422)
    for key in ("start_time", "end_time"):
        if key in values:
            values[key] = utc_timestamp(values[key])
    if (
        values.get("start_time")
        and values.get("end_time")
        and values["start_time"] > values["end_time"]
    ):
        raise MonitoringError("invalid_request", 422)


def _run_identifier(run_id: str) -> None:
    """Validate opaque resource syntax without echoing the supplied identifier."""
    try:
        identifier(run_id)
    except ValueError:
        raise MonitoringError("invalid_request", 422) from None


class AuthenticatedRoute(APIRoute):
    """Scope authentication and the new validation envelope to this router."""

    token_provider = staticmethod(lambda: os.environ.get("MLOPS_ADMIN_TOKEN"))

    def get_route_handler(self) -> Callable:
        """Authorize before FastAPI parses inputs, including malformed JSON."""
        handler = super().get_route_handler()

        async def guarded(request: Request):
            try:
                expected = self.token_provider()
                headers = request.headers.getlist("authorization")
                parts = headers[0].split() if len(headers) == 1 else []
                if (
                    not expected
                    or len(parts) != 2
                    or parts[0].lower() != "bearer"
                    or not secrets.compare_digest(parts[1].encode(), expected.encode())
                ):
                    return _error("authentication_required", 401)
                return await handler(request)
            except (RequestValidationError, ValidationError):
                return _error("invalid_request", 422)
            except MonitoringError as exc:
                code = exc.code if exc.code in _MESSAGES else "service_unavailable"
                return _error(code, exc.status)
            except StorageConflict as exc:
                if exc.code == "job_capacity_exceeded":
                    return _error(exc.code, 429)
                code = "simulation_busy" if exc.code == "simulation_busy" else "state_conflict"
                return _error(code, 409)
            except StorageError:
                return _error("service_unavailable", 503)
            except Exception:
                return _error("internal_error", 500)

        return guarded


def create_monitoring_router(
    manager: JobManager,
    *,
    token_provider: Callable[[], str | None] | None = None,
) -> APIRouter:
    """Return routes only; Person 1 supplies manager/adapter and lifespan wiring.

    Token lookup is per request for rotation. The default reads the server-only
    MLOPS_ADMIN_TOKEN. No token, weak global exception handler, or public metadata
    fallback is installed by import or router construction.
    """
    get_token = token_provider or (lambda: os.environ.get("MLOPS_ADMIN_TOKEN"))

    class ConfiguredRoute(AuthenticatedRoute):
        token_provider = staticmethod(get_token)

    router = APIRouter(
        prefix="/monitoring",
        tags=["monitoring"],
        route_class=ConfiguredRoute,
        dependencies=[Depends(_BEARER)],
    )

    @router.get("/predictions")
    def predictions(request: Request) -> dict:
        """Page retained privacy-safe events; simulation/user filters are exact."""
        return manager.store.list_predictions(
            **_query(
                request,
                {
                    "limit",
                    "offset",
                    "model_version",
                    "predicted_quality",
                    "source",
                    "start_time",
                    "end_time",
                },
            )
        )

    @router.post("/run-normal", status_code=202)
    def run_normal(body: NormalRequest, request: Request) -> dict:
        """Accept a bounded, reproducible baseline batch asynchronously."""
        _query(request, set())
        return manager.submit(**body.model_dump())

    @router.post("/induce-drift", status_code=202)
    def induce_drift(body: DriftRequest, request: Request) -> dict:
        """Accept one approved controlled scenario against the captured runtime."""
        _query(request, set())
        return manager.submit(**body.model_dump())

    @router.get("/runs/{run_id}")
    def run(run_id: str, request: Request) -> dict:
        """Read exact durable progress; unknown IDs return the new 404 envelope."""
        _query(request, set())
        _run_identifier(run_id)
        job = manager.store.get_job(run_id)
        if job is None:
            raise MonitoringError("not_found", 404)
        return job.to_dict()

    @router.get("/status")
    def status(request: Request) -> dict:
        """Read serving/user status by default, or a trusted historical partition."""
        return manager.status(**_query(request, {"model_version", "source"}))

    @router.get("/history")
    def history(request: Request) -> dict:
        """Read complete retained assessments; resets never erase evidence."""
        return manager.store.list_history(
            **_query(request, {"limit", "offset", "model_version", "source"})
        )

    @router.post("/reset")
    async def reset(request: Request) -> dict:
        """Reset both simulation windows atomically, with no cancellation/deletion."""
        _query(request, set())
        body = await request.body()
        if body:
            ResetRequest.model_validate_json(body)
        return manager.reset()

    return router
