"""Separately mountable, authenticated GET /metrics adapter owned by Person 2."""

from __future__ import annotations

import os
from collections.abc import Callable

from fastapi import APIRouter, Depends, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.security import HTTPBearer
from starlette.responses import Response

from src.api.monitoring_routes import AuthenticatedRoute
from src.monitoring.jobs import MonitoringError
from src.monitoring.metrics import MetricsUnavailable, MonitoringMetrics


def create_metrics_router(
    metrics: MonitoringMetrics,
    *,
    token_provider: Callable[[], str | None] | None = None,
) -> APIRouter:
    """Protect scraping with the existing server-side admin secret, fail closed.

    Person 1 mounts this at the app root (not below /monitoring). Person 3 mounts
    the same secret as a Prometheus authorization.credentials_file. Nothing here
    changes the app, existing errors, public prediction behavior or network policy.
    """
    get_token = token_provider or (lambda: os.environ.get("MLOPS_ADMIN_TOKEN"))

    class ScrapeRoute(AuthenticatedRoute):
        token_provider = staticmethod(get_token)

    router = APIRouter(
        route_class=ScrapeRoute, dependencies=[Depends(HTTPBearer(auto_error=False))]
    )

    @router.get("/metrics", response_class=Response)
    async def exposition(request: Request) -> Response:
        """Scrapes have no body/query and never increment inference counters."""
        if request.query_params or await request.body():
            raise MonitoringError("invalid_request", 422)
        try:
            payload = await run_in_threadpool(metrics.render)
        except MetricsUnavailable:
            raise MonitoringError("service_unavailable", 503) from None
        return Response(
            payload, headers={"Content-Type": metrics.content_type, "Cache-Control": "no-store"}
        )

    return router
