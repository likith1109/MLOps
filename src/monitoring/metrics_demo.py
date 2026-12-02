"""Local protected metrics review, without inference or invented observations.

Reads actual persisted assessment state. No job recovery, runtime loading,
controller, fabricated prediction or counter replay is performed.
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from fastapi import FastAPI

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.monitoring.config import load_settings
from src.monitoring.metrics import MonitoringMetrics, load_metrics_settings
from src.monitoring.storage import SQLiteStore


def create_metrics_demo_app(params_path: Path) -> FastAPI:
    """Return a real protected route that explicitly has no inference/telemetry adapter."""
    from fastapi import FastAPI

    from src.monitoring.metrics_routes import create_metrics_router

    store = SQLiteStore(load_settings(params_path))
    metrics = MonitoringMetrics(
        load_metrics_settings(params_path),
        store,
        diagnostics=lambda: (),
        dependencies_ready=lambda: False,
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        """Open the private store without recovering/mutating any simulation jobs."""
        store.initialize()
        yield

    app = FastAPI(title="Person 2 metrics review (no inference adapter)", lifespan=lifespan)
    app.include_router(create_metrics_router(metrics))
    return app


def main() -> None:
    """Launch only on the params-configured local review address and port."""
    import uvicorn
    import yaml

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--params", required=True, type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    cfg = yaml.safe_load(args.params.read_text())["phase3_monitoring"]["metrics_demo"]
    uvicorn.run(
        create_metrics_demo_app(args.params),
        host=cfg["host"],
        port=cfg["port"],
        workers=1,
        access_log=False,
    )


if __name__ == "__main__":
    main()
