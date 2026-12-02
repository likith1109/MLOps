"""Monitoring-only local demo and actual offline feature evidence, params.yaml driven.

This executable deliberately has no inference fallback. The standalone API is
usable for auth/pagination/degraded-state review; production jobs require Person
1's adapter in her app. Offline feature evidence never claims model predictions.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from statistics import fmean
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from fastapi import FastAPI

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.monitoring.config import load_settings
from src.monitoring.drift import DriftAssessor, evidently_column_test, load_drift_settings
from src.monitoring.features import extract_monitoring_features
from src.monitoring.jobs import JobManager
from src.monitoring.references import (
    load_reference_settings,
    load_training_cohort,
    prepare_reference,
)
from src.monitoring.schemas import FEATURE_NAMES, FEATURE_SCHEMA_VERSION, SCENARIOS
from src.monitoring.simulation import load_simulation_settings, plan_inputs
from src.monitoring.storage import SQLiteStore

LOGGER = logging.getLogger(__name__)


def offline_feature_report(params_path: Path) -> dict:
    """Calculate six feature comparisons on verified real train data, without inference."""
    import yaml

    cfg = yaml.safe_load(params_path.read_text())["phase3_monitoring"]["demo"]
    settings = load_reference_settings(params_path)
    cohort = load_training_cohort(settings, include_human_labels=True)
    _, reference = prepare_reference(settings)
    simulation = load_simulation_settings(params_path)
    drift = load_drift_settings(params_path)
    results = {}
    for scenario in (None, *SCENARIOS):
        inputs = plan_inputs(
            cohort, simulation, batch_size=cfg["batch_size"], seed=cfg["seed"], scenario=scenario
        )
        features = [
            extract_monitoring_features(
                item.payload["candidate_answer"],
                item.payload["reference_answer"],
                vocabulary=cohort.vocabulary,
            )
            for item in inputs
        ]
        statistics = {}
        for name in FEATURE_NAMES:
            ref = [
                getattr(row, name) for row in reference.features if getattr(row, name) is not None
            ]
            cur = [getattr(row, name) for row in features if getattr(row, name) is not None]
            test = evidently_column_test(
                ref,
                cur,
                method=drift.numerical_method,
                threshold=drift.feature_thresholds[name],
                categorical=False,
            )
            statistics[name] = {
                "reference_support": len(ref),
                "current_support": len(cur),
                "reference_mean": fmean(ref),
                "current_mean": fmean(cur),
                **test.to_dict(),
            }
        count = sum(row["drift_detected"] for row in statistics.values())
        results[scenario or "normal"] = {
            "features": statistics,
            "drifted_feature_count": count,
            "data_drift_status": "drift_detected"
            if count / len(FEATURE_NAMES) >= drift.drift_share
            else "no_drift",
        }
    return {
        "mode": "offline_features_only_no_model_inference",
        "evidently_version": "0.7.23",
        "dataset_sha256": settings.expected_sha256,
        "cohort_digest": cohort.cohort_digest,
        "reference_id": reference.reference_id,
        "reference_rows": len(reference.features),
        "vocabulary_digest": cohort.vocabulary.vocabulary_digest,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "seed": cfg["seed"],
        "batch_size": cfg["batch_size"],
        "policy": drift.to_dict(),
        "prediction_drift_status": "unavailable",
        "model_version": None,
        "results": results,
    }


def create_demo_app(params_path: Path) -> FastAPI:
    """Construct standalone routes with no adapter, never fabricate a serving runtime."""
    from fastapi import FastAPI

    from src.api.monitoring_routes import create_monitoring_router

    ref_settings = load_reference_settings(params_path)
    cohort = load_training_cohort(ref_settings, include_human_labels=True)
    store = SQLiteStore(load_settings(params_path))
    manager = JobManager(
        store,
        load_simulation_settings(params_path),
        cohort,
        DriftAssessor(load_drift_settings(params_path), ref_settings.reference_dir),
        adapter=None,
        reference_provider=lambda _: None,
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        """Own only this standalone monitoring controller's startup and shutdown."""
        manager.start()
        try:
            yield
        finally:
            manager.stop()

    app = FastAPI(title="Person 2 monitoring components (no inference adapter)", lifespan=lifespan)
    app.include_router(create_monitoring_router(manager))
    return app


def main() -> None:
    """Run offline evidence or a separate local API; all paths/ports come from params."""
    import yaml

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--params", required=True, type=Path)
    parser.add_argument("--feature-demo", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    cfg = yaml.safe_load(args.params.read_text())["phase3_monitoring"]["demo"]
    if args.feature_demo:
        report = offline_feature_report(args.params)
        output = (args.params.resolve().parent / cfg["report_path"]).resolve()
        output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        LOGGER.info("offline_feature_report_written")
    else:
        import uvicorn

        uvicorn.run(create_demo_app(args.params), host=cfg["host"], port=cfg["port"], workers=1)


if __name__ == "__main__":
    main()
