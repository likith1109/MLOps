"""Explicit test-only executor; no trained model or production prediction evidence."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from threading import Event
from time import perf_counter
from uuid import uuid4

import pytest

from src.monitoring.drift import DriftAssessor
from src.monitoring.features import extract_monitoring_features
from src.monitoring.jobs import InferenceAdapter, JobManager, RuntimeIdentity
from src.monitoring.references import load_training_cohort
from src.monitoring.schemas import PredictionEvent
from src.monitoring.simulation import load_simulation_settings

from .reference_fixtures import RUNTIME_DIGEST


@dataclass(frozen=True)
class FixtureSnapshot:
    """Opaque immutable fixture; explicitly not a Person 1 model runtime."""

    identity: RuntimeIdentity


class FixtureExecutor:
    """Exercise transport/logging with a fixed fixture response, never a model."""

    def __init__(self, store, cohort):
        self.store, self.cohort = store, cohort
        self.active = FixtureSnapshot(
            RuntimeIdentity(
                model_version="1.0.0",
                runtime_manifest_sha256=RUNTIME_DIGEST,
                vocabulary_digest=cohort.vocabulary.vocabulary_digest,
            )
        )
        self.catalog = {self.active.identity.model_version: self.active.identity}
        self.calls = []
        self.captures = 0
        self.entered, self.release = Event(), Event()
        self.block = False
        self.fail_at = None
        self.omit_logging = False
        self.wrong_version = False

    def capture(self):
        self.captures += 1
        return self.active

    def execute(self, payload, *, runtime, context):
        self.entered.set()
        if self.block:
            assert self.release.wait(20), "Test failed to release executor gate"
        if self.fail_at == len(self.calls):
            raise RuntimeError("RAW_PRIVATE_ANSWER_AND_CREDENTIAL_MUST_NOT_PERSIST")
        started = perf_counter()
        # A constant transport fixture category. Not inference or a scientific result.
        quality = "Good"
        latency = (perf_counter() - started) * 1000
        self.calls.append((runtime, context, dict(payload)))
        if not self.omit_logging:
            features = extract_monitoring_features(
                payload["candidate_answer"],
                payload["reference_answer"],
                vocabulary=self.cohort.vocabulary,
            )
            self.store.append_prediction(
                PredictionEvent(
                    prediction_id=str(uuid4()),
                    timestamp=datetime.now(timezone.utc).isoformat(),
                    model_version=runtime.identity.model_version,
                    predicted_quality=quality,
                    latency_ms=latency,
                    **features.to_dict(),
                    source=context.source,
                    scenario=context.scenario,
                    batch_id=context.batch_id,
                    ground_truth=context.ground_truth,
                    status="success",
                    error_code=None,
                ),
                self.cohort.vocabulary,
            )
        return {
            "model_version": "2.0.0" if self.wrong_version else runtime.identity.model_version,
            "predicted_quality": quality,
        }

    def adapter(self):
        return InferenceAdapter(
            self.capture,
            lambda runtime: runtime.identity,
            self.execute,
            dict,
            lambda context: context,
            self.catalog.get,
        )


@pytest.fixture
def simulation_settings():
    return load_simulation_settings(Path(__file__).with_name("stage1_params.yaml"))


@pytest.fixture
def job_environment(
    store, reference_settings, drift_settings, bound_reference, simulation_settings
):
    cohort = load_training_cohort(reference_settings, include_human_labels=True)
    executor = FixtureExecutor(store, cohort)
    manager = JobManager(
        store,
        simulation_settings,
        cohort,
        DriftAssessor(drift_settings, reference_settings.reference_dir),
        adapter=executor.adapter(),
        reference_provider=lambda identity: (
            bound_reference if identity.model_version == bound_reference.model_version else None
        ),
    )
    manager.start()
    try:
        yield manager, executor, cohort
    finally:
        executor.release.set()
        manager.stop()


def wait_job(manager, run_id):
    """Join bounded fixture work through the single-worker queue, without polling."""
    manager._executor.submit(lambda: None).result(timeout=45)
    job = manager.store.get_job(run_id)
    assert job.status in ("completed", "failed")
    return job


def switch_runtime(executor):
    identity = replace(executor.active.identity, model_version="2.0.0")
    executor.active = FixtureSnapshot(identity)
    executor.catalog[identity.model_version] = identity
