"""Compose the monitoring branch's real components without importing FastAPI app state."""
from __future__ import annotations

from dataclasses import asdict, replace
from importlib.metadata import version
import os
from pathlib import Path
from typing import Any, Callable

import yaml

from src.api.model_runtime import RuntimeSnapshot


class MonitoringBinding:
    """Bridge Person 2 types and lifecycle to the single authoritative executor."""

    def __init__(self, path: Path, capture: Callable, execute: Callable, request_factory: Callable,
                 context_factory: Callable, digest_for: Callable[[str], str | None],
                 *, isolated_root: Path | None = None) -> None:
        from src.api.monitoring_routes import create_monitoring_router
        from src.monitoring.config import load_settings
        from src.monitoring.drift import DriftAssessor, EVIDENTLY_VERSION, load_drift_settings
        from src.monitoring.jobs import InferenceAdapter, JobManager, RuntimeIdentity
        from src.monitoring.metrics import MonitoringMetrics, load_metrics_settings
        from src.monitoring.metrics_routes import create_metrics_router
        from src.monitoring.references import (
            bind_model_reference, load_reference, load_reference_settings, load_training_cohort,
            prepare_reference, sha256_identifier,
        )
        from src.monitoring.service import MonitoringService
        from src.monitoring.simulation import load_simulation_settings

        section = yaml.safe_load(path.read_text(encoding='utf-8-sig'))['phase3_monitoring']
        ref = load_reference_settings(path)
        store_settings = load_settings(path)
        if isolated_root is not None:
            configured_db = (path.parent / section['database_path']).resolve()
            configured_ref = (path.parent / section['reference']['reference_dir']).resolve()
            scope = isolated_root.resolve()
            if not configured_db.is_relative_to(scope) or not configured_ref.is_relative_to(scope):
                raise ValueError('Demo monitoring needs an isolated database and reference directory')
            production_path = os.environ.get('MLOPS_MONITORING_PARAMS')
            override = os.environ.get('MLOPS_MONITORING_DB')
            if production_path:
                production_settings = Path(production_path).resolve()
                production = yaml.safe_load(production_settings.read_text(encoding='utf-8-sig'))['phase3_monitoring']
                production_db = (production_settings.parent / (override or production['database_path'])).resolve()
                production_ref = (production_settings.parent / production['reference']['reference_dir']).resolve()
                if configured_db == production_db or configured_ref == production_ref:
                    raise ValueError('Demo monitoring paths overlap production settings')
            elif override and configured_db == Path(override).resolve():
                raise ValueError('Demo monitoring database overlaps production settings')
            store_settings = replace(store_settings, database_path=configured_db)
            ref = replace(ref, reference_dir=configured_ref)
        if version('evidently') != EVIDENTLY_VERSION:
            raise ValueError('Monitoring requires the reviewed Evidently dependency')
        cohort = load_training_cohort(ref, include_human_labels=True)
        vocabulary, reference = prepare_reference(ref)
        if cohort.vocabulary.vocabulary_digest != vocabulary.vocabulary_digest:
            raise ValueError('Monitoring training cohort and reference vocabulary differ')
        self.telemetry = MonitoringService(store_settings, vocabulary)
        self.enabled = False
        reviewed = section.get('reference_bindings', {})

        def identity(version: str, checksum: str) -> RuntimeIdentity:
            return RuntimeIdentity(model_version=version, runtime_manifest_sha256=checksum,
                                   vocabulary_digest=vocabulary.vocabulary_digest)

        def describe(snapshot: RuntimeSnapshot) -> RuntimeIdentity:
            if snapshot.manifest_sha256 is None:
                raise ValueError('Serving snapshot has no verified manifest identity')
            return identity(snapshot.model_version, snapshot.manifest_sha256)

        def lookup(version: str) -> RuntimeIdentity | None:
            checksum = digest_for(version)
            return identity(version, checksum) if checksum else None

        def provide(value: RuntimeIdentity) -> Any:
            """Prefer a verified model-specific distribution when one is provisioned."""
            bound = bind_model_reference(
                reference, model_version=value.model_version, runtime_manifest_sha256=value.runtime_manifest_sha256,
            )
            reference_id = reviewed.get(value.runtime_manifest_sha256)
            if reference_id is None:
                return bound
            sha256_identifier(reference_id)
            loaded = load_reference(ref.reference_dir / (reference_id + '.json'), expected_reference_id=reference_id)
            metadata = loaded.to_dict()
            if any(metadata[key] != expected for key, expected in bound.to_dict().items() if key != 'predictions'):
                raise ValueError('Provisioned prediction distribution has a different reference identity')
            return loaded

        adapter = InferenceAdapter(
            capture_runtime=capture, describe_runtime=describe, execute_prediction=execute,
            request_factory=request_factory, context_factory=context_factory, lookup_identity=lookup,
        )
        self.manager = JobManager(
            self.telemetry.store, load_simulation_settings(path),
            cohort, DriftAssessor(load_drift_settings(path), ref.reference_dir), adapter=adapter,
            reference_provider=provide,
        )
        self.metrics = MonitoringMetrics(
            load_metrics_settings(path), self.telemetry.store,
            diagnostics=lambda: (self.telemetry.state(),), dependencies_ready=lambda: self.enabled,
        )
        self.routers = (create_monitoring_router(self.manager), create_metrics_router(self.metrics))

    def start(self) -> None:
        """Initialize telemetry then recover the single job controller."""
        self.telemetry.initialize()
        self.manager.start()
        self.enabled = self.telemetry.state().ready

    def stop(self) -> None:
        """Drain simulation work before closing the logger and runtime."""
        self.enabled = False
        try:
            self.manager.stop()
        finally:
            self.telemetry.shutdown()

    def set_runtime(self, version: str | None) -> None:
        """Notify the metrics adapter after runtime publication."""
        self.metrics.set_runtime(version)

    def features(self, candidate: str, reference: str) -> dict[str, Any]:
        """Convert Person 2's exact feature record to the shared shape."""
        return asdict(self.telemetry.extract_monitoring_features(candidate, reference))

    def reject(self, version: str | None, source: str, code: str) -> None:
        """Account once for failures before entering inference."""
        self.telemetry.record_prediction_error(model_version=version, source=source, code=code)
        self.metrics.begin_attempt(model_version=version, source=source).reject()

    def complete(self, values: dict[str, Any]) -> None:
        """Complete metrics once and persist the same typed event once."""
        from src.monitoring.schemas import PredictionEvent

        event = PredictionEvent(**values)
        try:
            self.metrics.begin_attempt(model_version=event.model_version, source=event.source).complete(event)
        finally:
            self.telemetry.record_prediction(event)
