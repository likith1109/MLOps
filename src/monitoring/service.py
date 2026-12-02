"""Nonfatal callable telemetry service for Person 1's future authoritative hooks."""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from threading import Lock
from types import MappingProxyType

from src.monitoring.config import MonitoringSettings
from src.monitoring.features import FixedVocabulary, extract_monitoring_features
from src.monitoring.schemas import (
    MonitoringFeatures,
    PredictionEvent,
    Source,
    clock_timestamp,
    error_code,
    identifier,
    source_context,
)
from src.monitoring.storage import SQLiteStore, StorageConflict

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class TelemetryState:
    """Internal component diagnostics, not a new API or Prometheus implementation."""

    ready: bool
    storage_ready: bool
    features_ready: bool
    prediction_errors: Mapping[tuple[str, Source], int]
    logging_errors: Mapping[tuple[str, Source], int]
    feature_failures: int
    storage_failures: int


def utc_now() -> datetime:
    """Read an aware UTC clock for telemetry timestamps, never inference duration."""
    return datetime.now(timezone.utc)


class MonitoringService:
    """Keep feature extraction and writes independent of FastAPI/model imports.

    Supply one immutable vocabulary per service, derived from verified training
    data. Multiple services can use the same SQLite file; per-version/schema
    bindings prevent silently changing a version's vocabulary across restarts.
    """

    def __init__(
        self,
        settings: MonitoringSettings,
        vocabulary: FixedVocabulary | None,
        *,
        clock: Callable[[], datetime] = utc_now,
    ) -> None:
        """Construct without I/O, dependency installation or inference side effects."""
        self.store = SQLiteStore(settings)
        self._vocabulary = vocabulary
        self._clock = clock
        self._lock = Lock()
        self._storage_ready = False
        self._features_ready = vocabulary is not None
        self._provenance_ready = True
        self._closed = False
        self._prediction_errors: Counter[tuple[str, Source]] = Counter()
        self._logging_errors: Counter[tuple[str, Source]] = Counter()
        self._feature_failures = 0
        self._storage_failures = 0

    def initialize(self) -> None:
        """Initialize storage and prune expired rows; failure never escapes to inference."""
        try:
            self.store.initialize()
            self.store.prune(now=self._clock())
            with self._lock:
                self._storage_ready = True
                self._closed = False
        except Exception:
            self._failure("storage", None, "user", "storage_initialization_failed")

    def shutdown(self) -> None:
        """Mark the service unavailable; connections are already closed per operation."""
        with self._lock:
            self._closed = True
            self._storage_ready = False

    def state(self) -> TelemetryState:
        """Return thread-safe snapshots; unavailable is a counter label, never a DB version."""
        with self._lock:
            return TelemetryState(
                ready=self._storage_ready
                and self._features_ready
                and self._provenance_ready
                and not self._closed,
                storage_ready=self._storage_ready and not self._closed,
                features_ready=self._features_ready and self._provenance_ready and not self._closed,
                prediction_errors=MappingProxyType(dict(self._prediction_errors)),
                logging_errors=MappingProxyType(dict(self._logging_errors)),
                feature_failures=self._feature_failures,
                storage_failures=self._storage_failures,
            )

    def extract_monitoring_features(
        self, candidate_answer: str, reference_answer: str
    ) -> MonitoringFeatures:
        """Expose the agreed two-text callable using the fixed in-memory vocabulary."""
        try:
            result = extract_monitoring_features(
                candidate_answer, reference_answer, vocabulary=self._vocabulary
            )
            with self._lock:
                self._features_ready = self._vocabulary is not None
            return result
        except Exception:
            self._failure("feature", None, "user", "feature_extraction_failed")
            return MonitoringFeatures.unavailable()

    def record_prediction_error(
        self, *, model_version: str | None, source: Source, code: str
    ) -> None:
        """Count rejected attempts only: no prediction or operational-error row is created.

        Person 1 calls this for invalid body, preprocessing rejection or missing
        runtime. For captured inference failures call record_prediction with
        status=error instead, so the attempt is counted once and gets one event.
        """
        try:
            if model_version is not None:
                identifier(model_version)
            source_context(source, None)
            error_code(code)
            if code is None:
                raise ValueError("Expected an error category")
            with self._lock:
                self._prediction_errors[(model_version or "unavailable", source)] += 1
        except Exception:
            self._failure("logging", None, "user", "invalid_error_metadata")

    def record_prediction(self, event: PredictionEvent) -> None:
        """Best-effort callback; no model version, category, label or latency is invented."""
        try:
            if type(event) is not PredictionEvent:
                raise ValueError("Expected a typed prediction event")
            event.__post_init__()
        except Exception:
            self._failure("logging", None, "user", "invalid_prediction_metadata")
            return
        if event.model_version is None:
            # The exact schema permits null versions, but the execution contract
            # forbids a prediction row before a serving snapshot was captured.
            self.record_prediction_error(
                model_version=None, source=event.source, code=event.error_code
            )
            return
        if event.status == "error":
            self.record_prediction_error(
                model_version=event.model_version, source=event.source, code=event.error_code
            )
        try:
            with self._lock:
                if self._closed:
                    raise RuntimeError("Telemetry service is shut down")
            self.store.append_prediction(event, self._vocabulary)
            with self._lock:
                self._storage_ready = True
        except StorageConflict as error:
            if error.code == "vocabulary_binding_conflict":
                with self._lock:
                    self._provenance_ready = False
                self._failure(
                    "logging", event.model_version, event.source, "vocabulary_binding_conflict"
                )
            else:
                self._failure(
                    "logging", event.model_version, event.source, "prediction_write_failed"
                )
        except Exception:
            self._failure("logging", event.model_version, event.source, "prediction_write_failed")

    def __call__(self, event: PredictionEvent) -> None:
        """Allow passing the service itself as Person 1's logging callback."""
        self.record_prediction(event)

    def apply_retention(self) -> dict[str, int] | None:
        """Owner-scheduled maintenance; preserve historical evidence under its own policy."""
        try:
            result = self.store.prune(now=self._clock())
            with self._lock:
                self._storage_ready = True
            return result
        except Exception:
            self._failure("storage", None, "user", "retention_failed")
            return None

    def _failure(self, kind: str, model_version: str | None, source: Source, code: str) -> None:
        """Increment diagnostics and attempt a sanitized error row without recursive failure."""
        with self._lock:
            if kind == "feature":
                self._features_ready = False
                self._feature_failures += 1
            else:
                self._storage_ready = False
                if kind == "logging":
                    self._logging_errors[(model_version or "unavailable", source)] += 1
                else:
                    self._storage_failures += 1
        # Do not log exceptions, IDs, event reprs, paths or submitted text.
        LOGGER.warning("Monitoring operation failed (%s)", code)
        try:
            self.store.append_error(
                timestamp=clock_timestamp(self._clock()),
                model_version=model_version,
                source=source,
                kind=kind,
                code=code,
            )
        except Exception:
            # Unwritable/corrupt storage cannot persist its own failure. The
            # counter, degraded state and constant log message remain available.
            pass
