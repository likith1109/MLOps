"""Contract-only Prometheus instrumentation; no model, HTTP middleware or global registry.

One PredictionAttempt is completed once by the authoritative inference owner.
The SQLite logger and simulation worker do not increment inference metrics.
Gauges are collected from persisted assessments, with unknown values omitted.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from threading import RLock

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Histogram,
    generate_latest,
)
from prometheus_client.core import CounterMetricFamily, GaugeMetricFamily, Metric

from src.monitoring.schemas import (
    FEATURE_SCHEMA_VERSION,
    SOURCES,
    MonitoringAssessment,
    PredictionEvent,
    identifier,
)
from src.monitoring.service import TelemetryState
from src.monitoring.storage import SQLiteStore

LOGGER = logging.getLogger(__name__)
PARTITION = ("model_version", "source")
METRIC_LABELS = {
    "interview_predictions_total": ("model_version", "predicted_quality", "source"),
    "interview_prediction_errors_total": PARTITION,
    "interview_inference_duration_seconds": PARTITION,
    "interview_data_drift_detected": PARTITION,
    "interview_prediction_drift_detected": PARTITION,
    "interview_drifted_feature_share": PARTITION,
    "interview_drifted_features": PARTITION,
    "interview_monitoring_sample_size": PARTITION,
    "interview_feature_drift_detected": (*PARTITION, "feature"),
    "interview_feature_drift_score": (*PARTITION, "feature"),
    "interview_model_accuracy": PARTITION,
    "interview_model_macro_f1": PARTITION,
    "interview_model_class_recall": (*PARTITION, "quality_class"),
    "interview_monitoring_last_run_timestamp_seconds": PARTITION,
    "interview_active_model": ("model_version",),
    "interview_prediction_logging_errors_total": PARTITION,
    "interview_monitoring_ready": (),
}
_HELP = {
    "interview_data_drift_detected": "Measured input drift: one detected, zero confirmed no overall drift; unknown omitted.",
    "interview_prediction_drift_detected": "Measured prediction drift; unknown omitted.",
    "interview_drifted_feature_share": "Measured fraction of the six required features with drift.",
    "interview_drifted_features": "Measured number of required features with drift.",
    "interview_monitoring_sample_size": "Actual successful observations in the last assessed window.",
    "interview_feature_drift_detected": "Actual feature drift decision; unknown omitted.",
    "interview_feature_drift_score": "Actual KS p-value for active schema 1.0.0; not a generic severity score.",
    "interview_model_accuracy": "Accuracy on available human-labeled observations only.",
    "interview_model_macro_f1": "Macro F1 on available human-labeled observations only.",
    "interview_model_class_recall": "Class recall where the human-labeled class has support.",
    "interview_monitoring_last_run_timestamp_seconds": "UTC Unix time of the last persisted assessment.",
    "interview_active_model": "One for the actual serving version; no series when unavailable.",
    "interview_monitoring_ready": "One when telemetry is operational, zero when degraded; not sample sufficiency.",
}


@dataclass(frozen=True, slots=True, kw_only=True)
class MetricsSettings:
    """Explicit bounded label catalog and histogram policy from params.yaml."""

    model_versions: tuple[str, ...]
    inference_buckets_seconds: tuple[float, ...]
    feature_schema_version: str
    max_observed_events: int

    def __post_init__(self) -> None:
        """Allowlist trusted versions and finite increasing positive histogram bounds."""
        if not self.model_versions or len(set(self.model_versions)) != len(self.model_versions):
            raise ValueError("Invalid metric version catalog")
        for version in self.model_versions:
            identifier(version)
            if version == "unavailable":
                raise ValueError("Reserved error-only version")
        buckets = self.inference_buckets_seconds
        if (
            not buckets
            or any(
                type(value) not in (float, int) or not math.isfinite(value) or value <= 0
                for value in buckets
            )
            or tuple(sorted(set(buckets))) != buckets
        ):
            raise ValueError("Invalid latency buckets")
        if self.feature_schema_version != FEATURE_SCHEMA_VERSION:
            raise ValueError("Unsupported feature schema")
        if type(self.max_observed_events) is not int or self.max_observed_events < 1:
            raise ValueError("Invalid deduplication capacity")


def load_metrics_settings(params_path: Path) -> MetricsSettings:
    """Require component-owned settings; do not modify the shared configuration."""
    import yaml

    try:
        cfg = yaml.safe_load(params_path.read_text())["phase3_monitoring"]["metrics"]
        return MetricsSettings(
            model_versions=tuple(cfg["model_versions"]),
            inference_buckets_seconds=tuple(cfg["inference_buckets_seconds"]),
            feature_schema_version=cfg["feature_schema_version"],
            max_observed_events=cfg["max_observed_events"],
        )
    except (OSError, KeyError, TypeError, ValueError, yaml.YAMLError):
        raise ValueError("Invalid or missing metrics configuration") from None


class MetricsUnavailable(RuntimeError):
    """Sanitized exposition failure; no exception text or sensitive labels escape."""


class PredictionAttempt:
    """An in-memory once-only completion token, not a request/event ID cache.

    Allocate exactly once per authoritative attempt. Reuse this same token in
    overlapping completion/error/finally paths; a second completion is ignored.
    Tokens contain no raw text, user identifier, request UUID or timestamp.
    """

    __slots__ = ("_owner", "_version", "_source", "_finished")

    def __init__(self, owner: MonitoringMetrics, model_version: str | None, source: str) -> None:
        """Capture trusted attribution before inference without recording a duration."""
        self._owner, self._version, self._source = owner, model_version, source
        self._finished = False

    def complete(self, event: PredictionEvent) -> bool:
        """Observe the actual success/error and inference-only latency exactly once."""
        return self._owner._finish(self, event)

    def reject(self) -> bool:
        """Count validation/preprocessing/no-runtime rejection, without a histogram sample."""
        return self._owner._finish(self, None)


class MonitoringMetrics:
    """Private registry with concurrency-safe counters and durable gauge collection.

    diagnostics supplies actual MonitoringService.state() snapshots; dependency
    readiness covers the owner's reference/Evidently/scheduler initialization.
    No runtime is assumed active until the owner supplies a notification.
    """

    content_type = CONTENT_TYPE_LATEST

    def __init__(
        self,
        settings: MetricsSettings,
        store: SQLiteStore,
        *,
        diagnostics: Callable[[], Sequence[TelemetryState]],
        dependencies_ready: Callable[[], bool],
    ) -> None:
        """Construct without DB access, threads, global registration or prediction calls."""
        self.settings, self.store = settings, store
        self._diagnostics, self._dependencies_ready = diagnostics, dependencies_ready
        self._lock = RLock()
        self._failed = False
        self._observed_ids: set[str] = set()
        self._active: str | None = None
        self._schemas = dict.fromkeys(settings.model_versions, settings.feature_schema_version)
        self._registry = CollectorRegistry(auto_describe=False)
        self._predictions = Counter(
            "interview_predictions_total",
            "Observed successful authoritative predictions.",
            METRIC_LABELS["interview_predictions_total"],
            registry=None,
        )
        self._errors = Counter(
            "interview_prediction_errors_total",
            "Observed rejected or failed authoritative attempts.",
            PARTITION,
            registry=None,
        )
        self._duration = Histogram(
            "interview_inference_duration_seconds",
            "Observed monotonic inference-only duration in seconds, excluding telemetry.",
            PARTITION,
            registry=None,
            buckets=settings.inference_buckets_seconds,
        )
        self._registry.register(self)

    def _version(self, version: str | None) -> str:
        """Never admit arbitrary strings into the finite trusted model label catalog."""
        if version is not None and version not in self.settings.model_versions:
            raise ValueError("Unknown metric model version")
        return "unavailable" if version is None else version

    def _degrade(self) -> None:
        """Latch lost instrumentation until restart; never recurse or log exception details."""
        self._failed = True
        LOGGER.error("monitoring_metrics_instrumentation_failed")

    def begin_attempt(self, *, model_version: str | None, source: str) -> PredictionAttempt:
        """Allocate a token; bad metadata cannot throw into an otherwise valid inference."""
        with self._lock:
            try:
                self._version(model_version)
                if source not in SOURCES:
                    raise ValueError("Unknown metric source")
                return PredictionAttempt(self, model_version, source)
            except Exception:
                self._degrade()
                token = PredictionAttempt(self, None, "user")
                token._finished = True  # Disabled: do not invent unavailable/user attribution.
                return token

    def _finish(self, attempt: PredictionAttempt, event: PredictionEvent | None) -> bool:
        """Consume once before client updates, so a failed observer cannot be retried twice."""
        with self._lock:
            if attempt._finished:
                return False
            attempt._finished = True
            try:
                version = self._version(attempt._version)
                if event is None:
                    self._errors.labels(version, attempt._source).inc()
                else:
                    return self._observe_event(attempt, event, version)
                return True
            except Exception:
                self._degrade()
                return False

    def _observe_event(
        self, attempt: PredictionAttempt, event: PredictionEvent, version: str
    ) -> bool:
        """Validate actual captured metadata before touching a series or observing latency."""
        if type(event) is not PredictionEvent:
            raise ValueError("Typed event required")
        event.__post_init__()
        if event.model_version != attempt._version or event.source != attempt._source:
            raise ValueError("Attempt attribution mismatch")
        if event.model_version is None:
            raise ValueError("No executed inference without captured runtime")
        if event.prediction_id in self._observed_ids:
            return False
        if len(self._observed_ids) >= self.settings.max_observed_events:
            # No eviction: an old event must never silently be counted twice.
            # Inference continues, but metrics remain degraded until restart.
            raise ValueError("Observation deduplication capacity reached")
        self._observed_ids.add(event.prediction_id)
        if event.status == "success":
            self._predictions.labels(version, event.predicted_quality, event.source).inc()
        else:
            self._errors.labels(version, event.source).inc()
        self._duration.labels(version, event.source).observe(event.latency_ms / 1000)
        return True

    def set_runtime(self, model_version: str | None) -> bool:
        """Owner notification from actual serving publication/startup/degraded state."""
        with self._lock:
            self._active = None  # Remove stale active series even if the new catalog is invalid.
            try:
                self._version(model_version)
                self._active = model_version
                return True
            except Exception:
                self._degrade()
                return False

    def set_feature_schema(self, model_version: str, schema: str) -> bool:
        """Remove old partition gauges immediately when an owner changes feature definitions."""
        with self._lock:
            try:
                if model_version is None:
                    raise ValueError("Schema requires a serving version")
                self._version(model_version)
                identifier(schema)
                self._schemas[model_version] = schema
                return True
            except Exception:
                self._degrade()
                return False

    def describe(self) -> Iterator[Metric]:
        """Describe fixed metric families without touching SQLite or runtime state."""
        for metric in (self._predictions, self._errors, self._duration):
            yield from metric.describe()
        for name, help_text in _HELP.items():
            yield GaugeMetricFamily(name, help_text, labels=METRIC_LABELS[name])
        yield CounterMetricFamily(
            "interview_prediction_logging_errors_total",
            "Actual failed event writes in this process.",
            labels=PARTITION,
        )

    def collect(self) -> Iterator[Metric]:
        """Collect counters plus current durable gauges; never replay prediction events."""
        counters = []
        with self._lock:
            for metric in (self._predictions, self._errors, self._duration):
                for family in metric.collect():
                    family.samples = [
                        sample for sample in family.samples if not sample.name.endswith("_created")
                    ]
                    counters.append(family)
        yield from counters
        yield from self._collect_gauges()

    def _collect_gauges(self) -> Iterator[Metric]:
        """A failed read omits all uncertain statistics and reports degraded telemetry."""
        gauges = {
            name: GaugeMetricFamily(name, text, labels=METRIC_LABELS[name])
            for name, text in _HELP.items()
        }
        logging_errors = CounterMetricFamily(
            "interview_prediction_logging_errors_total",
            "Actual failed event writes in this process.",
            labels=PARTITION,
        )
        with self._lock:
            schemas = dict(self._schemas)
        operational = False
        try:
            states = tuple(self._diagnostics())
            operational = (
                bool(states) and all(state.ready for state in states) and self._dependencies_ready()
            )
            self._logging_counts(logging_errors, states)
            assessments = self.store.read_metrics_assessments(schemas)
            for assessment in assessments:
                self._assessment_gauges(gauges, assessment)
        except Exception:
            # Partial collections must not expose an old/half-refreshed gauge set.
            gauges = {
                name: GaugeMetricFamily(name, text, labels=METRIC_LABELS[name])
                for name, text in _HELP.items()
            }
            logging_errors = CounterMetricFamily(
                "interview_prediction_logging_errors_total",
                "Actual failed event writes in this process.",
                labels=PARTITION,
            )
            LOGGER.error("monitoring_metrics_collection_failed")
            operational = False
        with self._lock:
            if schemas != self._schemas:
                # An owner changed schemas during the DB read: omit this old
                # snapshot rather than republishing stale definition statistics.
                gauges = {
                    name: GaugeMetricFamily(name, text, labels=METRIC_LABELS[name])
                    for name, text in _HELP.items()
                }
                operational = False
            if self._active is not None:
                gauges["interview_active_model"].add_metric([self._active], 1)
            gauges["interview_monitoring_ready"].add_metric(
                [], int(operational and not self._failed)
            )
        yield logging_errors
        yield from gauges.values()

    def _logging_counts(
        self, family: CounterMetricFamily, states: Sequence[TelemetryState]
    ) -> None:
        """Aggregate actual per-process logger counts without scrape-time increments."""
        counts: dict[tuple[str, str], int] = {}
        for state in states:
            for (version, source), value in state.logging_errors.items():
                version = self._version(None if version == "unavailable" else version)
                if source not in SOURCES or type(value) is not int or value < 0:
                    raise ValueError("Invalid telemetry diagnostic")
                counts[(version, source)] = counts.get((version, source), 0) + value
        for labels, value in counts.items():
            family.add_metric(list(labels), value)

    @staticmethod
    def _assessment_gauges(gauges: dict, assessment: MonitoringAssessment) -> None:
        """Export measured fields only, preserving independent support and nullable recall."""
        labels = [assessment.model_version, assessment.source]
        values = {
            "interview_data_drift_detected": {"drift_detected": 1, "no_drift": 0}.get(
                assessment.data_drift_status
            ),
            "interview_prediction_drift_detected": {"drift_detected": 1, "no_drift": 0}.get(
                assessment.prediction_drift_status
            ),
            "interview_drifted_feature_share": assessment.drifted_feature_share,
            "interview_drifted_features": assessment.drifted_feature_count,
            "interview_monitoring_sample_size": assessment.sample_size,
            "interview_model_accuracy": assessment.performance.accuracy,
            "interview_model_macro_f1": assessment.performance.macro_f1,
            "interview_monitoring_last_run_timestamp_seconds": None
            if assessment.last_checked_at is None
            else datetime.fromisoformat(
                assessment.last_checked_at.replace("Z", "+00:00")
            ).timestamp(),
        }
        for name, value in values.items():
            if value is not None:
                gauges[name].add_metric(labels, value)
        for feature in assessment.features:
            if feature.drift_detected is not None:
                gauges["interview_feature_drift_detected"].add_metric(
                    [*labels, feature.name], int(feature.drift_detected)
                )
            if feature.score is not None and feature.statistical_method == "ks":
                gauges["interview_feature_drift_score"].add_metric(
                    [*labels, feature.name], feature.score
                )
        for quality, recall in (assessment.performance.per_class_recall or {}).items():
            if recall is not None:
                gauges["interview_model_class_recall"].add_metric([*labels, quality], recall)

    def render(self) -> bytes:
        """Serialize outside observation locks; callbacks/SQLite must not block inference."""
        try:
            return generate_latest(self._registry)
        except Exception:
            with self._lock:
                self._degrade()
            raise MetricsUnavailable("metrics_unavailable") from None
