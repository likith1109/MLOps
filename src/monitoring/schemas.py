"""Strict privacy-safe value objects for sections 10, 11 and 13 of the team contract.

No object accepts raw text, arbitrary extra metadata or exception messages.
Values supplied here are authoritative backend telemetry, never public input.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, fields
from datetime import datetime, timezone
from types import MappingProxyType
from typing import Literal, TypeAlias
from uuid import UUID

FEATURE_SCHEMA_VERSION = "1.0.0"
QUALITY_CLASSES = ("Poor", "Needs Improvement", "Good", "Excellent")
FEATURE_NAMES = (
    "candidate_word_count",
    "candidate_char_count",
    "reference_word_count",
    "reference_char_count",
    "lexical_similarity",
    "lexical_oov_ratio",
)
SOURCES = ("user", "simulation_normal", "simulation_drift")
SCENARIOS = (
    "short_answers",
    "long_answers",
    "unrelated_answers",
    "vocabulary_shift",
    "quality_distribution_shift",
)
Source: TypeAlias = Literal["user", "simulation_normal", "simulation_drift"]
DriftStatus: TypeAlias = Literal["no_drift", "drift_detected", "insufficient_data", "unavailable"]
JobStatus: TypeAlias = Literal["queued", "running", "completed", "failed"]
_IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]*\Z")
_ERROR_CODE = re.compile(r"[a-z][a-z0-9_]*\Z")
_UTC_TIME = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|\+00:00)\Z")


def identifier(value: str) -> None:
    """Require machine identifiers, rejecting paths, prose and common PII syntax."""
    if not isinstance(value, str) or not _IDENTIFIER.fullmatch(value):
        raise ValueError("Expected a machine identifier")


def uuid_string(value: str) -> None:
    """Validate an event ID without echoing it in validation errors."""
    if not isinstance(value, str):
        raise ValueError("Expected a UUID string")
    try:
        parsed = UUID(value)
    except ValueError:
        raise ValueError("Expected a UUID string") from None
    if str(parsed) != value:
        raise ValueError("Expected a canonical UUID string")


def utc_timestamp(value: str) -> str:
    """Canonicalize UTC RFC 3339 for correct chronological SQLite text ordering."""
    if not isinstance(value, str) or not _UTC_TIME.fullmatch(value):
        raise ValueError("Expected a UTC RFC 3339 timestamp")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        raise ValueError("Expected a valid UTC timestamp") from None
    return parsed.isoformat(timespec="microseconds").replace("+00:00", "Z")


def clock_timestamp(value: datetime) -> str:
    """Encode an aware clock reading in UTC; reject ambiguous naive datetimes."""
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("Clock must return an aware datetime")
    return utc_timestamp(value.astimezone(timezone.utc).isoformat())


def nonnegative_int(value: int) -> None:
    """Reject booleans, fractional values and negative counts."""
    if type(value) is not int or value < 0:
        raise ValueError("Expected a nonnegative integer")


def finite_number(value: float) -> None:
    """Reject booleans and nonfinite measurements."""
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("Expected a finite number")


def ratio(value: float | None) -> None:
    """Validate a nullable ratio without converting missing data to zero."""
    if value is not None:
        finite_number(value)
        if not 0 <= value <= 1:
            raise ValueError("Expected a ratio between zero and one")


def error_code(value: str | None) -> None:
    """Only machine error categories may enter storage, never exception text."""
    if value is not None and (not isinstance(value, str) or not _ERROR_CODE.fullmatch(value)):
        raise ValueError("Expected a sanitized error category")


def source_context(source: str, scenario: str | None) -> None:
    """Validate the closed source/scenario vocabulary without adding public fields."""
    if source not in SOURCES:
        raise ValueError("Unsupported prediction source")
    if scenario is not None and scenario not in SCENARIOS:
        raise ValueError("Unsupported simulation scenario")
    if source != "simulation_drift" and scenario is not None:
        raise ValueError("Scenario is reserved for induced simulation")


class JsonRecord:
    """Serialize only declared dataclass fields, recursively and without raw extras."""

    __slots__ = ()

    def to_dict(self) -> dict[str, object]:
        """Return the exact declared wire fields with nullable measurements intact."""

        def encode(value: object) -> object:
            if isinstance(value, JsonRecord):
                return value.to_dict()
            if isinstance(value, Mapping):
                return {key: encode(item) for key, item in value.items()}
            if isinstance(value, tuple):
                return [encode(item) for item in value]
            return value

        return {field.name: encode(getattr(self, field.name)) for field in fields(self)}


@dataclass(frozen=True, slots=True, kw_only=True)
class MonitoringFeatures(JsonRecord):
    """Exactly the six nullable schema-1.0.0 measurements and their definition version."""

    candidate_word_count: int | None
    candidate_char_count: int | None
    reference_word_count: int | None
    reference_char_count: int | None
    lexical_similarity: float | None
    lexical_oov_ratio: float | None
    feature_schema_version: str = FEATURE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        """Validate measurements; the implemented feature definition is immutable."""
        for name in FEATURE_NAMES[:4]:
            value = getattr(self, name)
            if value is not None:
                nonnegative_int(value)
        ratio(self.lexical_similarity)
        ratio(self.lexical_oov_ratio)
        if self.feature_schema_version != FEATURE_SCHEMA_VERSION:
            raise ValueError("Unsupported monitoring feature schema")

    @classmethod
    def unavailable(cls) -> MonitoringFeatures:
        """Represent an extraction failure without invented measurements."""
        return cls(**dict.fromkeys(FEATURE_NAMES))


@dataclass(frozen=True, slots=True, kw_only=True)
class PredictionEvent(JsonRecord):
    """Exact section-10 event schema; no raw input or user-identity fields exist."""

    prediction_id: str
    timestamp: str
    model_version: str | None
    predicted_quality: str | None
    latency_ms: float
    candidate_word_count: int | None
    candidate_char_count: int | None
    reference_word_count: int | None
    reference_char_count: int | None
    lexical_similarity: float | None
    lexical_oov_ratio: float | None
    feature_schema_version: str
    source: Source
    scenario: str | None
    batch_id: str | None
    ground_truth: str | None
    status: Literal["success", "error"]
    error_code: str | None

    def __post_init__(self) -> None:
        """Validate safe metadata and success/error consistency without guessing a version."""
        uuid_string(self.prediction_id)
        object.__setattr__(self, "timestamp", utc_timestamp(self.timestamp))
        if self.model_version is not None:
            identifier(self.model_version)
        if self.predicted_quality is not None and self.predicted_quality not in QUALITY_CLASSES:
            raise ValueError("Unsupported quality class")
        if self.ground_truth is not None and self.ground_truth not in QUALITY_CLASSES:
            raise ValueError("Unsupported human label")
        finite_number(self.latency_ms)
        if self.latency_ms < 0:
            raise ValueError("Latency cannot be negative")
        MonitoringFeatures(
            **{name: getattr(self, name) for name in (*FEATURE_NAMES, "feature_schema_version")}
        )
        source_context(self.source, self.scenario)
        if self.batch_id is not None:
            identifier(self.batch_id)
        if self.source == "user" and any(
            value is not None for value in (self.scenario, self.batch_id, self.ground_truth)
        ):
            raise ValueError(
                "Public inference context must not contain simulation or label metadata"
            )
        error_code(self.error_code)
        self._validate_outcome()

    def _validate_outcome(self) -> None:
        """Separate response semantics from metadata validation."""
        if self.status == "success":
            if (
                self.model_version is None
                or self.predicted_quality is None
                or self.error_code is not None
            ):
                raise ValueError("Success requires a serving version and category without an error")
        elif self.status == "error":
            if self.predicted_quality is not None or self.error_code is None:
                raise ValueError("Error requires a null prediction and sanitized category")
        else:
            raise ValueError("Unsupported prediction status")


@dataclass(frozen=True, slots=True, kw_only=True)
class SimulationJob(JsonRecord):
    """Section-13 persisted job response, without an inference or simulation runner."""

    run_id: str
    status: JobStatus
    processed: int
    total: int
    model_version: str
    result_id: str | None
    error_code: str | None

    def __post_init__(self) -> None:
        """Validate actual progress and failure metadata."""
        identifier(self.run_id)
        identifier(self.model_version)
        nonnegative_int(self.processed)
        nonnegative_int(self.total)
        if self.total == 0 or self.processed > self.total:
            raise ValueError("Invalid job progress")
        if self.status not in ("queued", "running", "completed", "failed"):
            raise ValueError("Unsupported job state")
        if self.status == "queued" and self.processed != 0:
            raise ValueError("Queued jobs cannot have processed observations")
        if self.status == "completed" and self.processed != self.total:
            raise ValueError("Completed jobs require full progress")
        if self.result_id is not None:
            identifier(self.result_id)
        error_code(self.error_code)
        if (self.status == "failed") != (self.error_code is not None):
            raise ValueError("Only failed jobs require an error category")


@dataclass(frozen=True, slots=True, kw_only=True)
class FeatureAssessment(JsonRecord):
    """Method-specific assessment supplied by a future detector, not computed here."""

    name: str
    statistical_method: str | None
    score: float | None
    threshold: float | None
    drift_detected: bool | None

    def __post_init__(self) -> None:
        """Reject undeclared feature fields and nonfinite statistics."""
        if self.name not in FEATURE_NAMES:
            raise ValueError("Unsupported monitoring feature")
        if self.statistical_method is not None:
            identifier(self.statistical_method)
        for value in (self.score, self.threshold):
            if value is not None:
                finite_number(value)
        if self.drift_detected is not None and type(self.drift_detected) is not bool:
            raise ValueError("Expected a nullable boolean drift flag")
        if self.drift_detected is not None and any(
            value is None for value in (self.statistical_method, self.score, self.threshold)
        ):
            raise ValueError("A drift flag requires an actual method, score and threshold")


@dataclass(frozen=True, slots=True, kw_only=True)
class Performance(JsonRecord):
    """Nullable human-labeled performance fields; no metrics are calculated here."""

    labeled_sample_count: int
    accuracy: float | None
    macro_f1: float | None
    per_class_recall: Mapping[str, float | None] | None

    def __post_init__(self) -> None:
        """Preserve unknown metrics and freeze the canonical class mapping."""
        nonnegative_int(self.labeled_sample_count)
        ratio(self.accuracy)
        ratio(self.macro_f1)
        if self.per_class_recall is not None:
            if not isinstance(self.per_class_recall, Mapping) or set(self.per_class_recall) != set(
                QUALITY_CLASSES
            ):
                raise ValueError("Recall requires all canonical classes")
            for value in self.per_class_recall.values():
                ratio(value)
            object.__setattr__(
                self, "per_class_recall", MappingProxyType(dict(self.per_class_recall))
            )
        if self.labeled_sample_count == 0 and any(
            value is not None for value in (self.accuracy, self.macro_f1, self.per_class_recall)
        ):
            raise ValueError("Unlabeled data cannot have performance measurements")


@dataclass(frozen=True, slots=True, kw_only=True)
class MonitoringWindow(JsonRecord):
    """Historical window boundaries specified by section 13."""

    start_time: str | None
    end_time: str | None
    max_predictions: int

    def __post_init__(self) -> None:
        """Validate optional empty-window timestamps and the configured window limit."""
        nonnegative_int(self.max_predictions)
        if self.max_predictions == 0:
            raise ValueError("Window limit must be positive")
        for name in ("start_time", "end_time"):
            if getattr(self, name) is not None:
                object.__setattr__(self, name, utc_timestamp(getattr(self, name)))
        if (
            self.start_time is not None
            and self.end_time is not None
            and self.start_time > self.end_time
        ):
            raise ValueError("Window start must not follow its end")


@dataclass(frozen=True, slots=True, kw_only=True)
class MonitoringAssessment(JsonRecord):
    """Exact section-13 history fields, persisted only when supplied by a caller."""

    model_version: str | None
    data_drift_status: DriftStatus
    prediction_drift_status: DriftStatus
    drifted_feature_count: int | None
    total_monitored_features: int
    drifted_feature_share: float | None
    sample_size: int
    reference_dataset_id: str | None
    feature_schema_version: str
    last_checked_at: str | None
    features: tuple[FeatureAssessment, ...]
    performance: Performance
    result_id: str
    source: Source
    scenario: str | None
    window: MonitoringWindow

    def __post_init__(self) -> None:
        """Validate declared metadata, preserving absent statistics and nested schemas."""
        identifier(self.result_id)
        if self.model_version is not None:
            identifier(self.model_version)
        if self.reference_dataset_id is not None:
            identifier(self.reference_dataset_id)
        source_context(self.source, self.scenario)
        if self.feature_schema_version != FEATURE_SCHEMA_VERSION:
            raise ValueError("Unsupported monitoring feature schema")
        statuses = ("no_drift", "drift_detected", "insufficient_data", "unavailable")
        if self.data_drift_status not in statuses or self.prediction_drift_status not in statuses:
            raise ValueError("Unsupported drift status")
        self._validate_statistics()
        self._validate_nested()
        if self.last_checked_at is not None:
            object.__setattr__(self, "last_checked_at", utc_timestamp(self.last_checked_at))

    def _validate_statistics(self) -> None:
        """Keep unknown overall drift and performance distinct from measured zeros."""
        nonnegative_int(self.sample_size)
        nonnegative_int(self.total_monitored_features)
        if self.total_monitored_features != len(FEATURE_NAMES):
            raise ValueError("Schema 1.0.0 monitors exactly the six declared features")
        if self.drifted_feature_count is not None:
            nonnegative_int(self.drifted_feature_count)
            if self.drifted_feature_count > self.total_monitored_features:
                raise ValueError("Drift count exceeds the monitored features")
        ratio(self.drifted_feature_share)
        if (self.drifted_feature_count is None) != (self.drifted_feature_share is None):
            raise ValueError("Overall drift count and share must be available together")
        if self.drifted_feature_count is not None and not math.isclose(
            self.drifted_feature_share, self.drifted_feature_count / self.total_monitored_features
        ):
            raise ValueError("Drift share disagrees with its count")
        if (
            self.data_drift_status in ("insufficient_data", "unavailable")
            and self.drifted_feature_count is not None
        ):
            raise ValueError("Unknown drift cannot be represented as a measured zero")
        if self.data_drift_status == "no_drift" and self.drifted_feature_count is None:
            # Overall status uses the configured fraction of drifting features;
            # a measured subthreshold nonzero count is still valid no_drift.
            raise ValueError("No drift requires an actual assessed drift count")
        if self.data_drift_status == "drift_detected" and not self.drifted_feature_count:
            raise ValueError("Detected drift requires drifted features")

    def _validate_nested(self) -> None:
        """Accept only declared nested schemas, never arbitrary JSON metadata."""
        if type(self.features) is not tuple or any(
            type(item) is not FeatureAssessment for item in self.features
        ):
            raise ValueError("Expected typed feature assessments")
        if len({item.name for item in self.features}) != len(self.features):
            raise ValueError("Duplicate feature assessment")
        if (
            type(self.performance) is not Performance
            or self.performance.labeled_sample_count > self.sample_size
        ):
            raise ValueError("Invalid labeled sample support")
        if type(self.window) is not MonitoringWindow:
            raise ValueError("Expected a typed monitoring window")
