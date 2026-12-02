"""Pinned Evidently distribution assessments; no inference, runtime hook or HTTP route."""

from __future__ import annotations

import importlib.metadata
import logging
import os
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from numbers import Real
from pathlib import Path
from types import MappingProxyType
from uuid import uuid4

from src.monitoring.references import (
    ReferenceDistribution,
    ReferenceError,
    save_reference,
    sha256_identifier,
    write_private_json,
)
from src.monitoring.schemas import (
    FEATURE_NAMES,
    FEATURE_SCHEMA_VERSION,
    QUALITY_CLASSES,
    FeatureAssessment,
    MonitoringAssessment,
    MonitoringWindow,
    Performance,
    PredictionEvent,
    Source,
    clock_timestamp,
    finite_number,
    identifier,
    nonnegative_int,
    ratio,
    source_context,
    utc_timestamp,
)
from src.monitoring.service import utc_now
from src.monitoring.storage import SQLiteStore

LOGGER = logging.getLogger(__name__)
EVIDENTLY_VERSION = "0.7.23"


@dataclass(frozen=True, slots=True, kw_only=True)
class DriftSettings:
    """Explicit methods/thresholds/windows; no uncalibrated production defaults."""

    minimum_sample_size: int
    window_size: int
    numerical_method: str
    feature_thresholds: Mapping[str, float]
    drift_share: float
    prediction_method: str
    prediction_threshold: float

    def __post_init__(self) -> None:
        """Validate the narrowly supported, pinned statistical adapter."""
        nonnegative_int(self.minimum_sample_size)
        nonnegative_int(self.window_size)
        if not 0 < self.minimum_sample_size <= self.window_size:
            raise ValueError("Invalid monitoring support/window configuration")
        if self.numerical_method != "ks" or self.prediction_method != "jensenshannon":
            raise ValueError("Unreviewed statistical method")
        if set(self.feature_thresholds) != set(FEATURE_NAMES):
            raise ValueError("A threshold is required for each monitoring feature")
        for value in self.feature_thresholds.values():
            ratio(value)
            if value is None or not 0 < value < 1:
                raise ValueError("KS significance thresholds must be between zero and one")
        for value in (self.drift_share, self.prediction_threshold):
            ratio(value)
            if value is None or value == 0:
                raise ValueError("Drift shares and distance thresholds must be positive")
        object.__setattr__(
            self, "feature_thresholds", MappingProxyType(dict(self.feature_thresholds))
        )

    def to_dict(self) -> dict[str, object]:
        """Record the exact assessment policy without paths, secrets or user fields."""
        return {
            "minimum_sample_size": self.minimum_sample_size,
            "window_size": self.window_size,
            "numerical_method": self.numerical_method,
            "feature_thresholds": dict(self.feature_thresholds),
            "drift_share": self.drift_share,
            "prediction_method": self.prediction_method,
            "prediction_threshold": self.prediction_threshold,
        }


def load_drift_settings(params_path: Path) -> DriftSettings:
    """Require coordinated params.yaml policy; never fall back to implicit thresholds."""
    import yaml

    try:
        values = yaml.safe_load(params_path.read_text(encoding="utf-8-sig"))["phase3_monitoring"][
            "drift"
        ]
        return DriftSettings(**values)
    except (OSError, KeyError, TypeError, ValueError, yaml.YAMLError):
        raise ValueError("Invalid or missing drift configuration") from None


class DriftUnavailable(RuntimeError):
    """A sanitized dependency or upstream output-contract failure."""


@dataclass(frozen=True, slots=True)
class StatisticalResult:
    """Small internal Evidently result; it is not an extension of the shared API."""

    method: str
    score: float
    threshold: float
    drift_detected: bool

    def to_dict(self) -> dict[str, object]:
        """Persist only the actual method-specific result, not an entire vendor report."""
        return {
            "method": self.method,
            "score": self.score,
            "threshold": self.threshold,
            "drift_detected": self.drift_detected,
        }


def decode_evidently_result(
    payload: Mapping[str, object], *, method: str, threshold: float
) -> StatisticalResult:
    """Fail closed if pinned ValueDrift output changes instead of guessing a flag.

    ValueDrift's generated test status comes directly from Evidently's own
    drift decision. No generic score interpretation or silent SciPy fallback.
    """
    try:
        metrics, tests = payload["metrics"], payload["tests"]
        if len(metrics) != 1 or len(tests) != 1:
            raise ValueError
        metric, test = metrics[0], tests[0]
        config = metric["config"]
        if (
            config["type"] != "evidently:metric_v2:ValueDrift"
            or config["column"] != "value"
            or config["method"] != method
            or config["threshold"] != threshold
        ):
            raise ValueError
        if (
            test["id"] != "drift"
            or test["status"] not in ("SUCCESS", "FAIL")
            or test["metric_config"]["metric_id"] != metric["id"]
            or test["metric_config"]["params"] != config
        ):
            raise ValueError
        if isinstance(metric["value"], bool) or not isinstance(metric["value"], Real):
            raise ValueError
        score = float(metric["value"])
        finite_number(score)
        return StatisticalResult(method, score, threshold, test["status"] == "FAIL")
    except (KeyError, TypeError, ValueError, OverflowError):
        raise DriftUnavailable("evidently_output_incompatible") from None


def evidently_column_test(
    reference: Sequence[float | str],
    current: Sequence[float | str],
    *,
    method: str,
    threshold: float,
    categorical: bool,
) -> StatisticalResult:
    """Run the actual public Evidently API on numeric/class-only data, offline.

    Telemetry opt-out is forced before importing Evidently. No Cloud workspace,
    text descriptor, report export, remote model or network operation is used.
    """
    try:
        if importlib.metadata.version("evidently") != EVIDENTLY_VERSION:
            raise DriftUnavailable("evidently_version_mismatch")
        os.environ["DO_NOT_TRACK"] = "1"
        import pandas as pd
        from evidently import DataDefinition, Dataset, Report
        from evidently.metrics import ValueDrift

        definition = (
            DataDefinition(categorical_columns=["value"])
            if categorical
            else DataDefinition(numerical_columns=["value"])
        )
        ref = Dataset.from_pandas(
            pd.DataFrame({"value": list(reference)}), data_definition=definition
        )
        cur = Dataset.from_pandas(
            pd.DataFrame({"value": list(current)}), data_definition=definition
        )
        report = Report(
            [ValueDrift(column="value", method=method, threshold=threshold)], include_tests=True
        )
        return decode_evidently_result(
            report.run(cur, ref).dict(), method=method, threshold=threshold
        )
    except DriftUnavailable:
        raise
    except Exception:
        # Vendor exceptions may contain inputs/paths. Only a fixed category escapes.
        raise DriftUnavailable("evidently_assessment_unavailable") from None


def select_window(
    events: Iterable[PredictionEvent],
    *,
    model_version: str,
    source: Source,
    feature_schema_version: str,
    window_size: int,
    checked_at: str,
    start_time: str | None,
) -> tuple[PredictionEvent, ...]:
    """Partition before rolling selection; failed, future and unrelated traffic is excluded."""
    lower = None if start_time is None else utc_timestamp(start_time)
    if lower is not None and lower > checked_at:
        raise ValueError("Monitoring window start follows assessment time")
    selected = []
    for event in events:
        if type(event) is not PredictionEvent:
            raise ValueError("Expected authoritative prediction events")
        if (event.model_version, event.source, event.feature_schema_version) != (
            model_version,
            source,
            feature_schema_version,
        ):
            continue
        event.__post_init__()
        if (
            event.status == "success"
            and event.timestamp <= checked_at
            and (lower is None or event.timestamp >= lower)
        ):
            selected.append(event)
    return tuple(
        sorted(selected, key=lambda row: (row.timestamp, row.prediction_id))[-window_size:]
    )


def labeled_performance(events: Sequence[PredictionEvent]) -> Performance:
    """Compute only real human-labeled observations; absent-class recall stays null.

    Macro-F1 uses all four canonical classes with zero contribution for undefined
    class F1 (the standard zero_division=0 convention), not inferred ground truth.
    """
    labeled = [event for event in events if event.ground_truth is not None]
    if not labeled:
        return Performance(
            labeled_sample_count=0, accuracy=None, macro_f1=None, per_class_recall=None
        )
    actual = Counter(event.ground_truth for event in labeled)
    predicted = Counter(event.predicted_quality for event in labeled)
    correct = Counter(
        event.ground_truth for event in labeled if event.ground_truth == event.predicted_quality
    )
    f1 = [
        0.0
        if actual[label] + predicted[label] == 0
        else 2 * correct[label] / (actual[label] + predicted[label])
        for label in QUALITY_CLASSES
    ]
    return Performance(
        labeled_sample_count=len(labeled),
        accuracy=sum(correct.values()) / len(labeled),
        macro_f1=sum(f1) / len(QUALITY_CLASSES),
        per_class_recall={
            label: None if actual[label] == 0 else correct[label] / actual[label]
            for label in QUALITY_CLASSES
        },
    )


class DriftAssessor:
    """Component callable over supplied immutable metadata; no runtime contract is assumed."""

    def __init__(
        self,
        settings: DriftSettings,
        reference_dir: Path,
        *,
        clock: Callable[[], datetime] = utc_now,
    ) -> None:
        """Accept explicit policy/storage paths without importing Evidently or opening files."""
        self.settings = settings
        self.reference_dir = reference_dir
        self.clock = clock

    def assess(
        self,
        reference: ReferenceDistribution | None,
        events: Iterable[PredictionEvent],
        *,
        model_version: str,
        runtime_manifest_sha256: str,
        vocabulary_digest: str,
        source: Source = "user",
        feature_schema_version: str = FEATURE_SCHEMA_VERSION,
        start_time: str | None = None,
    ) -> MonitoringAssessment:
        """Return exactly the shared section-13 history schema, with actual or null results."""
        assessment, _ = self._evaluate(
            reference,
            events,
            model_version=model_version,
            runtime_manifest_sha256=runtime_manifest_sha256,
            vocabulary_digest=vocabulary_digest,
            source=source,
            feature_schema_version=feature_schema_version,
            start_time=start_time,
        )
        return assessment

    def assess_and_persist(
        self,
        store: SQLiteStore,
        reference: ReferenceDistribution | None,
        events: Iterable[PredictionEvent],
        *,
        model_version: str,
        runtime_manifest_sha256: str,
        vocabulary_digest: str,
        source: Source = "user",
        feature_schema_version: str = FEATURE_SCHEMA_VERSION,
        start_time: str | None = None,
    ) -> MonitoringAssessment:
        """Persist a private evidence sidecar then append the exact existing SQLite assessment.

        Failed storage is explicit and never reported as successful history.
        Orphaned private artifacts after a DB failure are possible; no rows are
        fabricated and no external backups/exports are created.
        """
        assessment, evidence = self._evaluate(
            reference,
            events,
            model_version=model_version,
            runtime_manifest_sha256=runtime_manifest_sha256,
            vocabulary_digest=vocabulary_digest,
            source=source,
            feature_schema_version=feature_schema_version,
            start_time=start_time,
        )
        if reference is not None:
            save_reference(reference, self.reference_dir)
        write_private_json(
            self.reference_dir / "assessments" / f"{assessment.result_id}.json", evidence
        )
        store.append_assessment(assessment, recorded_at=assessment.last_checked_at)
        return assessment

    def _evaluate(
        self,
        reference: ReferenceDistribution | None,
        events: Iterable[PredictionEvent],
        *,
        model_version: str,
        runtime_manifest_sha256: str,
        vocabulary_digest: str,
        source: Source,
        feature_schema_version: str,
        start_time: str | None,
    ) -> tuple[MonitoringAssessment, dict[str, object]]:
        """Evaluate a single explicitly selected partition, keeping support in private evidence."""
        identifier(model_version)
        sha256_identifier(runtime_manifest_sha256)
        sha256_identifier(vocabulary_digest)
        source_context(source, None)
        if feature_schema_version != FEATURE_SCHEMA_VERSION:
            raise ReferenceError("unsupported_current_feature_schema")
        checked_at = clock_timestamp(self.clock())
        window = select_window(
            events,
            model_version=model_version,
            source=source,
            feature_schema_version=feature_schema_version,
            window_size=self.settings.window_size,
            checked_at=checked_at,
            start_time=start_time,
        )
        reason = self._compatibility(
            reference, model_version, runtime_manifest_sha256, vocabulary_digest
        )
        features, support, statistics_unavailable = self._features(
            reference, window, unavailable=reason is not None
        )
        data_status, count, share = self._overall(
            features, unavailable=reason is not None or statistics_unavailable
        )
        prediction_status, prediction_test = self._predictions(
            reference, window, unavailable=reason is not None
        )
        scenarios = {row.scenario for row in window}
        scenario = next(iter(scenarios)) if len(scenarios) == 1 else None
        assessment = MonitoringAssessment(
            model_version=model_version,
            data_drift_status=data_status,
            prediction_drift_status=prediction_status,
            drifted_feature_count=count,
            total_monitored_features=len(FEATURE_NAMES),
            drifted_feature_share=share,
            sample_size=len(window),
            reference_dataset_id=None if reference is None else reference.reference_id,
            feature_schema_version=feature_schema_version,
            last_checked_at=checked_at,
            features=features,
            performance=labeled_performance(window),
            result_id=str(uuid4()),
            source=source,
            scenario=scenario,
            window=MonitoringWindow(
                start_time=None if not window else window[0].timestamp,
                end_time=None if not window else window[-1].timestamp,
                max_predictions=self.settings.window_size,
            ),
        )
        evidence = {
            "result_id": assessment.result_id,
            "reference_id": assessment.reference_dataset_id,
            "model_version": model_version,
            "runtime_manifest_sha256": runtime_manifest_sha256,
            "vocabulary_digest": vocabulary_digest,
            "source": source,
            "feature_schema_version": feature_schema_version,
            "checked_at": checked_at,
            "expected_evidently_version": EVIDENTLY_VERSION,
            "statistics_unavailable": statistics_unavailable,
            "policy": self.settings.to_dict(),
            "compatibility_error": reason,
            "support": support,
            "prediction_test": None if prediction_test is None else prediction_test.to_dict(),
            "prediction_reference_support": 0
            if reference is None or reference.predictions is None
            else len(reference.predictions),
            "prediction_current_support": len(window),
        }
        try:
            evidence["installed_evidently_version"] = importlib.metadata.version("evidently")
        except importlib.metadata.PackageNotFoundError:
            evidence["installed_evidently_version"] = None
        return assessment, evidence

    @staticmethod
    def _compatibility(
        reference: ReferenceDistribution | None,
        model_version: str,
        runtime_digest: str,
        vocabulary_digest: str,
    ) -> str | None:
        """Never compare different immutable model/vocabulary/reference definitions."""
        if reference is None:
            return "reference_unavailable"
        reference.__post_init__()
        if (
            reference.model_version != model_version
            or reference.runtime_manifest_sha256 != runtime_digest
        ):
            return "reference_runtime_mismatch"
        if reference.vocabulary_digest != vocabulary_digest:
            return "reference_vocabulary_mismatch"
        return None

    def _features(
        self,
        reference: ReferenceDistribution | None,
        events: Sequence[PredictionEvent],
        *,
        unavailable: bool,
    ) -> tuple[tuple[FeatureAssessment, ...], dict[str, object], bool]:
        """Drop nulls independently and require valid support in both distributions."""
        features = []
        support = {}
        failed = False
        for name in FEATURE_NAMES:
            ref_values = (
                []
                if reference is None
                else [
                    getattr(row, name)
                    for row in reference.features
                    if getattr(row, name) is not None
                ]
            )
            cur_values = [getattr(row, name) for row in events if getattr(row, name) is not None]
            support[name] = {"reference": len(ref_values), "current": len(cur_values)}
            result = None
            if (
                not unavailable
                and min(len(ref_values), len(cur_values)) >= self.settings.minimum_sample_size
            ):
                try:
                    result = evidently_column_test(
                        ref_values,
                        cur_values,
                        method=self.settings.numerical_method,
                        threshold=self.settings.feature_thresholds[name],
                        categorical=False,
                    )
                except DriftUnavailable:
                    failed = True
                    LOGGER.warning("Monitoring statistical assessment unavailable")
            features.append(
                FeatureAssessment(
                    name=name,
                    statistical_method=None if result is None else result.method,
                    score=None if result is None else result.score,
                    threshold=None if result is None else result.threshold,
                    drift_detected=None if result is None else result.drift_detected,
                )
            )
        return tuple(features), support, failed

    def _overall(
        self, features: Sequence[FeatureAssessment], *, unavailable: bool
    ) -> tuple[str, int | None, float | None]:
        """Only fully assessed required features can establish an overall drift share."""
        if unavailable:
            return "unavailable", None, None
        if any(result.drift_detected is None for result in features):
            return "insufficient_data", None, None
        count = sum(result.drift_detected for result in features)
        share = count / len(FEATURE_NAMES)
        return (
            ("drift_detected" if share >= self.settings.drift_share else "no_drift"),
            count,
            share,
        )

    def _predictions(
        self,
        reference: ReferenceDistribution | None,
        events: Sequence[PredictionEvent],
        *,
        unavailable: bool,
    ) -> tuple[str, StatisticalResult | None]:
        """Compare actual same-version class distributions, never human labels as predictions."""
        if unavailable or reference is None or reference.predictions is None:
            return "unavailable", None
        if min(len(reference.predictions), len(events)) < self.settings.minimum_sample_size:
            return "insufficient_data", None
        try:
            result = evidently_column_test(
                reference.predictions,
                [row.predicted_quality for row in events],
                method=self.settings.prediction_method,
                threshold=self.settings.prediction_threshold,
                categorical=True,
            )
            return ("drift_detected" if result.drift_detected else "no_drift"), result
        except DriftUnavailable:
            LOGGER.warning("Monitoring prediction distribution assessment unavailable")
            return "unavailable", None
