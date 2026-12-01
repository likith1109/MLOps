"""Actual Evidently calculations on labelled synthetic fixtures, never production claims."""

import hashlib
import json
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import pytest

from src.monitoring.drift import DriftAssessor, DriftUnavailable, load_drift_settings
from src.monitoring.references import ReferenceError, bind_model_reference, prepare_reference
from src.monitoring.schemas import FEATURE_NAMES, MonitoringAssessment, clock_timestamp
from src.monitoring.storage import SQLiteStore

from .conftest import NOW
from .reference_fixtures import RUNTIME_DIGEST, assess_kwargs, fixture_events


def test_reference_like_batch_real_evidently(assessor, bound_reference, reference_settings) -> None:
    """Same distributions genuinely produce nondrift; no classifier/scoring is mocked."""
    result = assessor.assess(
        bound_reference, fixture_events(reference_settings), **assess_kwargs(bound_reference)
    )
    assert type(result) is MonitoringAssessment
    assert result.data_drift_status == result.prediction_drift_status == "no_drift"
    assert result.drifted_feature_count == 0 and result.drifted_feature_share == 0.0
    assert result.sample_size == 60 and result.total_monitored_features == 6
    assert result.performance.labeled_sample_count == 0
    assert result.performance.accuracy is None and result.performance.macro_f1 is None
    assert [item.name for item in result.features] == list(FEATURE_NAMES)
    assert all(
        item.statistical_method == "ks" and item.score == 1.0 and item.drift_detected is False
        for item in result.features
    )


def test_clearly_shifted_batch_actual_statistics(
    assessor, bound_reference, reference_settings
) -> None:
    """Real KS and class-distribution calculations detect deliberately shifted fixtures."""
    events = fixture_events(reference_settings, shifted=True, source="simulation_drift")
    result = assessor.assess(
        bound_reference, events, **assess_kwargs(bound_reference, source="simulation_drift")
    )
    assert result.data_drift_status == result.prediction_drift_status == "drift_detected"
    assert result.drifted_feature_count >= 3
    assert result.drifted_feature_share >= assessor.settings.drift_share
    assert result.scenario == "unrelated_answers"
    assert all(event.ground_truth is None for event in events)
    assert result.performance.accuracy is None
    assert any(item.score < item.threshold for item in result.features if item.drift_detected)


def test_insufficient_data_keeps_unknown_statistics(
    assessor, bound_reference, reference_settings
) -> None:
    """An unassessed window cannot be reported as healthy zero drift."""
    events = fixture_events(reference_settings)[: assessor.settings.minimum_sample_size - 1]
    with patch("src.monitoring.drift.evidently_column_test") as vendor:
        result = assessor.assess(bound_reference, events, **assess_kwargs(bound_reference))
    vendor.assert_not_called()
    assert result.data_drift_status == result.prediction_drift_status == "insufficient_data"
    assert result.drifted_feature_count is result.drifted_feature_share is None
    assert all(
        item.score is item.threshold is item.drift_detected is None for item in result.features
    )
    assert result.sample_size == len(events)


def test_per_feature_null_support_is_not_complete_row_filtering(
    assessor, bound_reference, reference_settings
) -> None:
    """Missing OOV must not prevent actual tests of the other five feature distributions."""
    events = [
        replace(event, lexical_oov_ratio=None) for event in fixture_events(reference_settings)
    ]
    result = assessor.assess(bound_reference, events, **assess_kwargs(bound_reference))
    assert result.data_drift_status == "insufficient_data"
    assert result.prediction_drift_status == "no_drift"
    assert result.features[-1].drift_detected is None
    assert all(item.score == 1.0 for item in result.features[:-1])
    assert result.drifted_feature_count is None


@pytest.mark.parametrize("mismatch", ["version", "runtime", "vocabulary"])
def test_incompatible_reference_is_unavailable_not_nondrift(
    assessor, bound_reference, reference_settings, mismatch: str
) -> None:
    """An incompatible baseline is never treated as a valid no-drift comparison."""
    kwargs = assess_kwargs(bound_reference)
    if mismatch == "version":
        kwargs["model_version"] = "2.0.0"
    elif mismatch == "runtime":
        kwargs["runtime_manifest_sha256"] = hashlib.sha256(b"other-fixture-runtime").hexdigest()
    else:
        kwargs["vocabulary_digest"] = hashlib.sha256(b"other-fixture-vocabulary").hexdigest()
    with patch("src.monitoring.drift.evidently_column_test") as vendor:
        result = assessor.assess(bound_reference, fixture_events(reference_settings), **kwargs)
    vendor.assert_not_called()
    assert result.data_drift_status == result.prediction_drift_status == "unavailable"
    assert result.drifted_feature_share is None
    assert all(item.score is None for item in result.features)


def test_schema_mismatch_is_explicit(assessor, bound_reference, reference_settings) -> None:
    """No unimplemented schema can be relabeled as 1.0.0 or stored as a fake assessment."""
    with pytest.raises(ReferenceError, match="unsupported_current_feature_schema"):
        assessor.assess(
            bound_reference,
            fixture_events(reference_settings),
            feature_schema_version="2.0.0",
            **assess_kwargs(bound_reference),
        )


def test_partition_before_rolling_and_future_error_exclusion(
    assessor, bound_reference, reference_settings
) -> None:
    """Other versions, simulations, errors and future rows cannot alter user drift."""
    user = fixture_events(reference_settings)
    other_version = fixture_events(reference_settings, shifted=True, model_version="2.0.0")
    simulated = fixture_events(reference_settings, shifted=True, source="simulation_drift")
    future = [replace(event, timestamp=clock_timestamp(NOW + timedelta(days=1))) for event in user]
    failed = replace(
        user[0],
        prediction_id=str(uuid4()),
        status="error",
        predicted_quality=None,
        error_code="prediction_failed",
    )
    result = assessor.assess(
        bound_reference,
        [*user, failed, *other_version, *simulated, *future],
        **assess_kwargs(bound_reference),
    )
    assert result.sample_size == len(user)
    assert result.data_drift_status == "no_drift" and result.prediction_drift_status == "no_drift"
    assert result.source == "user" and result.scenario is None
    assert result.window.start_time == result.window.end_time == clock_timestamp(NOW)
    older = [replace(event, timestamp=clock_timestamp(NOW - timedelta(days=1))) for event in user]
    empty = assessor.assess(
        bound_reference, older, start_time=clock_timestamp(NOW), **assess_kwargs(bound_reference)
    )
    assert empty.sample_size == 0
    assert empty.window.start_time is empty.window.end_time is None
    assert empty.data_drift_status == "insufficient_data"


def test_overall_drift_uses_configured_fraction(
    assessor, bound_reference, reference_settings
) -> None:
    """A nonzero measured subthreshold count is legal in the unchanged assessment schema."""
    events = [
        replace(event, candidate_word_count=9999) for event in fixture_events(reference_settings)
    ]
    result = assessor.assess(bound_reference, events, **assess_kwargs(bound_reference))
    assert result.drifted_feature_count == 1
    assert result.drifted_feature_share == pytest.approx(1 / 6)
    assert result.data_drift_status == "no_drift"
    lower = DriftAssessor(
        replace(assessor.settings, drift_share=1 / 6), assessor.reference_dir, clock=lambda: NOW
    )
    assert (
        lower.assess(bound_reference, events, **assess_kwargs(bound_reference)).data_drift_status
        == "drift_detected"
    )


def test_missing_prediction_reference_does_not_use_human_training_labels(
    assessor, reference_settings
) -> None:
    """Input features remain assessable without claiming a model prediction baseline."""
    _, base = prepare_reference(reference_settings)
    data_only = bind_model_reference(
        base, model_version="1.0.0", runtime_manifest_sha256=RUNTIME_DIGEST
    )
    result = assessor.assess(
        data_only, fixture_events(reference_settings), **assess_kwargs(data_only)
    )
    assert result.data_drift_status == "no_drift"
    assert result.prediction_drift_status == "unavailable"


def test_vendor_failure_is_unavailable_and_sanitized(
    assessor, bound_reference, reference_settings, caplog
) -> None:
    """Dependency/output failure does not masquerade as insufficient data or drift absence."""
    marker = "RAW_TEXT_PRIVATE_PATH_DO_NOT_EXPOSE"
    with patch("src.monitoring.drift.evidently_column_test", side_effect=DriftUnavailable(marker)):
        result = assessor.assess(
            bound_reference, fixture_events(reference_settings), **assess_kwargs(bound_reference)
        )
    assert result.data_drift_status == result.prediction_drift_status == "unavailable"
    assert result.drifted_feature_count is None
    assert marker not in caplog.text


def test_exact_history_persistence_and_private_evidence(
    assessor, bound_reference, reference_settings, store: SQLiteStore
) -> None:
    """Persist actual library outcomes via the existing SQLite method, without raw fields."""
    events = fixture_events(reference_settings, shifted=True, source="simulation_drift")
    result = assessor.assess_and_persist(
        store, bound_reference, events, **assess_kwargs(bound_reference, source="simulation_drift")
    )
    assert store.get_assessment(result.result_id) == result
    evidence_path = assessor.reference_dir / "assessments" / f"{result.result_id}.json"
    evidence = json.loads(evidence_path.read_text())
    assert evidence["expected_evidently_version"] == "0.7.23"
    assert evidence["prediction_test"]["method"] == "jensenshannon"
    assert evidence["prediction_test"]["drift_detected"] is True
    assert evidence["support"]["candidate_word_count"] == {"reference": 60, "current": 60}
    assert not evidence["statistics_unavailable"]
    assert (assessor.reference_dir / f"{bound_reference.reference_id}.json").is_file()
    for path in assessor.reference_dir.rglob("*.json"):
        encoded = path.read_text()
        assert "unrelated banana airplane" not in encoded
        assert "candidate_answer" not in encoded and "reference_answer" not in encoded
        assert str(reference_settings.dataset_path) not in encoded
    fields = set(result.to_dict())
    assert fields == {
        "model_version",
        "data_drift_status",
        "prediction_drift_status",
        "drifted_feature_count",
        "total_monitored_features",
        "drifted_feature_share",
        "sample_size",
        "reference_dataset_id",
        "feature_schema_version",
        "last_checked_at",
        "features",
        "performance",
        "result_id",
        "source",
        "scenario",
        "window",
    }


def test_human_labeled_performance_uses_only_valid_subset(
    assessor, bound_reference, reference_settings
) -> None:
    """Only trusted fixture labels are evaluated; missing-class recall is not zero-filled."""
    events = fixture_events(reference_settings, source="simulation_normal")
    labeled = [
        replace(events[0], predicted_quality="Good", ground_truth="Good"),
        replace(events[1], predicted_quality="Poor", ground_truth="Good"),
        *events[2:],
    ]
    result = assessor.assess(
        bound_reference, labeled, **assess_kwargs(bound_reference, source="simulation_normal")
    )
    assert result.performance.labeled_sample_count == 2
    assert result.performance.accuracy == 0.5
    assert result.performance.per_class_recall["Good"] == 0.5
    assert result.performance.per_class_recall["Excellent"] is None
    assert result.performance.macro_f1 == pytest.approx((2 / 3) / 4)


def test_deterministic_scores_and_missing_configuration(
    assessor, bound_reference, reference_settings, tmp_path: Path
) -> None:
    """Repeated calculations agree; absent shared policy is a blocker, not invented defaults."""
    events = fixture_events(reference_settings)
    first = assessor.assess(bound_reference, events, **assess_kwargs(bound_reference)).to_dict()
    second = assessor.assess(
        bound_reference, reversed(events), **assess_kwargs(bound_reference)
    ).to_dict()
    assert first.pop("result_id") != second.pop("result_id")
    assert first == second
    params = tmp_path / "missing-params.yaml"
    params.write_text("phase3_monitoring: {}")
    with pytest.raises(ValueError, match="missing drift configuration"):
        load_drift_settings(params)


def test_bounded_sqlite_window_is_partitioned_and_assessable(
    assessor,
    bound_reference,
    reference_settings,
    store: SQLiteStore,
) -> None:
    """Read actual stored telemetry, excluding errors and other sources/versions before LIMIT."""
    user = fixture_events(reference_settings)
    other = fixture_events(reference_settings, shifted=True, model_version="2.0.0")
    simulations = fixture_events(reference_settings, shifted=True, source="simulation_drift")
    vocabulary, _ = prepare_reference(reference_settings)
    for event in (*user, *other, *simulations):
        store.append_prediction(event, vocabulary)
    failure = replace(
        user[0],
        prediction_id=str(uuid4()),
        status="error",
        predicted_quality=None,
        error_code="prediction_failed",
    )
    store.append_prediction(failure, vocabulary)
    rows = store.read_prediction_window(
        model_version="1.0.0",
        source="user",
        feature_schema_version="1.0.0",
        limit=assessor.settings.window_size,
    )
    assert len(rows) == len(user)
    assert all(row.source == "user" and row.model_version == "1.0.0" for row in rows)
    assert (
        assessor.assess_and_persist(
            store, bound_reference, rows, **assess_kwargs(bound_reference)
        ).data_drift_status
        == "no_drift"
    )
    assert (
        store.read_prediction_window(
            model_version="1.0.0",
            source="user",
            feature_schema_version="1.0.0",
            limit=100,
            end_time=clock_timestamp(NOW),
        )
        == ()
    )
    assert (
        len(
            store.read_prediction_window(
                model_version="1.0.0",
                source="user",
                feature_schema_version="1.0.0",
                limit=assessor.settings.minimum_sample_size,
                start_time=clock_timestamp(NOW),
            )
        )
        == assessor.settings.minimum_sample_size
    )


def test_subthreshold_feature_drift_persists_in_existing_schema(
    assessor,
    bound_reference,
    reference_settings,
    store: SQLiteStore,
) -> None:
    """A valid nonzero feature count under the overall threshold survives SQLite roundtrip."""
    events = [
        replace(event, candidate_word_count=9999) for event in fixture_events(reference_settings)
    ]
    result = assessor.assess_and_persist(
        store, bound_reference, events, **assess_kwargs(bound_reference)
    )
    restored = store.get_assessment(result.result_id)
    assert restored == result
    assert restored.data_drift_status == "no_drift"
    assert restored.drifted_feature_count == 1


def test_stored_assessment_failure_is_not_reported_as_success(
    assessor,
    bound_reference,
    reference_settings,
    store: SQLiteStore,
) -> None:
    """A failed history write remains explicit even if private reference evidence exists."""
    from src.monitoring.storage import StorageError

    with patch.object(store, "append_assessment", side_effect=StorageError("storage_unavailable")):
        with pytest.raises(StorageError):
            assessor.assess_and_persist(
                store,
                bound_reference,
                fixture_events(reference_settings),
                **assess_kwargs(bound_reference),
            )
    import sqlite3

    with sqlite3.connect(store.settings.database_path) as connection:
        assert connection.execute("SELECT count(*) FROM monitoring_assessments").fetchone()[0] == 0


def test_missing_reference_is_unavailable_not_replaced(
    assessor, bound_reference, reference_settings
) -> None:
    """No reference-like fixture or test dataset is substituted by the assessor."""
    with patch("src.monitoring.drift.evidently_column_test") as vendor:
        result = assessor.assess(
            None, fixture_events(reference_settings), **assess_kwargs(bound_reference)
        )
    vendor.assert_not_called()
    assert result.data_drift_status == result.prediction_drift_status == "unavailable"
    assert result.reference_dataset_id is None
    assert result.sample_size == 60
    assert result.drifted_feature_count is None


def test_rolling_limit_uses_latest_matching_successes(
    assessor, bound_reference, reference_settings
) -> None:
    """The reported window bounds come from selected observations, not invented timestamps."""
    base = fixture_events(reference_settings)
    events = [
        replace(
            base[index % len(base)],
            prediction_id=str(uuid4()),
            timestamp=clock_timestamp(NOW - timedelta(seconds=119 - index)),
        )
        for index in range(120)
    ]
    result = assessor.assess(bound_reference, events, **assess_kwargs(bound_reference))
    assert result.sample_size == assessor.settings.window_size
    assert result.window.start_time == clock_timestamp(
        NOW - timedelta(seconds=assessor.settings.window_size - 1)
    )
    assert result.window.end_time == clock_timestamp(NOW)
