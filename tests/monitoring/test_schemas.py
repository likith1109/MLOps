"""Schema shape, nullability, validation and privacy boundary tests."""

from dataclasses import fields, replace

import pytest

from src.monitoring.schemas import (
    FeatureAssessment,
    MonitoringAssessment,
    MonitoringFeatures,
    Performance,
    PredictionEvent,
    SimulationJob,
)


def test_exact_event_and_feature_fields(event: PredictionEvent) -> None:
    """The Python event exposes exactly the agreed fields, without raw text extras."""
    expected = {
        "prediction_id",
        "timestamp",
        "model_version",
        "predicted_quality",
        "latency_ms",
        "candidate_word_count",
        "candidate_char_count",
        "reference_word_count",
        "reference_char_count",
        "lexical_similarity",
        "lexical_oov_ratio",
        "feature_schema_version",
        "source",
        "scenario",
        "batch_id",
        "ground_truth",
        "status",
        "error_code",
    }
    assert {field.name for field in fields(PredictionEvent)} == expected
    assert set(event.to_dict()) == expected
    assert set(MonitoringFeatures.unavailable().to_dict()) == {
        "candidate_word_count",
        "candidate_char_count",
        "reference_word_count",
        "reference_char_count",
        "lexical_similarity",
        "lexical_oov_ratio",
        "feature_schema_version",
    }
    assert not hasattr(event, "__dict__")
    with pytest.raises(TypeError):
        PredictionEvent(**event.to_dict(), candidate_answer="must not be accepted")


@pytest.mark.parametrize(
    "changes",
    [
        {"prediction_id": "private user"},
        {"timestamp": "2026-12-01"},
        {"timestamp": "2026-12-01T00:00:00+01:00"},
        {"timestamp": "2026-02-30T00:00:00Z"},
        {"model_version": "/private/model"},
        {"predicted_quality": "good"},
        {"latency_ms": float("nan")},
        {"latency_ms": float("inf")},
        {"latency_ms": -1},
        {"latency_ms": True},
        {"candidate_word_count": True},
        {"candidate_word_count": -1},
        {"reference_char_count": 2.5},
        {"lexical_similarity": 1.1},
        {"lexical_oov_ratio": -0.1},
        {"feature_schema_version": "2.0.0"},
        {"source": "browser"},
        {"scenario": "unrelated_answers"},
        {"batch_id": "batch with raw text"},
        {"ground_truth": "Good"},
        {"status": "failed"},
        {"error_code": "Traceback private answer"},
        {"status": "error", "error_code": "inference_failed"},
        {"model_version": None},
        {"predicted_quality": None},
    ],
)
def test_bad_event_metadata_is_rejected_without_echo(
    event: PredictionEvent, changes: dict[str, object]
) -> None:
    """Invalid telemetry never silently mutates the actual model output or version."""
    with pytest.raises(ValueError) as error:
        replace(event, **changes)
    assert "private" not in str(error.value)
    assert "Traceback" not in str(error.value)


def test_utc_timestamp_canonicalization(event: PredictionEvent) -> None:
    """Equivalent UTC forms sort consistently at sub-second resolution."""
    assert event.timestamp == "2026-12-01T00:00:00.000000Z"
    assert (
        replace(event, timestamp="2026-12-01T00:00:00.1Z").timestamp
        == "2026-12-01T00:00:00.100000Z"
    )


def test_error_event_and_internal_simulation_metadata(event: PredictionEvent) -> None:
    """Only the internal simulation context can carry a valid human label."""
    error = replace(event, predicted_quality=None, status="error", error_code="prediction_failed")
    assert error.predicted_quality is None
    assert replace(error, model_version=None).model_version is None
    simulated = replace(
        event,
        source="simulation_drift",
        scenario="quality_distribution_shift",
        batch_id="batch-fixture",
        ground_truth="Poor",
    )
    assert simulated.to_dict()["ground_truth"] == "Poor"
    with pytest.raises(ValueError):
        replace(simulated, ground_truth="LLM grade")


def test_assessment_roundtrip_shapes_preserve_unknowns(assessment: MonitoringAssessment) -> None:
    """History has typed nested objects, with unknown measurements kept null."""
    data = assessment.to_dict()
    assert data["features"] == []
    assert data["performance"] == {
        "labeled_sample_count": 0,
        "accuracy": None,
        "macro_f1": None,
        "per_class_recall": None,
    }
    assert data["window"] == {"start_time": None, "end_time": None, "max_predictions": 100}
    with pytest.raises(TypeError):
        replace(assessment, raw_answers=[])
    with pytest.raises(ValueError):
        replace(assessment, features=({"raw_answer": "private"},))
    with pytest.raises(ValueError):
        replace(assessment, drifted_feature_count=0, drifted_feature_share=0.0)
    with pytest.raises(ValueError):
        replace(assessment, data_drift_status="no_drift")
    with pytest.raises(ValueError):
        Performance(labeled_sample_count=0, accuracy=0.0, macro_f1=None, per_class_recall=None)
    with pytest.raises(ValueError):
        FeatureAssessment(
            name="candidate_answer",
            statistical_method=None,
            score=None,
            threshold=None,
            drift_detected=None,
        )


@pytest.mark.parametrize(
    "changes",
    [
        {"processed": -1},
        {"processed": 101},
        {"status": "done"},
        {"status": "completed"},
        {"status": "failed"},
        {"total": True},
    ],
)
def test_job_progress_and_failure_rules(changes: dict[str, object]) -> None:
    """Persisted progress must be coherent before a future runner can expose it."""
    job = SimulationJob(
        run_id="job-fixture",
        status="queued",
        processed=0,
        total=100,
        model_version="1.0.0",
        result_id=None,
        error_code=None,
    )
    with pytest.raises(ValueError):
        replace(job, **changes)
