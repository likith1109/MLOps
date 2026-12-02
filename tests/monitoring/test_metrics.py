"""Observed transport fixtures only; real client counters and actual SQLite/Evidently."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import pytest
from prometheus_client.parser import text_string_to_metric_families

from src.monitoring import MonitoringService
from src.monitoring.metrics import (
    METRIC_LABELS,
    MonitoringMetrics,
    load_metrics_settings,
)
from src.monitoring.schemas import QUALITY_CLASSES


@pytest.fixture
def metric_settings():
    return load_metrics_settings(Path(__file__).with_name("metrics_params.yaml"))


@pytest.fixture
def metric_environment(settings, vocabulary, metric_settings):
    service = MonitoringService(settings, vocabulary)
    service.initialize()
    exporter = MonitoringMetrics(
        metric_settings,
        service.store,
        diagnostics=lambda: (service.state(),),
        dependencies_ready=lambda: True,
    )
    return exporter, service


def samples(exporter):
    """Decode the real text exposition, not private client implementation internals."""
    return [
        sample
        for family in text_string_to_metric_families(exporter.render().decode())
        for sample in family.samples
    ]


def values(exporter, metric):
    return [(dict(item.labels), item.value) for item in samples(exporter) if item.name == metric]


@pytest.mark.parametrize("source", ["user", "simulation_normal", "simulation_drift"])
@pytest.mark.parametrize("quality", QUALITY_CLASSES)
def test_actual_outcomes_latency_and_label_contract(metric_environment, event, source, quality):
    exporter, service = metric_environment
    event = replace(
        event,
        predicted_quality=quality,
        source=source,
        scenario="short_answers" if source == "simulation_drift" else None,
        batch_id=None if source == "user" else "fixture-batch",
    )
    token = exporter.begin_attempt(model_version=event.model_version, source=source)
    assert token.complete(event)
    service(event)  # SQLite logging must not increment the exporter a second time.
    assert not token.complete(event)
    assert not token.reject()
    assert values(exporter, "interview_predictions_total") == [
        ({"model_version": "1.0.0", "predicted_quality": quality, "source": source}, 1)
    ]
    assert (
        values(exporter, "interview_inference_duration_seconds_sum")[0][1]
        == event.latency_ms / 1000
    )
    assert values(exporter, "interview_inference_duration_seconds_count")[0][1] == 1
    for sample in samples(exporter):
        base = sample.name
        for suffix in ("_bucket", "_count", "_sum"):
            if base.endswith(suffix):
                base = base.removesuffix(suffix)
        assert base in METRIC_LABELS
        assert set(sample.labels) == set(METRIC_LABELS[base]) | (
            {"le"} if sample.name.endswith("_bucket") else set()
        )
        assert not any(
            field in sample.labels
            for field in (
                "request_id",
                "prediction_id",
                "timestamp",
                "error_code",
                "user_id",
                "scenario",
            )
        )


def test_rejections_errors_and_duplicate_finally_paths(metric_environment, event):
    exporter, service = metric_environment
    token = exporter.begin_attempt(model_version=None, source="user")
    assert token.reject() and not token.reject()
    service.record_prediction_error(model_version=None, source="user", code="invalid_request")
    failure = replace(event, status="error", predicted_quality=None, error_code="inference_failed")
    executed = exporter.begin_attempt(model_version="1.0.0", source="user")
    assert executed.complete(failure)
    assert not executed.reject()
    assert sorted(value for _, value in values(exporter, "interview_prediction_errors_total")) == [
        1,
        1,
    ]
    assert values(exporter, "interview_inference_duration_seconds_count")[0][1] == 1
    assert values(exporter, "interview_predictions_total") == []


def test_same_attempt_concurrency_never_double_counts(metric_environment, event):
    exporter, _ = metric_environment
    token = exporter.begin_attempt(model_version="1.0.0", source="user")
    with ThreadPoolExecutor(max_workers=8) as pool:
        assert sum(pool.map(token.complete, [event] * 40)) == 1
    assert values(exporter, "interview_predictions_total")[0][1] == 1
    assert values(exporter, "interview_inference_duration_seconds_count")[0][1] == 1


def test_concurrent_distinct_attempts_count_real_completions(metric_environment, event):
    exporter, _ = metric_environment

    def complete(_):
        return exporter.begin_attempt(model_version="1.0.0", source="user").complete(
            replace(event, prediction_id=str(uuid4()))
        )

    with ThreadPoolExecutor(max_workers=8) as pool:
        completed = sum(pool.map(complete, range(60)))
    assert values(exporter, "interview_predictions_total")[0][1] == completed
    assert values(exporter, "interview_inference_duration_seconds_count")[0][1] == completed


@pytest.mark.parametrize(
    "version,source",
    [("raw_answer", "user"), ("/private/path", "user"), ("1.0.0", "arbitrary-user-id")],
)
def test_untrusted_labels_never_escape(metric_environment, event, version, source, caplog):
    exporter, _ = metric_environment
    attempt = exporter.begin_attempt(model_version=version, source=source)
    assert not attempt.complete(event)
    assert values(exporter, "interview_predictions_total") == []
    assert values(exporter, "interview_prediction_errors_total") == []
    assert values(exporter, "interview_monitoring_ready")[0][1] == 0
    text = exporter.render().decode() + caplog.text
    assert (
        "raw_answer" not in text and "/private/path" not in text and "arbitrary-user-id" not in text
    )


def test_mismatched_captured_version_fails_nonfatally(metric_environment, event):
    exporter, _ = metric_environment
    token = exporter.begin_attempt(model_version="2.0.0", source="user")
    assert not token.complete(event)
    assert values(exporter, "interview_predictions_total") == []
    assert values(exporter, "interview_monitoring_ready")[0][1] == 0


def test_metric_update_failure_is_nonfatal_and_consumes_token(metric_environment, event, caplog):
    exporter, _ = metric_environment
    token = exporter.begin_attempt(model_version="1.0.0", source="user")
    with patch.object(
        exporter._predictions, "labels", side_effect=RuntimeError("PRIVATE_RAW_TRANSCRIPT_SECRET")
    ):
        assert not token.complete(event)
    assert not token.complete(event)
    assert values(exporter, "interview_predictions_total") == []
    assert values(exporter, "interview_monitoring_ready")[0][1] == 0
    assert "PRIVATE_RAW" not in caplog.text


def test_logging_failure_does_not_erase_success_or_recount_on_scrape(metric_environment, event):
    exporter, service = metric_environment
    token = exporter.begin_attempt(model_version="1.0.0", source="user")
    assert token.complete(event)
    with patch.object(service.store, "append_prediction", side_effect=OSError("private-db")):
        service(event)
    for _ in range(3):
        assert values(exporter, "interview_prediction_logging_errors_total")[0][1] == 1
        assert values(exporter, "interview_predictions_total")[0][1] == 1
        assert values(exporter, "interview_monitoring_ready")[0][1] == 0
    assert not token.complete(event)
    service(event)
    assert values(exporter, "interview_monitoring_ready")[0][1] == 1
    assert values(exporter, "interview_predictions_total")[0][1] == 1


def test_real_assessment_gauges_restore_without_counter_replay(
    metric_environment, assessor, bound_reference, reference_settings
):
    from .reference_fixtures import assess_kwargs, fixture_events

    exporter, service = metric_environment
    assessment = assessor.assess_and_persist(
        service.store,
        bound_reference,
        fixture_events(reference_settings),
        **assess_kwargs(bound_reference),
    )
    assert values(exporter, "interview_data_drift_detected")[0][1] == 0
    assert values(exporter, "interview_monitoring_sample_size")[0][1] == assessment.sample_size
    assert values(exporter, "interview_model_accuracy") == []
    for feature in assessment.features:
        score = {
            (labels["model_version"], labels["source"], labels["feature"]): value
            for labels, value in values(exporter, "interview_feature_drift_score")
        }
        assert score[("1.0.0", "user", feature.name)] == feature.score
    restored = MonitoringMetrics(
        exporter.settings,
        service.store,
        diagnostics=lambda: (service.state(),),
        dependencies_ready=lambda: True,
    )
    assert values(restored, "interview_data_drift_detected") == values(
        exporter, "interview_data_drift_detected"
    )
    assert values(restored, "interview_predictions_total") == []
    assert values(restored, "interview_inference_duration_seconds_count") == []
    assert values(restored, "interview_active_model") == []


@pytest.mark.parametrize("status", ["insufficient_data", "unavailable"])
def test_unknown_drift_is_omitted_not_zero(metric_environment, assessment, status):
    exporter, service = metric_environment
    assessment = replace(
        assessment, source="user", data_drift_status=status, prediction_drift_status=status
    )
    service.store.append_assessment(assessment, recorded_at=datetime.now(timezone.utc).isoformat())
    assert values(exporter, "interview_monitoring_sample_size")[0][1] == 0
    assert values(exporter, "interview_data_drift_detected") == []
    assert values(exporter, "interview_prediction_drift_detected") == []
    assert values(exporter, "interview_drifted_feature_share") == []
    assert values(exporter, "interview_drifted_features") == []
    assert values(exporter, "interview_model_accuracy") == []
    assert values(exporter, "interview_monitoring_last_run_timestamp_seconds") == []


def test_empty_database_does_not_invent_gauges(metric_environment):
    exporter, _ = metric_environment
    assert values(exporter, "interview_monitoring_sample_size") == []
    assert values(exporter, "interview_monitoring_ready")[0][1] == 1
    assert values(exporter, "interview_active_model") == []


def test_swap_schema_and_restart_remove_stale_series(metric_environment, assessment):
    exporter, service = metric_environment
    service.store.append_assessment(assessment, recorded_at=datetime.now(timezone.utc).isoformat())
    assert exporter.set_runtime("1.0.0")
    assert exporter.set_runtime("2.0.0")
    assert values(exporter, "interview_active_model") == [({"model_version": "2.0.0"}, 1)]
    assert exporter.set_runtime(None)
    assert values(exporter, "interview_active_model") == []
    assert values(exporter, "interview_monitoring_sample_size")
    assert exporter.set_feature_schema("1.0.0", "2.0.0")
    assert values(exporter, "interview_monitoring_sample_size") == []
    assert exporter.set_feature_schema("1.0.0", "1.0.0")
    assert values(exporter, "interview_monitoring_sample_size")


def test_reset_clears_simulation_gauges_only_and_keeps_counters(
    metric_environment, assessment, event
):
    exporter, service = metric_environment
    service.store.initialize_simulation_storage()
    for source in ("user", "simulation_normal", "simulation_drift"):
        row = replace(assessment, result_id=str(uuid4()), source=source)
        service.store.append_assessment(row, recorded_at=datetime.now(timezone.utc).isoformat())
    exporter.begin_attempt(model_version="1.0.0", source="user").complete(event)
    service.store.reset_simulation_window(timestamp=datetime.now(timezone.utc).isoformat())
    assert values(exporter, "interview_monitoring_sample_size") == [
        ({"model_version": "1.0.0", "source": "user"}, 0)
    ]
    assert values(exporter, "interview_predictions_total")[0][1] == 1
    assert service.store.list_history()["total"] == 3


def test_storage_unavailable_omits_uncertain_gauges(metric_environment, assessment):
    exporter, service = metric_environment
    service.store.append_assessment(assessment, recorded_at=datetime.now(timezone.utc).isoformat())
    with patch.object(
        service.store, "read_metrics_assessments", side_effect=OSError("private secret")
    ):
        assert values(exporter, "interview_monitoring_ready")[0][1] == 0
        assert values(exporter, "interview_monitoring_sample_size") == []
    assert values(exporter, "interview_monitoring_ready")[0][1] == 1


@pytest.mark.parametrize(
    "changes",
    [
        {"model_versions": ()},
        {"model_versions": ("unavailable",)},
        {"model_versions": ("1.0.0", "1.0.0")},
        {"inference_buckets_seconds": (0, 1)},
        {"inference_buckets_seconds": (2, 1)},
        {"inference_buckets_seconds": (float("inf"),)},
        {"feature_schema_version": "2.0.0"},
    ],
)
def test_configuration_fail_closed(metric_settings, changes):
    with pytest.raises(ValueError):
        replace(metric_settings, **changes)


def test_missing_configuration_no_hidden_defaults(tmp_path):
    path = tmp_path / "params.yaml"
    path.write_text("phase3_monitoring: {}")
    with pytest.raises(ValueError):
        load_metrics_settings(path)


def test_same_event_id_across_callbacks_is_observed_once(metric_environment, event):
    exporter, _ = metric_environment

    def duplicate(_):
        return exporter.begin_attempt(model_version="1.0.0", source="user").complete(event)

    with ThreadPoolExecutor(max_workers=8) as pool:
        assert sum(pool.map(duplicate, range(40))) == 1
    assert values(exporter, "interview_predictions_total")[0][1] == 1
    assert values(exporter, "interview_inference_duration_seconds_count")[0][1] == 1


def test_deduplication_capacity_degrades_without_eviction_or_inference_failure(
    metric_environment, event
):
    exporter, _ = metric_environment
    exporter.settings = replace(exporter.settings, max_observed_events=1)
    assert exporter.begin_attempt(model_version="1.0.0", source="user").complete(event)
    different = replace(event, prediction_id=str(uuid4()))
    assert not exporter.begin_attempt(model_version="1.0.0", source="user").complete(different)
    assert not exporter.begin_attempt(model_version="1.0.0", source="user").complete(event)
    assert len(exporter._observed_ids) == 1
    assert values(exporter, "interview_predictions_total")[0][1] == 1
    assert values(exporter, "interview_monitoring_ready")[0][1] == 0


def test_scrape_callbacks_do_not_hold_inference_observation_lock(metric_environment, event):
    from threading import Event

    exporter, service = metric_environment
    entered, release = Event(), Event()

    def diagnostic():
        entered.set()
        assert release.wait(5)
        return (service.state(),)

    exporter._diagnostics = diagnostic
    with ThreadPoolExecutor(max_workers=2) as pool:
        scrape = pool.submit(exporter.render)
        try:
            assert entered.wait(2)
            observed = pool.submit(
                exporter.begin_attempt(model_version="1.0.0", source="user").complete, event
            )
            assert observed.result(timeout=2)
        finally:
            release.set()
        assert scrape.result(timeout=5)
    assert values(exporter, "interview_predictions_total")[0][1] == 1


def test_schema_change_during_scrape_cannot_republish_old_gauges(metric_environment, assessment):
    exporter, service = metric_environment
    service.store.append_assessment(assessment, recorded_at=datetime.now(timezone.utc).isoformat())
    original = service.store.read_metrics_assessments

    def change(schemas):
        result = original(schemas)
        exporter.set_feature_schema("1.0.0", "2.0.0")
        return result

    with patch.object(service.store, "read_metrics_assessments", side_effect=change):
        assert values(exporter, "interview_monitoring_sample_size") == []
    assert values(exporter, "interview_monitoring_sample_size") == []


def test_human_labeled_performance_and_unsupported_recall_are_not_zero_filled(
    metric_environment, assessor, bound_reference, reference_settings
):
    from src.monitoring.references import load_training_cohort

    from .reference_fixtures import assess_kwargs, fixture_events

    exporter, service = metric_environment
    cohort = load_training_cohort(reference_settings, include_human_labels=True)
    events = tuple(
        replace(event, ground_truth=truth)
        for event, truth in zip(
            fixture_events(reference_settings, source="simulation_normal"),
            cohort.human_labels,
            strict=True,
        )
        if truth == "Good"
    )
    result = assessor.assess_and_persist(
        service.store,
        bound_reference,
        events,
        **assess_kwargs(bound_reference, source="simulation_normal"),
    )
    assert values(exporter, "interview_model_accuracy")[0][1] == result.performance.accuracy
    assert values(exporter, "interview_model_macro_f1")[0][1] == result.performance.macro_f1
    exported = values(exporter, "interview_model_class_recall")
    assert len(exported) == 1
    assert exported[0][0]["quality_class"] == "Good"
    assert exported[0][1] == result.performance.per_class_recall["Good"]
    assert result.performance.per_class_recall["Poor"] is None
