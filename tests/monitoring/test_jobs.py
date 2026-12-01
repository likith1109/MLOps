"""Durable jobs, ownership, isolation, actual Evidently and explicit executor failures."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from uuid import uuid4

import pytest

from src.monitoring.jobs import JobManager, MonitoringError
from src.monitoring.schemas import SimulationJob
from src.monitoring.storage import SQLiteStore, StorageConflict

from .stage1_fixtures import switch_runtime, wait_job


def test_real_normal_and_shifted_features(job_environment):
    manager, executor, _ = job_environment
    normal = wait_job(manager, manager.submit(batch_size=100, seed=42)["run_id"])
    shifted = wait_job(
        manager, manager.submit(batch_size=100, seed=42, scenario="unrelated_answers")["run_id"]
    )
    assert normal.status == shifted.status == "completed"
    baseline = manager.store.get_assessment(normal.result_id)
    drift = manager.store.get_assessment(shifted.result_id)
    assert baseline.data_drift_status == "no_drift"
    assert drift.data_drift_status == "drift_detected"
    assert baseline.sample_size == drift.sample_size == 100
    assert drift.performance.labeled_sample_count == 0
    assert baseline.performance.labeled_sample_count == 100
    assert all(result.statistical_method == "ks" for result in drift.features)
    assert len(executor.calls) == 200
    assert manager.status()["sample_size"] == 0  # User traffic excluded.
    assert manager.status(source="simulation_normal")["data_drift_status"] == "no_drift"
    assert manager.store.list_predictions(source="user")["total"] == 0


def test_pin_snapshot_capacity_reset_and_progress(job_environment):
    manager, executor, _ = job_environment
    executor.block = True
    accepted = manager.submit(batch_size=3, seed=42)
    assert executor.entered.wait(5)
    second = manager.submit(batch_size=2, seed=43)
    with pytest.raises(StorageConflict, match="job_capacity_exceeded"):
        manager.submit(batch_size=1, seed=44)
    with pytest.raises(StorageConflict, match="simulation_busy"):
        manager.store.reset_simulation_window(timestamp=manager._timestamp())
    assert manager.store.get_job(accepted["run_id"]).processed == 0
    switch_runtime(executor)
    executor.release.set()
    assert wait_job(manager, accepted["run_id"]).processed == 3
    assert wait_job(manager, second["run_id"]).processed == 2
    assert all(runtime.identity.model_version == "1.0.0" for runtime, _, _ in executor.calls)
    assert executor.captures == 3  # Third rejected admission also captured but never executed.


@pytest.mark.parametrize(
    "failure,code,processed",
    [
        ("exception", "execution_failed", 2),
        ("logging", "prediction_logging_unavailable", 0),
        ("version", "runtime_contract_mismatch", 0),
    ],
)
def test_failed_jobs_sanitized_and_durable(job_environment, failure, code, processed):
    manager, executor, _ = job_environment
    if failure == "exception":
        executor.fail_at = 2
    executor.omit_logging = failure == "logging"
    executor.wrong_version = failure == "version"
    run = wait_job(manager, manager.submit(batch_size=5, seed=42)["run_id"])
    assert (run.status, run.error_code, run.processed) == ("failed", code, processed)
    assert b"RAW_PRIVATE" not in manager.store.settings.database_path.read_bytes()
    with manager.store._connection() as connection:
        assert connection.execute("SELECT error_code FROM operational_errors").fetchone()[0] == code
    reopened = SQLiteStore(manager.store.settings)
    reopened.initialize()
    assert reopened.get_job(run.run_id) == run


def test_insufficient_and_prediction_reference_unavailable(job_environment):
    manager, _, _ = job_environment
    tiny = wait_job(manager, manager.submit(batch_size=3, seed=42)["run_id"])
    assert tiny.status == "completed"
    assert manager.store.get_assessment(tiny.result_id).data_drift_status == "insufficient_data"
    reference = manager.reference_provider(
        manager.adapter.describe_runtime(manager.adapter.capture_runtime())
    )
    manager.reference_provider = lambda _: replace(reference, predictions=None)
    large = wait_job(manager, manager.submit(batch_size=100, seed=42)["run_id"])
    result = manager.store.get_assessment(large.result_id)
    assert large.status == "completed"
    assert result.data_drift_status == "no_drift"
    assert result.prediction_drift_status == "unavailable"


def test_missing_adapter_and_reference_fail_explicitly(job_environment):
    manager, _, _ = job_environment
    adapter = manager.adapter
    manager.adapter = None
    with pytest.raises(MonitoringError) as exc:
        manager.submit(batch_size=1, seed=42)
    assert exc.value.status == 503
    assert manager.status()["data_drift_status"] == "unavailable"
    assert manager.store.list_predictions()["total"] == 0
    manager.adapter = adapter
    manager.reference_provider = lambda _: None
    job = wait_job(manager, manager.submit(batch_size=40, seed=42)["run_id"])
    assert (job.status, job.error_code) == ("failed", "assessment_unavailable")
    assert manager.store.get_assessment(job.result_id).data_drift_status == "unavailable"


def test_restart_owner_lease_and_interrupted_recovery(job_environment):
    manager, _, _ = job_environment
    other = JobManager(
        manager.store,
        manager.settings,
        manager.cohort,
        manager.assessor,
        adapter=manager.adapter,
        reference_provider=manager.reference_provider,
    )
    queued = SimulationJob(
        run_id=str(uuid4()),
        status="queued",
        processed=0,
        total=4,
        model_version="1.0.0",
        result_id=None,
        error_code=None,
    )
    manager.store.insert_job(
        queued, source="simulation_normal", scenario=None, seed=42, created_at=manager._timestamp()
    )
    with pytest.raises(StorageConflict, match="worker_owner_conflict"):
        other.start()
    assert manager.store.get_job(queued.run_id).status == "queued"
    manager.stop()
    other.start()
    try:
        recovered = manager.store.get_job(queued.run_id)
        assert (recovered.status, recovered.error_code, recovered.processed) == (
            "failed",
            "interrupted",
            0,
        )
        assert other.store.simulation_reset_at() is None
    finally:
        other.stop()


def test_reset_survives_restart_keeps_evidence_and_user_status(job_environment):
    manager, _, _ = job_environment
    one = wait_job(manager, manager.submit(batch_size=40, seed=42)["run_id"])
    manager.assess_user_window()
    user_status = manager.status()
    before = manager.store.list_predictions()["total"]
    timestamp = manager.store.reset_simulation_window(timestamp=manager._timestamp())
    assert manager.status(source="simulation_normal")["sample_size"] == 0
    assert manager.status() == user_status
    assert manager.store.list_predictions()["total"] == before
    assert manager.store.get_assessment(one.result_id) is not None
    manager.stop()
    manager.start()
    assert manager.store.simulation_reset_at() == timestamp
    two = wait_job(manager, manager.submit(batch_size=40, seed=42)["run_id"])
    assert two.status == "completed"
    assert manager.status(source="simulation_normal")["sample_size"] == 40


def test_atomic_capacity_across_connections(job_environment):
    manager, _, _ = job_environment

    def reserve(_):
        store = SQLiteStore(manager.store.settings)
        store.initialize()
        job = SimulationJob(
            run_id=str(uuid4()),
            status="queued",
            processed=0,
            total=1,
            model_version="1.0.0",
            result_id=None,
            error_code=None,
        )
        try:
            store.reserve_job(
                job,
                source="simulation_normal",
                scenario=None,
                seed=42,
                created_at=manager._timestamp(),
                capacity=1,
            )
            return True
        except StorageConflict:
            return False

    with ThreadPoolExecutor(max_workers=8) as pool:
        assert sum(pool.map(reserve, range(8))) == 1


def test_duplicate_worker_claim_never_repeats_inference(job_environment):
    manager, executor, _ = job_environment
    run = wait_job(manager, manager.submit(batch_size=2, seed=42)["run_id"])
    runtime = executor.active
    manager._work(
        replace(run, status="queued", processed=0, result_id=None),
        runtime,
        runtime.identity,
        manager.reference_provider(runtime.identity),
        "simulation_normal",
        None,
        42,
    )
    assert len(executor.calls) == 2
    assert manager.store.get_job(run.run_id) == run


def test_stopped_manager_rejects_admission(job_environment):
    manager, _, _ = job_environment
    manager.stop()
    with pytest.raises(MonitoringError) as exc:
        manager.submit(batch_size=1, seed=42)
    assert exc.value.status == 503


def test_user_window_partition_and_version_status(job_environment, event):
    manager, executor, cohort = job_environment
    for _index in range(35):
        manager.store.append_prediction(
            replace(
                event, prediction_id=str(uuid4()), timestamp=datetime.now(timezone.utc).isoformat()
            ),
            None,
        )
    result = manager.assess_user_window()
    assert result.sample_size == 35
    assert result.source == "user"
    assert manager.status()["sample_size"] == 35
    switch_runtime(executor)
    assert manager.status()["data_drift_status"] == "unavailable"
    assert manager.status(model_version="1.0.0")["sample_size"] == 35
    with pytest.raises(MonitoringError) as exc:
        manager.status(model_version="unknown")
    assert exc.value.status == 404


def test_running_recovery_preserves_progress(job_environment):
    manager, _, _ = job_environment
    queued = SimulationJob(
        run_id=str(uuid4()),
        status="queued",
        processed=0,
        total=5,
        model_version="1.0.0",
        result_id=None,
        error_code=None,
    )
    manager.store.insert_job(
        queued,
        source="simulation_drift",
        scenario="short_answers",
        seed=42,
        created_at=manager._timestamp(),
    )
    manager.store.update_job(
        replace(queued, status="running", processed=2),
        expected_status="queued",
        updated_at=manager._timestamp(),
    )
    manager.stop()
    manager.start()
    recovered = manager.store.get_job(queued.run_id)
    assert (recovered.status, recovered.processed, recovered.error_code) == (
        "failed",
        2,
        "interrupted",
    )


def test_reset_admission_race_is_serialized(job_environment):
    from threading import Barrier

    manager, _, _ = job_environment
    barrier = Barrier(2)
    queued = SimulationJob(
        run_id=str(uuid4()),
        status="queued",
        processed=0,
        total=2,
        model_version="1.0.0",
        result_id=None,
        error_code=None,
    )
    timestamp = manager._timestamp()

    def admit():
        barrier.wait(timeout=5)
        manager.store.reserve_job(
            queued,
            source="simulation_normal",
            scenario=None,
            seed=42,
            created_at=timestamp,
            capacity=1,
        )

    def reset():
        barrier.wait(timeout=5)
        try:
            return manager.store.reset_simulation_window(timestamp=timestamp)
        except StorageConflict as exc:
            return exc.code

    with ThreadPoolExecutor(max_workers=2) as pool:
        admission = pool.submit(admit)
        resetting = pool.submit(reset)
        admission.result(timeout=5)
        outcome = resetting.result(timeout=5)
    assert manager.store.get_job(queued.run_id).status == "queued"
    assert outcome in (timestamp, "simulation_busy")
    assert manager.store.simulation_reset_at() == (timestamp if outcome == timestamp else None)


def test_unavailable_evidently_persists_actual_unavailable_assessment(job_environment, monkeypatch):
    from src.monitoring.drift import DriftUnavailable

    manager, _, _ = job_environment

    def unavailable(*args, **kwargs):
        raise DriftUnavailable("evidently_version_mismatch")

    monkeypatch.setattr("src.monitoring.drift.evidently_column_test", unavailable)
    job = wait_job(manager, manager.submit(batch_size=40, seed=42)["run_id"])
    assert (job.status, job.error_code) == ("failed", "assessment_unavailable")
    result = manager.store.get_assessment(job.result_id)
    assert result.data_drift_status == "unavailable"
    assert all(item.score is None for item in result.features)


def test_no_raw_inputs_in_any_persistent_table(job_environment):
    manager, executor, _ = job_environment
    job = wait_job(manager, manager.submit(batch_size=3, seed=42)["run_id"])
    assert job.status == "completed"
    import json

    with manager.store._connection() as connection:
        tables = [
            row[0]
            for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")
        ]
        payload = json.dumps(
            {
                table: [dict(row) for row in connection.execute(f"SELECT * FROM {table}")]
                for table in tables
            }
        )
    for _, _, request in executor.calls:
        for value in request.values():
            assert value not in payload
    assert not any(
        key in payload
        for key in (
            "candidate_answer",
            "reference_answer",
            "question_id",
            "transcript",
            "credentials",
            "user_id",
        )
    )


def test_bad_runtime_vocabulary_rejected_before_execution(job_environment):
    manager, executor, _ = job_environment
    executor.active = replace(
        executor.active, identity=replace(executor.active.identity, vocabulary_digest="0" * 64)
    )
    with pytest.raises(MonitoringError) as exc:
        manager.submit(batch_size=1, seed=42)
    assert exc.value.status == 503
    assert executor.calls == []
    assert manager.store.list_predictions()["total"] == 0


def test_retention_preserves_active_jobs_and_control_boundary(job_environment):
    manager, _, _ = job_environment
    timestamp = manager.store.reset_simulation_window(timestamp=manager._timestamp())
    queued = SimulationJob(
        run_id=str(uuid4()),
        status="queued",
        processed=0,
        total=2,
        model_version="1.0.0",
        result_id=None,
        error_code=None,
    )
    manager.store.insert_job(
        queued, source="simulation_normal", scenario=None, seed=42, created_at=timestamp
    )
    pruner = SQLiteStore(replace(manager.store.settings, job_retention_days=1))
    pruner.initialize()
    pruner.prune(now=datetime.now(timezone.utc) + timedelta(days=2))
    assert pruner.get_job(queued.run_id).status == "queued"
    assert pruner.simulation_reset_at() == timestamp


def test_simulation_windows_roll_and_reset_both_sources(job_environment):
    manager, _, _ = job_environment
    first = wait_job(manager, manager.submit(batch_size=20, seed=42)["run_id"])
    second = wait_job(manager, manager.submit(batch_size=20, seed=43)["run_id"])
    shifted = wait_job(
        manager, manager.submit(batch_size=35, seed=42, scenario="short_answers")["run_id"]
    )
    assert manager.store.get_assessment(first.result_id).sample_size == 20
    assert manager.store.get_assessment(second.result_id).sample_size == 40
    assert manager.store.get_assessment(shifted.result_id).sample_size == 35
    manager.reset()
    for source in ("simulation_normal", "simulation_drift"):
        assert manager.status(source=source)["sample_size"] == 0
        assert manager.store.list_history(source=source)["total"] > 0
    normal = wait_job(manager, manager.submit(batch_size=40, seed=42)["run_id"])
    assert manager.store.get_assessment(normal.result_id).sample_size == 40
    assert manager.status(source="simulation_drift")["sample_size"] == 0
