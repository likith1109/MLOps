"""Real SQLite tests with explicitly synthetic metadata and no model execution."""

import os
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from uuid import uuid4

import pytest

from src.monitoring import MonitoringSettings, PredictionEvent, build_vocabulary
from src.monitoring.features import FixedVocabulary
from src.monitoring.schemas import MonitoringAssessment, SimulationJob, clock_timestamp
from src.monitoring.storage import SQLiteStore, StorageConflict, StorageError

from .conftest import NOW


def row_count(store: SQLiteStore, table: str) -> int:
    """Inspect only named test-owned tables, never an application database."""
    assert table in {
        "prediction_events",
        "operational_errors",
        "simulation_jobs",
        "monitoring_assessments",
        "vocabulary_provenance",
    }
    with sqlite3.connect(store.settings.database_path) as connection:
        return connection.execute(f"SELECT count(*) FROM {table}").fetchone()[0]


def test_event_roundtrip_errors_and_restart(
    store: SQLiteStore, settings: MonitoringSettings, event: PredictionEvent
) -> None:
    """A captured inference error is one event with its actual version and null prediction."""
    store.append_prediction(event, None)
    failure = replace(
        event,
        prediction_id=str(uuid4()),
        status="error",
        predicted_quality=None,
        error_code="prediction_failed",
        model_version="2.0.0",
    )
    store.append_prediction(failure, None)
    reopened = SQLiteStore(settings)
    reopened.initialize()
    assert reopened.get_prediction(event.prediction_id) == event
    assert reopened.get_prediction(failure.prediction_id) == failure
    assert row_count(reopened, "prediction_events") == 2
    assert reopened.get_prediction("' OR 1=1; DROP TABLE prediction_events; --") is None
    with pytest.raises(ValueError):
        store.append_prediction(replace(failure, model_version=None), None)
    assert row_count(store, "prediction_events") == 2


def test_concurrent_writers_use_independent_connections(
    settings: MonitoringSettings, event: PredictionEvent
) -> None:
    """Independent service instances safely share WAL storage under concurrent writes."""
    stores = [SQLiteStore(settings), SQLiteStore(settings)]
    for store in stores:
        store.initialize()
    events = [
        replace(
            event,
            prediction_id=str(uuid4()),
            source="simulation_normal",
            batch_id="batch-fixture",
            model_version="2.0.0" if index % 2 else "1.0.0",
        )
        for index in range(48)
    ]

    def write(index: int) -> None:
        """Write a distinct synthetic event through a separate operation connection."""
        stores[index % len(stores)].append_prediction(events[index], None)
        assert (
            stores[index % len(stores)].get_prediction(events[index].prediction_id) == events[index]
        )

    with ThreadPoolExecutor(max_workers=8) as executor:
        list(executor.map(write, range(len(events))))
    assert row_count(stores[0], "prediction_events") == len(events)
    with sqlite3.connect(settings.database_path) as connection:
        assert connection.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        assert connection.execute("PRAGMA integrity_check").fetchone()[0] == "ok"


def test_duplicate_ids_and_vocabulary_binding_are_atomic(
    store: SQLiteStore,
    settings: MonitoringSettings,
    event: PredictionEvent,
    vocabulary: FixedVocabulary,
) -> None:
    """Failed inserts cannot claim a new vocabulary/version or overwrite an event."""
    store.append_prediction(event, vocabulary)
    with pytest.raises(StorageConflict):
        store.append_prediction(replace(event, model_version="2.0.0"), vocabulary)
    assert row_count(store, "vocabulary_provenance") == 1
    assert store.get_prediction(event.prediction_id) == event
    changed = build_vocabulary(
        [{"candidate_answer": "different", "reference_answer": "tokens"}],
        dataset_id="synthetic-training-fixture",
        dataset_revision="fixture-v2",
        partition="train",
    )
    reopened = SQLiteStore(settings)
    reopened.initialize()
    with pytest.raises(StorageConflict, match="vocabulary_binding_conflict"):
        reopened.append_prediction(replace(event, prediction_id=str(uuid4())), changed)
    assert row_count(store, "prediction_events") == 1
    reopened.append_prediction(
        replace(event, prediction_id=str(uuid4()), model_version="2.0.0"), changed
    )
    assert row_count(store, "vocabulary_provenance") == 2
    with sqlite3.connect(settings.database_path) as connection:
        provenance = connection.execute(
            "SELECT dataset_id,dataset_revision,partition,vocabulary_digest,token_count FROM vocabulary_provenance WHERE model_version='1.0.0'"
        ).fetchone()
    assert provenance == (
        vocabulary.dataset_id,
        vocabulary.dataset_revision,
        "train",
        vocabulary.vocabulary_digest,
        len(vocabulary.tokens),
    )


def test_writes_do_not_persist_vocabulary_tokens(
    store: SQLiteStore, event: PredictionEvent
) -> None:
    """Sensitive-looking synthetic tokens remain in memory; only their digest is stored."""
    token = "privatetokennotforpersistence"
    vocabulary = build_vocabulary(
        [{"candidate_answer": token, "reference_answer": ""}],
        dataset_id="synthetic-fixture",
        dataset_revision="fixture-v1",
        partition="train",
    )
    store.append_prediction(event, vocabulary)
    store.prune(now=NOW)
    for path in store.settings.database_path.parent.iterdir():
        if path.is_file():
            assert token.encode() not in path.read_bytes()


def test_prediction_retention_boundary_and_history_separation(
    store: SQLiteStore, event: PredictionEvent, assessment: MonitoringAssessment
) -> None:
    """Thirty-day row retention is UTC-based and never deletes historical evidence by reset."""
    older = replace(
        event, prediction_id=str(uuid4()), timestamp=clock_timestamp(NOW - timedelta(days=31))
    )
    boundary = replace(
        event, prediction_id=str(uuid4()), timestamp=clock_timestamp(NOW - timedelta(days=30))
    )
    for item in (older, boundary, event):
        store.append_prediction(item, None)
    for days in (31, 30):
        store.append_error(
            timestamp=clock_timestamp(NOW - timedelta(days=days)),
            model_version=None,
            source="user",
            kind="logging",
            code="prediction_write_failed",
        )
    store.append_assessment(assessment, recorded_at=clock_timestamp(NOW - timedelta(days=365)))
    result = store.prune(now=NOW)
    assert result == {
        "prediction_events": 1,
        "operational_errors": 1,
        "simulation_jobs": 0,
        "monitoring_assessments": 0,
    }
    assert store.get_prediction(older.prediction_id) is None
    assert store.get_prediction(boundary.prediction_id) == boundary
    assert store.get_prediction(event.prediction_id) == event
    assert store.get_assessment(assessment.result_id) == assessment
    assert (
        not Path(str(store.settings.database_path) + "-wal").exists()
        or Path(str(store.settings.database_path) + "-wal").stat().st_size == 0
    )


def test_assessment_retention_is_independent(
    settings: MonitoringSettings, assessment: MonitoringAssessment
) -> None:
    """Explicit historical retention can expire an unreferenced assessment separately."""
    store = SQLiteStore(replace(settings, assessment_retention_days=365))
    store.initialize()
    store.append_assessment(assessment, recorded_at=clock_timestamp(NOW - timedelta(days=366)))
    result = store.prune(now=NOW)
    assert result["monitoring_assessments"] == 1
    assert store.get_assessment(assessment.result_id) is None


def test_job_storage_progress_restart_and_retained_assessment(
    store: SQLiteStore, settings: MonitoringSettings, assessment: MonitoringAssessment
) -> None:
    """Storage validates transitions and retains an accepted run's pinned version."""
    timestamp = clock_timestamp(NOW)
    queued = SimulationJob(
        run_id="job-fixture",
        status="queued",
        processed=0,
        total=2,
        model_version="1.0.0",
        result_id=None,
        error_code=None,
    )
    store.insert_job(
        queued, source="simulation_normal", scenario=None, seed=42, created_at=timestamp
    )
    running = replace(queued, status="running", processed=1)
    store.update_job(running, expected_status="queued", updated_at=timestamp)
    with pytest.raises(StorageConflict):
        store.update_job(running, expected_status="queued", updated_at=timestamp)
    with pytest.raises(StorageConflict):
        store.update_job(
            replace(running, processed=0), expected_status="running", updated_at=timestamp
        )
    with pytest.raises(StorageConflict):
        store.update_job(
            replace(running, model_version="2.0.0"), expected_status="running", updated_at=timestamp
        )
    store.append_assessment(assessment, recorded_at=timestamp)
    completed = replace(running, status="completed", processed=2, result_id=assessment.result_id)
    store.update_job(completed, expected_status="running", updated_at=timestamp)
    reopened = SQLiteStore(settings)
    reopened.initialize()
    assert reopened.get_job(queued.run_id) == completed
    assert reopened.get_assessment(assessment.result_id) == assessment
    assert reopened.get_job("unknown") is None
    assert reopened.get_assessment("unknown") is None
    with pytest.raises(StorageConflict):
        store.update_job(
            replace(completed, status="running"), expected_status="completed", updated_at=timestamp
        )


def test_explicit_restart_recovery_does_not_execute_jobs(store: SQLiteStore) -> None:
    """Queued/running jobs become interrupted, while their observed progress is retained."""
    timestamp = clock_timestamp(NOW)
    for run_id in ("queued-fixture", "running-fixture"):
        job = SimulationJob(
            run_id=run_id,
            status="queued",
            processed=0,
            total=2,
            model_version="1.0.0",
            result_id=None,
            error_code=None,
        )
        store.insert_job(
            job, source="simulation_drift", scenario="short_answers", seed=42, created_at=timestamp
        )
        if run_id == "running-fixture":
            store.update_job(
                replace(job, status="running", processed=1),
                expected_status="queued",
                updated_at=timestamp,
            )
    assert store.mark_interrupted_jobs(timestamp=timestamp) == 2
    assert store.get_job("running-fixture").processed == 1
    for run_id in ("queued-fixture", "running-fixture"):
        job = store.get_job(run_id)
        assert job.status == "failed"
        assert job.error_code == "interrupted"
        assert job.model_version == "1.0.0"
    assert store.mark_interrupted_jobs(timestamp=timestamp) == 0


def test_private_permissions_and_symlink_rejection(
    store: SQLiteStore, settings: MonitoringSettings, tmp_path: Path
) -> None:
    """No existing permissive files are silently chmodded or symlinks followed."""
    if os.name != "posix":
        pytest.skip("POSIX permissions")
    assert settings.database_path.stat().st_mode & 0o777 == 0o600
    assert settings.database_path.parent.stat().st_mode & 0o777 == 0o700
    settings.database_path.chmod(0o644)
    with pytest.raises(StorageError, match="unsafe_storage_permissions"):
        SQLiteStore(settings).initialize()
    assert settings.database_path.stat().st_mode & 0o777 == 0o644
    settings.database_path.chmod(0o600)
    link = tmp_path / "link.sqlite3"
    link.symlink_to(settings.database_path)
    with pytest.raises(StorageError, match="unsafe_storage_path"):
        SQLiteStore(replace(settings, database_path=link)).initialize()


def test_unknown_database_is_not_migrated(settings: MonitoringSettings) -> None:
    """A governance/unrelated DB cannot be mistaken for the monitoring DB."""
    settings.database_path.parent.mkdir(mode=0o700)
    descriptor = os.open(settings.database_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    os.close(descriptor)
    with sqlite3.connect(settings.database_path) as connection:
        connection.execute("CREATE TABLE unrelated(value TEXT)")
        connection.execute("INSERT INTO unrelated VALUES('existing-fixture')")
    before = settings.database_path.read_bytes()
    with pytest.raises(StorageError, match="unknown_database_schema"):
        SQLiteStore(settings).initialize()
    assert settings.database_path.read_bytes() == before
    with sqlite3.connect(settings.database_path) as connection:
        assert connection.execute("PRAGMA journal_mode").fetchone()[0] == "delete"
        assert connection.execute("SELECT value FROM unrelated").fetchone()[0] == "existing-fixture"


def test_retention_reports_reader_pinned_wal(
    settings: MonitoringSettings, event: PredictionEvent
) -> None:
    """Logical deletion is not reported as complete physical cleanup while a reader pins WAL."""
    store = SQLiteStore(replace(settings, sqlite_busy_timeout_ms=20))
    store.initialize()
    old = replace(event, timestamp=clock_timestamp(NOW - timedelta(days=31)))
    store.append_prediction(old, None)
    with sqlite3.connect(settings.database_path, isolation_level=None) as reader:
        reader.execute("BEGIN")
        assert reader.execute("SELECT count(*) FROM prediction_events").fetchone()[0] == 1
        with pytest.raises(StorageError, match="retention_checkpoint_busy"):
            store.prune(now=NOW)
        # New readers see the committed deletion; the old snapshot still pins it.
        assert store.get_prediction(old.prediction_id) is None
        assert reader.execute("SELECT count(*) FROM prediction_events").fetchone()[0] == 1
        reader.rollback()
    assert store.prune(now=NOW)["prediction_events"] == 0


def test_unknown_storage_version_is_not_upgraded(
    store: SQLiteStore, settings: MonitoringSettings
) -> None:
    """Future/foreign DB schemas require an explicit migration, never best-effort writes."""
    with sqlite3.connect(settings.database_path) as connection:
        connection.execute("PRAGMA user_version=2")
    with pytest.raises(StorageError, match="unsupported_database_schema"):
        SQLiteStore(settings).initialize()


def test_missing_persistence_table_is_detected_before_serving(
    store: SQLiteStore, settings: MonitoringSettings
) -> None:
    """A valid application ID/version does not hide a damaged job/history schema."""
    with sqlite3.connect(settings.database_path) as connection:
        connection.execute("DROP TABLE simulation_jobs")
    with pytest.raises(StorageError, match="unsupported_database_schema"):
        SQLiteStore(settings).initialize()
