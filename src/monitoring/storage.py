"""Private WAL SQLite storage with bound SQL and a connection per operation.

This module performs no prediction, simulation, drift calculation or API work.
All public storage failures are sanitized; the service makes logging nonfatal.
"""

from __future__ import annotations

import json
import os
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import fields
from datetime import datetime, timedelta, timezone
from threading import Lock
from uuid import uuid4

from src.monitoring.config import MonitoringSettings
from src.monitoring.features import FixedVocabulary
from src.monitoring.schemas import (
    FEATURE_SCHEMA_VERSION,
    FeatureAssessment,
    MonitoringAssessment,
    MonitoringWindow,
    Performance,
    PredictionEvent,
    SimulationJob,
    Source,
    clock_timestamp,
    error_code,
    identifier,
    nonnegative_int,
    source_context,
    utc_timestamp,
)

_APPLICATION_ID = 0x49504D31
_STORAGE_VERSION = 1
_EVENT_COLUMNS = tuple(field.name for field in fields(PredictionEvent))
_TABLE_COLUMNS = {
    "prediction_events": _EVENT_COLUMNS,
    "operational_errors": (
        "error_id",
        "timestamp",
        "model_version",
        "source",
        "kind",
        "error_code",
    ),
    "vocabulary_provenance": (
        "model_version",
        "feature_schema_version",
        "dataset_id",
        "dataset_revision",
        "partition",
        "vocabulary_digest",
        "token_count",
    ),
    "monitoring_assessments": (
        "result_id",
        "recorded_at",
        "model_version",
        "source",
        "feature_schema_version",
        "assessment_json",
    ),
    "simulation_jobs": (
        "run_id",
        "status",
        "processed",
        "total",
        "model_version",
        "result_id",
        "error_code",
        "source",
        "scenario",
        "seed",
        "created_at",
        "updated_at",
    ),
}
_SCHEMA = """
CREATE TABLE prediction_events (
    prediction_id TEXT PRIMARY KEY NOT NULL,
    timestamp TEXT NOT NULL,
    model_version TEXT NOT NULL,
    predicted_quality TEXT,
    latency_ms REAL NOT NULL CHECK(latency_ms >= 0),
    candidate_word_count INTEGER CHECK(candidate_word_count >= 0),
    candidate_char_count INTEGER CHECK(candidate_char_count >= 0),
    reference_word_count INTEGER CHECK(reference_word_count >= 0),
    reference_char_count INTEGER CHECK(reference_char_count >= 0),
    lexical_similarity REAL CHECK(lexical_similarity BETWEEN 0 AND 1),
    lexical_oov_ratio REAL CHECK(lexical_oov_ratio BETWEEN 0 AND 1),
    feature_schema_version TEXT NOT NULL,
    source TEXT NOT NULL CHECK(source IN ('user','simulation_normal','simulation_drift')),
    scenario TEXT,
    batch_id TEXT,
    ground_truth TEXT,
    status TEXT NOT NULL CHECK(status IN ('success','error')),
    error_code TEXT,
    CHECK((status='success' AND predicted_quality IS NOT NULL AND error_code IS NULL)
       OR (status='error' AND predicted_quality IS NULL AND error_code IS NOT NULL))
);
CREATE INDEX prediction_window ON prediction_events(model_version, source, feature_schema_version, timestamp, prediction_id);
CREATE INDEX prediction_retention ON prediction_events(timestamp);
CREATE TABLE operational_errors (
    error_id TEXT PRIMARY KEY NOT NULL,
    timestamp TEXT NOT NULL,
    model_version TEXT,
    source TEXT NOT NULL CHECK(source IN ('user','simulation_normal','simulation_drift')),
    kind TEXT NOT NULL CHECK(kind IN ('prediction','logging','feature','storage')),
    error_code TEXT NOT NULL
);
CREATE INDEX error_retention ON operational_errors(timestamp);
CREATE TABLE vocabulary_provenance (
    model_version TEXT NOT NULL,
    feature_schema_version TEXT NOT NULL,
    dataset_id TEXT NOT NULL,
    dataset_revision TEXT NOT NULL,
    partition TEXT NOT NULL CHECK(partition='train'),
    vocabulary_digest TEXT NOT NULL,
    token_count INTEGER NOT NULL CHECK(token_count >= 0),
    PRIMARY KEY(model_version, feature_schema_version)
);
CREATE TABLE monitoring_assessments (
    result_id TEXT PRIMARY KEY NOT NULL,
    recorded_at TEXT NOT NULL,
    model_version TEXT,
    source TEXT NOT NULL,
    feature_schema_version TEXT NOT NULL,
    assessment_json TEXT NOT NULL
);
CREATE INDEX assessment_history ON monitoring_assessments(recorded_at, result_id);
CREATE TABLE simulation_jobs (
    run_id TEXT PRIMARY KEY NOT NULL,
    status TEXT NOT NULL CHECK(status IN ('queued','running','completed','failed')),
    processed INTEGER NOT NULL CHECK(processed >= 0),
    total INTEGER NOT NULL CHECK(total > 0 AND processed <= total),
    model_version TEXT NOT NULL,
    result_id TEXT REFERENCES monitoring_assessments(result_id),
    error_code TEXT,
    source TEXT NOT NULL CHECK(source IN ('simulation_normal','simulation_drift')),
    scenario TEXT,
    seed INTEGER NOT NULL CHECK(seed BETWEEN 0 AND 4294967295),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
"""


class StorageError(RuntimeError):
    """A sanitized operational storage category, without a path or raw exception."""

    def __init__(self, code: str = "storage_unavailable") -> None:
        """Store a machine-readable failure code only."""
        super().__init__(code)
        self.code = code


class StorageConflict(StorageError):
    """A duplicate ID, changed vocabulary binding or stale job update."""


class SQLiteStore:
    """No connection is shared across threads and no database is opened on import."""

    def __init__(self, settings: MonitoringSettings) -> None:
        """Accept explicit configuration; initialization is an owner-controlled action."""
        self.settings = settings
        self._initialized = False
        self._initialize_lock = Lock()

    def _check_private_path(self) -> None:
        """Fail closed for symlink or broadly readable storage, without chmod of existing files."""
        path = self.settings.database_path
        if path.is_symlink() or not path.is_file():
            raise StorageError("unsafe_storage_path")
        if os.name == "posix":
            for item in (path.parent, path):
                stat = item.stat()
                if stat.st_uid != os.geteuid() or stat.st_mode & 0o077:
                    raise StorageError("unsafe_storage_permissions")

    @contextmanager
    def _connection(self, *, initializing: bool = False) -> Iterator[sqlite3.Connection]:
        """Open only an existing private DB and close it on every success/failure path."""
        if not initializing and not self._initialized:
            raise StorageError("storage_not_initialized")
        connection = None
        try:
            self._check_private_path()
            connection = sqlite3.connect(
                self.settings.database_path.as_uri() + "?mode=rw",
                uri=True,
                timeout=self.settings.sqlite_busy_timeout_ms / 1000,
                isolation_level=None,
            )
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA foreign_keys=ON")
            connection.execute("PRAGMA secure_delete=ON")
            connection.execute("PRAGMA synchronous=FULL")
            yield connection
        except sqlite3.IntegrityError:
            raise StorageConflict("storage_constraint_conflict") from None
        except (OSError, sqlite3.Error):
            raise StorageError() from None
        finally:
            if connection is not None:
                connection.close()

    def initialize(self) -> None:
        """Create a private monitoring-only DB; never migrate or overwrite an unknown DB."""
        with self._initialize_lock:
            self._initialized = False
            try:
                path = self.settings.database_path
                path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
                try:
                    descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
                except FileExistsError:
                    pass
                else:
                    os.close(descriptor)
                with self._connection(initializing=True) as connection:
                    # SQLite itself serializes schema initialization across independent stores.
                    connection.execute("BEGIN IMMEDIATE")
                    version = connection.execute("PRAGMA user_version").fetchone()[0]
                    application = connection.execute("PRAGMA application_id").fetchone()[0]
                    if version == 0 and application == 0:
                        if connection.execute(
                            "SELECT name FROM sqlite_master WHERE type='table'"
                        ).fetchone():
                            raise StorageError("unknown_database_schema")
                        for statement in _SCHEMA.split(";"):
                            if statement.strip():
                                connection.execute(statement)
                        connection.execute(f"PRAGMA application_id={_APPLICATION_ID}")
                        connection.execute(f"PRAGMA user_version={_STORAGE_VERSION}")
                    elif version != _STORAGE_VERSION or application != _APPLICATION_ID:
                        raise StorageError("unsupported_database_schema")
                    self._validate_schema(connection)
                    connection.commit()
                    if connection.execute("PRAGMA journal_mode=WAL").fetchone()[0] != "wal":
                        raise StorageError("wal_unavailable")
                self._initialized = True
            except (OSError, sqlite3.Error):
                raise StorageError("storage_initialization_failed") from None

    @staticmethod
    def _validate_schema(connection: sqlite3.Connection) -> None:
        """Reject damaged or silently extended storage instead of claiming readiness."""
        tables = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            )
        }
        if tables not in (set(_TABLE_COLUMNS), {*_TABLE_COLUMNS, "monitoring_control"}):
            raise StorageError("unsupported_database_schema")
        for table, expected in _TABLE_COLUMNS.items():
            actual = tuple(row["name"] for row in connection.execute(f"PRAGMA table_info({table})"))
            if actual != expected:
                raise StorageError("unsupported_database_schema")
        if "monitoring_control" in tables:
            columns = tuple(
                row["name"] for row in connection.execute("PRAGMA table_info(monitoring_control)")
            )
            if columns != ("singleton", "schema_version", "reset_at"):
                raise StorageError("unsupported_database_schema")
            rows = connection.execute("SELECT * FROM monitoring_control").fetchall()
            if len(rows) != 1 or rows[0]["singleton"] != 1 or rows[0]["schema_version"] != 1:
                raise StorageError("unsupported_database_schema")
            if rows[0]["reset_at"] is not None:
                utc_timestamp(rows[0]["reset_at"])

    def append_prediction(self, event: PredictionEvent, vocabulary: FixedVocabulary | None) -> None:
        """Atomically bind training provenance and insert exactly one immutable event."""
        event.__post_init__()
        if event.model_version is None:
            raise ValueError("An unavailable runtime must not create a prediction row")
        if vocabulary is None and event.lexical_oov_ratio is not None:
            raise ValueError("OOV requires a fixed training vocabulary")
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            if vocabulary is not None:
                provenance = vocabulary.provenance()
                values = (event.model_version, *provenance.values())
                previous = connection.execute(
                    "SELECT dataset_id, dataset_revision, partition, vocabulary_digest, feature_schema_version, token_count "
                    "FROM vocabulary_provenance WHERE model_version=? AND feature_schema_version=?",
                    (event.model_version, event.feature_schema_version),
                ).fetchone()
                if previous is not None and tuple(previous) != tuple(provenance.values()):
                    raise StorageConflict("vocabulary_binding_conflict")
                if previous is None:
                    connection.execute(
                        "INSERT INTO vocabulary_provenance(model_version,dataset_id,dataset_revision,partition,vocabulary_digest,feature_schema_version,token_count) "
                        "VALUES(?,?,?,?,?,?,?)",
                        values,
                    )
            values = event.to_dict()
            connection.execute(
                f"INSERT INTO prediction_events({','.join(_EVENT_COLUMNS)}) VALUES({','.join('?' for _ in _EVENT_COLUMNS)})",
                tuple(values[name] for name in _EVENT_COLUMNS),
            )
            connection.commit()

    def get_prediction(self, prediction_id: str) -> PredictionEvent | None:
        """Read one event for a trusted administrative caller; no HTTP access is exposed."""
        with self._connection() as connection:
            row = connection.execute(
                "SELECT * FROM prediction_events WHERE prediction_id=?", (prediction_id,)
            ).fetchone()
        return None if row is None else PredictionEvent(**dict(row))

    def read_prediction_window(
        self,
        *,
        model_version: str,
        source: Source,
        feature_schema_version: str,
        limit: int,
        start_time: str | None = None,
        end_time: str | None = None,
    ) -> tuple[PredictionEvent, ...]:
        """Read bounded successful telemetry for one partition using a consistent SQL query.

        UTC start is inclusive and end is exclusive, as in the shared query
        convention. Results are the latest matching rows in chronological order
        with UUID tie-breaking. This exposes no HTTP route or authentication bypass.
        """
        identifier(model_version)
        source_context(source, None)
        if feature_schema_version != FEATURE_SCHEMA_VERSION:
            raise ValueError("Unsupported monitoring feature schema")
        nonnegative_int(limit)
        if limit == 0:
            raise ValueError("Monitoring window limit must be positive")
        lower = None if start_time is None else utc_timestamp(start_time)
        upper = None if end_time is None else utc_timestamp(end_time)
        if lower is not None and upper is not None and lower > upper:
            raise ValueError("Monitoring window start follows its end")
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT * FROM prediction_events WHERE model_version=? AND source=? "
                "AND feature_schema_version=? AND status='success' "
                "AND (? IS NULL OR timestamp>=?) AND (? IS NULL OR timestamp<?) "
                "ORDER BY timestamp DESC,prediction_id DESC LIMIT ?",
                (model_version, source, feature_schema_version, lower, lower, upper, upper, limit),
            ).fetchall()
        return tuple(PredictionEvent(**dict(row)) for row in reversed(rows))

    def append_error(
        self, *, timestamp: str, model_version: str | None, source: Source, kind: str, code: str
    ) -> None:
        """Persist only a sanitized error category, never exception messages or input."""
        timestamp = utc_timestamp(timestamp)
        if model_version is not None:
            identifier(model_version)
        source_context(source, None)
        if kind not in ("prediction", "logging", "feature", "storage"):
            raise ValueError("Unsupported operational error kind")
        error_code(code)
        if code is None:
            raise ValueError("An operational error category is required")
        with self._connection() as connection:
            connection.execute(
                "INSERT INTO operational_errors VALUES(?,?,?,?,?,?)",
                (str(uuid4()), timestamp, model_version, source, kind, code),
            )

    def insert_job(
        self,
        job: SimulationJob,
        *,
        source: Source,
        scenario: str | None,
        seed: int,
        created_at: str,
    ) -> None:
        """Persist an accepted job only; execution is explicitly outside this milestone."""
        job.__post_init__()
        source_context(source, scenario)
        if source == "user" or job.status != "queued":
            raise ValueError("Only queued simulation jobs may be inserted")
        if type(seed) is not int or not 0 <= seed <= 4294967295:
            raise ValueError("Invalid simulation seed")
        created_at = utc_timestamp(created_at)
        with self._connection() as connection:
            connection.execute(
                "INSERT INTO simulation_jobs VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    job.run_id,
                    job.status,
                    job.processed,
                    job.total,
                    job.model_version,
                    job.result_id,
                    job.error_code,
                    source,
                    scenario,
                    seed,
                    created_at,
                    created_at,
                ),
            )

    def get_job(self, run_id: str) -> SimulationJob | None:
        """Return only the agreed job response fields."""
        with self._connection() as connection:
            row = connection.execute(
                "SELECT run_id,status,processed,total,model_version,result_id,error_code FROM simulation_jobs WHERE run_id=?",
                (run_id,),
            ).fetchone()
        return None if row is None else SimulationJob(**dict(row))

    def update_job(self, job: SimulationJob, *, expected_status: str, updated_at: str) -> None:
        """Compare-and-update a job under a writer lock without regressing progress."""
        job.__post_init__()
        updated_at = utc_timestamp(updated_at)
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            previous = connection.execute(
                "SELECT * FROM simulation_jobs WHERE run_id=?", (job.run_id,)
            ).fetchone()
            if previous is None or previous["status"] != expected_status:
                raise StorageConflict("job_state_conflict")
            allowed = {
                "queued": ("running", "failed"),
                "running": ("running", "completed", "failed"),
            }
            if job.status not in allowed.get(expected_status, ()):
                raise StorageConflict("job_transition_conflict")
            if (
                job.model_version != previous["model_version"]
                or job.total != previous["total"]
                or job.processed < previous["processed"]
                or updated_at < previous["updated_at"]
            ):
                raise StorageConflict("job_progress_conflict")
            if job.result_id is not None:
                assessment = connection.execute(
                    "SELECT model_version,source FROM monitoring_assessments WHERE result_id=?",
                    (job.result_id,),
                ).fetchone()
                if (
                    assessment is None
                    or assessment["model_version"] != job.model_version
                    or assessment["source"] != previous["source"]
                ):
                    raise StorageConflict("job_assessment_conflict")
            connection.execute(
                "UPDATE simulation_jobs SET status=?,processed=?,result_id=?,error_code=?,updated_at=? WHERE run_id=?",
                (job.status, job.processed, job.result_id, job.error_code, updated_at, job.run_id),
            )
            connection.commit()

    def mark_interrupted_jobs(self, *, timestamp: str) -> int:
        """Explicit startup-only recovery; callers must not run this during active jobs."""
        timestamp = utc_timestamp(timestamp)
        with self._connection() as connection:
            cursor = connection.execute(
                "UPDATE simulation_jobs SET status='failed',error_code='interrupted',updated_at=? WHERE status IN ('queued','running')",
                (timestamp,),
            )
            return cursor.rowcount

    def append_assessment(self, assessment: MonitoringAssessment, *, recorded_at: str) -> None:
        """Persist typed aggregate evidence; never accept arbitrary JSON or calculate scores."""
        assessment.__post_init__()
        recorded_at = utc_timestamp(recorded_at)
        payload = json.dumps(assessment.to_dict(), allow_nan=False, separators=(",", ":"))
        with self._connection() as connection:
            connection.execute(
                "INSERT INTO monitoring_assessments VALUES(?,?,?,?,?,?)",
                (
                    assessment.result_id,
                    recorded_at,
                    assessment.model_version,
                    assessment.source,
                    assessment.feature_schema_version,
                    payload,
                ),
            )

    def get_assessment(self, result_id: str) -> MonitoringAssessment | None:
        """Decode only the declared assessment schema, never deserialize Python objects."""
        with self._connection() as connection:
            row = connection.execute(
                "SELECT assessment_json FROM monitoring_assessments WHERE result_id=?", (result_id,)
            ).fetchone()
        if row is None:
            return None
        try:
            data = json.loads(row[0])
            data["features"] = tuple(FeatureAssessment(**item) for item in data["features"])
            data["performance"] = Performance(**data["performance"])
            data["window"] = MonitoringWindow(**data["window"])
            return MonitoringAssessment(**data)
        except (KeyError, TypeError, ValueError):
            raise StorageError("invalid_assessment_storage") from None

    def prune(self, *, now: datetime) -> dict[str, int]:
        """Apply independent UTC retention policies and truncate retired WAL pages.

        A busy checkpoint raises a sanitized error after logical deletion; a
        later retry is needed before claiming physical WAL cleanup completed.
        External row backups/exports are not created or managed by this service.
        """
        clock_timestamp(now)
        counts: dict[str, int] = {}
        policies = {
            "prediction_events": ("timestamp", self.settings.prediction_retention_days),
            "operational_errors": ("timestamp", self.settings.error_retention_days),
            "simulation_jobs": ("updated_at", self.settings.job_retention_days),
            "monitoring_assessments": ("recorded_at", self.settings.assessment_retention_days),
        }
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            for table, (column, days) in policies.items():
                counts[table] = 0
                if days is None:
                    continue
                cutoff = clock_timestamp(now.astimezone(timezone.utc) - timedelta(days=days))
                extra = (
                    " AND status IN ('completed','failed')" if table == "simulation_jobs" else ""
                )
                if table == "monitoring_assessments":
                    extra = " AND result_id NOT IN (SELECT result_id FROM simulation_jobs WHERE result_id IS NOT NULL)"
                counts[table] = connection.execute(
                    f"DELETE FROM {table} WHERE {column} < ?{extra}", (cutoff,)
                ).rowcount
            connection.commit()
            if connection.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0] != 0:
                raise StorageError("retention_checkpoint_busy")
        return counts

    def initialize_simulation_storage(self) -> None:
        """Add the versioned Stage 1 control extension without changing core v1 rows."""
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(
                "CREATE TABLE IF NOT EXISTS monitoring_control ("
                "singleton INTEGER PRIMARY KEY CHECK(singleton=1),"
                "schema_version INTEGER NOT NULL CHECK(schema_version=1), reset_at TEXT)"
            )
            connection.execute("INSERT OR IGNORE INTO monitoring_control VALUES(1,1,NULL)")
            self._validate_schema(connection)
            connection.commit()

    def reserve_job(
        self,
        job: SimulationJob,
        *,
        source: Source,
        scenario: str | None,
        seed: int,
        created_at: str,
        capacity: int,
    ) -> None:
        """Serialize admission with reset and enforce capacity across connections."""
        job.__post_init__()
        source_context(source, scenario)
        if source == "user" or job.status != "queued" or type(capacity) is not int or capacity < 1:
            raise ValueError("Invalid simulation admission")
        if type(seed) is not int or not 0 <= seed <= 4294967295:
            raise ValueError("Invalid seed")
        created_at = utc_timestamp(created_at)
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            active = connection.execute(
                "SELECT COUNT(*) FROM simulation_jobs WHERE status IN ('queued','running')"
            ).fetchone()[0]
            if active >= capacity:
                raise StorageConflict("job_capacity_exceeded")
            connection.execute(
                "INSERT INTO simulation_jobs VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                (*job.to_dict().values(), source, scenario, seed, created_at, created_at),
            )
            connection.commit()

    def reset_simulation_window(self, *, timestamp: str) -> str:
        """Advance both simulation boundaries atomically; retain every evidence row."""
        timestamp = utc_timestamp(timestamp)
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            if connection.execute(
                "SELECT 1 FROM simulation_jobs WHERE status IN ('queued','running') LIMIT 1"
            ).fetchone():
                raise StorageConflict("simulation_busy")
            previous = connection.execute(
                "SELECT reset_at FROM monitoring_control WHERE singleton=1"
            ).fetchone()[0]
            if previous is not None and timestamp < previous:
                raise StorageConflict("state_conflict")
            connection.execute("UPDATE monitoring_control SET reset_at=?", (timestamp,))
            connection.commit()
        return timestamp

    def simulation_reset_at(self) -> str | None:
        """Return the durable lower bound; user windows never use it."""
        with self._connection() as connection:
            return connection.execute("SELECT reset_at FROM monitoring_control").fetchone()[0]

    def read_batch_events(
        self,
        *,
        batch_id: str,
        model_version: str,
        source: Source,
    ) -> tuple[PredictionEvent, ...]:
        """Read authoritative logged metadata for one private server-generated batch."""
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT * FROM prediction_events WHERE batch_id=? AND model_version=? AND source=? "
                "ORDER BY timestamp,prediction_id",
                (batch_id, model_version, source),
            ).fetchall()
        return tuple(PredictionEvent(**dict(row)) for row in rows)

    def list_predictions(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
        model_version: str | None = None,
        predicted_quality: str | None = None,
        source: str | None = None,
        start_time: str | None = None,
        end_time: str | None = None,
    ) -> dict:
        """Page metadata with a consistent count and exact, bound filters."""
        conditions, values = [], []
        for column, value, operator in (
            ("model_version", model_version, "="),
            ("predicted_quality", predicted_quality, "="),
            ("source", source, "="),
            ("timestamp", start_time, ">="),
            ("timestamp", end_time, "<"),
        ):
            if value is not None:
                conditions.append(f"{column}{operator}?")
                values.append(value)
        return self._page("prediction_events", conditions, values, limit, offset)

    def list_history(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
        model_version: str | None = None,
        source: str | None = None,
    ) -> dict:
        """Page complete assessments; reset intentionally does not erase history."""
        conditions, values = [], []
        for column, value in (("model_version", model_version), ("source", source)):
            if value is not None:
                conditions.append(f"{column}=?")
                values.append(value)
        return self._page("monitoring_assessments", conditions, values, limit, offset)

    def _page(self, table: str, conditions: list, values: list, limit: int, offset: int) -> dict:
        """Use only internal SQL identifiers and validate public pagination bounds."""
        if type(limit) is not int or not 1 <= limit <= 200 or type(offset) is not int or offset < 0:
            raise ValueError("Invalid pagination")
        where = " WHERE " + " AND ".join(conditions) if conditions else ""
        order = (
            "timestamp DESC,prediction_id DESC"
            if table == "prediction_events"
            else "recorded_at DESC,result_id DESC"
        )
        with self._connection() as connection:
            connection.execute("BEGIN")
            total = connection.execute(f"SELECT COUNT(*) FROM {table}{where}", values).fetchone()[0]
            rows = (
                []
                if offset > (1 << 63) - 1
                else connection.execute(
                    f"SELECT * FROM {table}{where} ORDER BY {order} LIMIT ? OFFSET ?",
                    (*values, limit, offset),
                ).fetchall()
            )
        items = [
            PredictionEvent(**dict(row)).to_dict()
            if table == "prediction_events"
            else self._decode_assessment(row["assessment_json"]).to_dict()
            for row in rows
        ]
        return {"items": items, "total": total, "limit": limit, "offset": offset}

    @staticmethod
    def _decode_assessment(payload: str) -> MonitoringAssessment:
        """Validate stored aggregate JSON against the public immutable schema."""
        try:
            data = json.loads(payload)
            data["features"] = tuple(FeatureAssessment(**item) for item in data["features"])
            data["performance"] = Performance(**data["performance"])
            data["window"] = MonitoringWindow(**data["window"])
            return MonitoringAssessment(**data)
        except (KeyError, TypeError, ValueError):
            raise StorageError("invalid_assessment_storage") from None

    def latest_assessment(
        self,
        *,
        model_version: str,
        source: Source,
        feature_schema_version: str,
        since: str | None = None,
    ) -> MonitoringAssessment | None:
        """Find the newest compatible assessment inside the current reset epoch."""
        with self._connection() as connection:
            row = connection.execute(
                "SELECT assessment_json FROM monitoring_assessments WHERE model_version=? "
                "AND source=? AND feature_schema_version=? AND (? IS NULL OR recorded_at>=?) "
                "ORDER BY recorded_at DESC,result_id DESC LIMIT 1",
                (model_version, source, feature_schema_version, since, since),
            ).fetchone()
        return None if row is None else self._decode_assessment(row[0])

    def read_metrics_assessments(
        self,
        active_schemas: dict[str, str],
    ) -> tuple[MonitoringAssessment, ...]:
        """Read bounded latest partition gauges and reset epoch in one snapshot.

        No inference counters are rebuilt from retained rows: retention would
        make those counters decrease and rejected/unlogged attempts are absent.
        The caller supplies its finite trusted model/schema catalog.
        """
        for version, schema in active_schemas.items():
            identifier(version)
            identifier(schema)
        with self._connection() as connection:
            connection.execute("BEGIN")
            control = connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='monitoring_control'"
            ).fetchone()
            boundary = (
                None
                if control is None
                else connection.execute(
                    "SELECT reset_at FROM monitoring_control WHERE singleton=1"
                ).fetchone()[0]
            )
            results = []
            for version, schema in active_schemas.items():
                for source in ("user", "simulation_normal", "simulation_drift"):
                    lower = None if source == "user" else boundary
                    row = connection.execute(
                        "SELECT assessment_json FROM monitoring_assessments WHERE model_version=? "
                        "AND source=? AND feature_schema_version=? AND (? IS NULL OR recorded_at>=?) "
                        "ORDER BY recorded_at DESC,result_id DESC LIMIT 1",
                        (version, source, schema, lower, lower),
                    ).fetchone()
                    if row is not None:
                        results.append(self._decode_assessment(row[0]))
        return tuple(results)
