"""SQLite persistence for the version-aware runtime's active state and audit log."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import astuple, dataclass
from pathlib import Path
import sqlite3
from typing import Iterator, Literal

RegistryStatus = Literal['not_configured', 'pending', 'synced', 'failed']


@dataclass(frozen=True)
class ActiveState:
    """Last committed local activation, independent of runtime readiness."""

    model_version: str
    previous_model_version: str | None
    activated_at: str
    registry_sync_status: RegistryStatus


@dataclass(frozen=True)
class AuditRecord:
    """A sanitized event using the shared governance API schema."""

    audit_id: str
    timestamp: str
    action: Literal['approval', 'promotion', 'rollback', 'rejection']
    actor: str
    previous_model_version: str | None
    requested_model_version: str | None
    resulting_model_version: str | None
    reason: str | None
    outcome: Literal['success', 'failure']
    error_code: str | None
    registry_sync_status: RegistryStatus


class StateConflict(RuntimeError):
    """The durable state changed since the transition was prepared."""


@dataclass(frozen=True)
class RegistryIntent:
    """An immutable remote target plus durable retry progress."""

    audit_id: str
    model_version: str
    artifact: str
    digest: str
    alias: str
    attempts: int
    due: float | None


class GovernanceStore:
    """Open independent connections and atomically commit state and evidence."""

    def __init__(self, path: Path, *, timeout_seconds: float) -> None:
        self.path = path
        self.timeout_seconds = timeout_seconds

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        """Close the connection on both successful and failed operations."""
        connection = sqlite3.connect(self.path, timeout=self.timeout_seconds)
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def initialize(self) -> None:
        """Create the schema for an initialized store while leaving state empty."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connection() as connection:
            connection.executescript("""
                CREATE TABLE IF NOT EXISTS active_state (
                    singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
                    model_version TEXT NOT NULL,
                    previous_model_version TEXT,
                    activated_at TEXT NOT NULL,
                    registry_sync_status TEXT NOT NULL
                        CHECK (registry_sync_status IN ('not_configured', 'pending', 'synced', 'failed'))
                );
                CREATE TABLE IF NOT EXISTS governance_audit (
                    audit_id TEXT PRIMARY KEY NOT NULL,
                    timestamp TEXT NOT NULL,
                    action TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    previous_model_version TEXT,
                    requested_model_version TEXT,
                    resulting_model_version TEXT,
                    reason TEXT,
                    outcome TEXT NOT NULL CHECK (outcome IN ('success', 'failure')),
                    error_code TEXT,
                    registry_sync_status TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS registry_intent (
                    singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
                    audit_id TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    artifact TEXT NOT NULL,
                    digest TEXT NOT NULL,
                    alias TEXT NOT NULL,
                    attempts INTEGER NOT NULL,
                    due REAL
                );
            """)

    @staticmethod
    def _read_active(connection: sqlite3.Connection) -> ActiveState | None:
        """Read the active row using the caller's transaction."""
        row = connection.execute("""
            SELECT model_version, previous_model_version, activated_at, registry_sync_status
            FROM active_state WHERE singleton = 1
        """).fetchone()
        return ActiveState(*row) if row else None

    def active(self) -> ActiveState | None:
        """Return committed active state, raising on an unreadable database."""
        with self._connection() as connection:
            return self._read_active(connection)

    @staticmethod
    def _insert_event(connection: sqlite3.Connection, event: AuditRecord) -> None:
        """Insert an immutable audit event using bound parameters."""
        connection.execute("""
            INSERT INTO governance_audit (
                audit_id, timestamp, action, actor, previous_model_version,
                requested_model_version, resulting_model_version, reason, outcome, error_code,
                registry_sync_status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, astuple(event))

    def commit_transition(
        self, *, expected: ActiveState | None, state: ActiveState, event: AuditRecord,
        intent: RegistryIntent | None = None,
    ) -> None:
        """Commit transition and audit together, returning only after durability."""
        if (
            event.outcome != 'success' or event.action not in ('promotion', 'rollback')
            or event.resulting_model_version != state.model_version
            or event.previous_model_version != state.previous_model_version
            or event.timestamp != state.activated_at
            or event.registry_sync_status != state.registry_sync_status
            or (intent is not None) != (state.registry_sync_status == 'pending')
            or (intent is not None and (intent.audit_id, intent.model_version) != (event.audit_id, state.model_version))
        ):
            raise ValueError('Audit event does not identify the supplied model transition')
        with self._connection() as connection:
            connection.execute('BEGIN IMMEDIATE')
            if self._read_active(connection) != expected:
                raise StateConflict('Committed active state changed')
            connection.execute("""
                INSERT INTO active_state VALUES (1, ?, ?, ?, ?)
                ON CONFLICT(singleton) DO UPDATE SET
                    model_version = excluded.model_version,
                    previous_model_version = excluded.previous_model_version,
                    activated_at = excluded.activated_at,
                    registry_sync_status = excluded.registry_sync_status
            """, astuple(state))
            self._insert_event(connection, event)
            connection.execute('DELETE FROM registry_intent WHERE singleton = 1')
            if intent is not None:
                connection.execute('INSERT INTO registry_intent VALUES (1, ?, ?, ?, ?, ?, ?, ?)', astuple(intent))

    def registry_intent(self) -> RegistryIntent | None:
        """Read the retry cursor from the same persistent database as activation."""
        with self._connection() as connection:
            row = connection.execute("""
                SELECT audit_id, model_version, artifact, digest, alias, attempts, due
                FROM registry_intent WHERE singleton = 1
            """).fetchone()
        return RegistryIntent(*row) if row else None

    def finish_registry_attempt(
        self, intent: RegistryIntent, *, status: Literal['synced', 'failed'], next_attempt: float | None,
    ) -> None:
        """Update the active status and retry cursor without rewriting the transition audit."""
        with self._connection() as connection:
            connection.execute('BEGIN IMMEDIATE')
            updated = connection.execute("""
                UPDATE registry_intent SET attempts = attempts + 1, due = ?
                WHERE singleton = 1 AND audit_id = ? AND attempts = ?
            """, (next_attempt, intent.audit_id, intent.attempts))
            if updated.rowcount != 1:
                raise StateConflict('Registry intent was superseded')
            connection.execute("""
                UPDATE active_state SET registry_sync_status = ?
                WHERE singleton = 1 AND model_version = ?
            """, (status, intent.model_version))

    def append_audit(self, event: AuditRecord) -> None:
        """Record a failed operation or review decision separately from switching."""
        if event.outcome == 'success' and event.action in ('promotion', 'rollback'):
            raise ValueError('Successful transitions must be committed with active state')
        with self._connection() as connection:
            self._insert_event(connection, event)

    def audit_page(
        self, *, limit: int, offset: int, model_version: str | None = None, action: str | None = None,
    ) -> tuple[list[AuditRecord], int]:
        """Page matching events in reverse insertion order with a consistent total."""
        filters: list[str] = []
        values: list[str | int] = []
        if model_version is not None:
            filters.append('? IN (previous_model_version, requested_model_version, resulting_model_version)')
            values.append(model_version)
        if action is not None:
            filters.append('action = ?')
            values.append(action)
        where = ' WHERE ' + ' AND '.join(filters) if filters else ''
        with self._connection() as connection:
            connection.execute('BEGIN')
            total = connection.execute('SELECT COUNT(*) FROM governance_audit' + where, values).fetchone()[0]
            rows = connection.execute(
                'SELECT * FROM governance_audit' + where + ' ORDER BY timestamp DESC, rowid DESC LIMIT ? OFFSET ?',
                [*values, limit, offset],
            ).fetchall()
        return [AuditRecord(*row) for row in rows], total
