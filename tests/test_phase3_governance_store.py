"""Exercise atomic state changes independently of production model approval."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
import sqlite3

import pytest

from src.governance.store import ActiveState, AuditRecord, GovernanceStore, StateConflict


def test_audit_failure_rolls_back_active_state(tmp_path: Path) -> None:
    """Duplicate audit IDs cannot leave a state-only update behind."""
    path = tmp_path / 'governance.sqlite3'
    store = GovernanceStore(path, timeout_seconds=1)
    store.initialize()
    assert store.active() is None
    timestamp = '2026-12-01T00:00:00Z'
    state = ActiveState('fixture-candidate', 'fixture-b0', timestamp, 'not_configured')
    event = AuditRecord(
        'fixture-id', timestamp, 'promotion', 'fixture-operator', 'fixture-b0',
        'fixture-candidate', 'fixture-candidate', 'fixture reason', 'success', None, 'not_configured',
    )
    store.commit_transition(expected=None, state=state, event=event)
    restart = GovernanceStore(path, timeout_seconds=1)
    assert restart.active() == state
    rollback = replace(state, model_version='fixture-b0', previous_model_version='fixture-candidate')
    rollback_event = replace(
        event, action='rollback', previous_model_version='fixture-candidate',
        requested_model_version='fixture-b0', resulting_model_version='fixture-b0',
    )
    with pytest.raises(sqlite3.IntegrityError):
        store.commit_transition(expected=state, state=rollback, event=rollback_event)
    assert restart.active() == state
    assert store.audit_page(limit=10, offset=0, model_version='fixture-b0') == ([event], 1)
    with pytest.raises(StateConflict):
        store.commit_transition(expected=None, state=rollback, event=replace(rollback_event, audit_id='rollback-id'))
    assert restart.active() == state


def test_competing_transitions_allow_one_commit(tmp_path: Path) -> None:
    """Two writers using the same initial state cannot both activate."""
    store = GovernanceStore(tmp_path / 'governance.sqlite3', timeout_seconds=1)
    store.initialize()
    timestamp = '2026-12-01T00:00:00Z'

    def activate(version: str) -> bool:
        """Attempt one transaction using the same uninitialized precondition."""
        state = ActiveState(version, 'fixture-b0', timestamp, 'not_configured')
        event = AuditRecord(
            version, timestamp, 'promotion', 'fixture-operator', 'fixture-b0',
            version, version, 'fixture reason', 'success', None, 'not_configured',
        )
        try:
            store.commit_transition(expected=None, state=state, event=event)
        except StateConflict:
            return False
        return True

    with ThreadPoolExecutor(max_workers=2) as pool:
        committed = list(pool.map(activate, ('fixture-first', 'fixture-second')))
    assert sum(committed) == 1
    events, total = store.audit_page(limit=10, offset=0)
    active = store.active()
    assert active is not None and active.model_version == events[0].resulting_model_version
    assert len(events) == total == 1
