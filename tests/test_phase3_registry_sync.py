"""Exercise durable Registry retries without network writes or cloud credentials."""
from pathlib import Path
from threading import Lock
from types import SimpleNamespace
import sys

import pytest

from src.governance.registry_sync import RegistryWorker, RetryableRegistryError, sync_registry_alias
from src.governance.store import ActiveState, AuditRecord, GovernanceStore, RegistryIntent


def test_restart_retry_and_transition_audit(tmp_path: Path) -> None:
    """A failed network write leaves committed activation and resumes after restart."""
    path = tmp_path / 'governance.sqlite3'
    store = GovernanceStore(path, timeout_seconds=1)
    store.initialize()
    timestamp = '2026-12-01T00:00:00Z'
    state = ActiveState('1.0.0', '2.0.0', timestamp, 'pending')
    audit = AuditRecord('audit-id', timestamp, 'rollback', 'fixture', '2.0.0', '1.0.0', '1.0.0',
                        'Reviewed rollback', 'success', None, 'pending')
    intent = RegistryIntent('audit-id', '1.0.0', 'org/wandb-registry-model/collection:v0', 'fixture-digest',
                            'production', 0, 10)
    store.commit_transition(expected=None, state=state, event=audit, intent=intent)

    def offline(_: RegistryIntent) -> None:
        """Simulate a transient remote failure."""
        raise RetryableRegistryError('fixture offline')

    RegistryWorker(store, Lock(), offline, lambda: '1.0.0', [2, 10], 1).step(now=10)
    assert store.active().model_version == '1.0.0'
    assert store.active().registry_sync_status == 'failed'
    assert store.registry_intent().due == 12
    restored = GovernanceStore(path, timeout_seconds=1)
    seen = []
    worker = RegistryWorker(restored, Lock(), seen.append, lambda: '1.0.0', [2, 10], 1)
    worker.step(now=11)
    assert not seen
    worker.step(now=12)
    worker.step(now=13)
    assert len(seen) == 1
    assert restored.active().registry_sync_status == 'synced'
    assert restored.audit_page(limit=10, offset=0) == ([audit], 1)


def test_permanent_failure_never_retries(tmp_path: Path) -> None:
    """A permanent operator error is persisted with no future attempt."""
    store = GovernanceStore(tmp_path / 'admin.sqlite3', timeout_seconds=1)
    store.initialize()
    state = ActiveState('1.0.0', None, '2026-12-01T00:00:00Z', 'pending')
    record = AuditRecord('first', state.activated_at, 'promotion', 'fixture', None, '1.0.0', '1.0.0',
                         'Recover baseline', 'success', None, 'pending')
    intent = RegistryIntent('first', '1.0.0', 'org/wandb-registry-model/collection:v0', 'digest', 'production', 0, 1)
    store.commit_transition(expected=None, state=state, event=record, intent=intent)
    called = []

    def denied(work: RegistryIntent) -> None:
        """Represent an authorization or configuration error."""
        called.append(work)
        raise ValueError('fixture denied')

    worker = RegistryWorker(store, Lock(), denied, lambda: '1.0.0', [2], 1)
    worker.step(now=1)
    worker.step(now=100)
    assert len(called) == 1
    assert store.active().registry_sync_status == 'failed'
    assert store.registry_intent().due is None


def test_remote_adapter_checks_immutable_version_and_retrieves_alias(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify the SDK adapter checks identity before and after updating the alias."""
    intent = RegistryIntent('receipt', '1.0.0', 'org/wandb-registry-model/collection:v0', 'expected',
                            'production', 0, 1)
    observed = []
    artifact = SimpleNamespace(id='immutable-id', digest='expected', version='v0', aliases=['bundle-v1.0.0'],
                               save=lambda: observed.append('save'))

    def fetch(reference: str) -> object:
        """Return a fake Registry version and track non-mutating reads."""
        observed.append(reference)
        return artifact

    api = SimpleNamespace(artifact=fetch, flush=lambda: observed.append('flush'))
    module = SimpleNamespace(Api=lambda **_: api, errors=SimpleNamespace(CommError=OSError))
    monkeypatch.setitem(sys.modules, 'wandb', module)
    sync_registry_alias(intent, base_url='https://example.invalid', timeout=1)
    assert observed == [intent.artifact, 'save', 'flush', 'org/wandb-registry-model/collection:production']
    assert artifact.aliases == ['bundle-v1.0.0', 'production']
    observed.clear()
    artifact.digest = 'wrong'
    with pytest.raises(ValueError):
        sync_registry_alias(intent, base_url='https://example.invalid', timeout=1)
    assert observed == [intent.artifact]
