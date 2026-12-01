"""Administrative model catalog, activation, recovery and audit routes."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hmac
import json
import logging
import os
from pathlib import Path
import re
import sqlite3
from threading import Lock
from time import time
from typing import Annotated, Any, Callable, Literal
from uuid import uuid4

from fastapi import APIRouter, Header, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from src.api.model_runtime import ModelChangeEvent, RuntimeSnapshot, RuntimeState
from src.governance.registry_sync import RegistryWorker, sync_registry_alias
from src.governance.store import ActiveState, AuditRecord, GovernanceStore, RegistryIntent, RegistryStatus, StateConflict
from src.utils.phase2_common import ROOT

LOGGER = logging.getLogger(__name__)
Reason = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)]
VERSION = re.compile(r'\d+\.\d+\.\d+')


class TransitionRequest(BaseModel):
    """Strict activation precondition and administrative reason."""

    model_config = ConfigDict(extra='forbid', strict=True)
    reason: Reason
    expected_active_version: str | None


class PromoteRequest(TransitionRequest):
    """Specify a catalog version to activate."""

    model_version: str


class CatalogItem(BaseModel):
    """Public fields for one administrator-visible model release."""

    model_version: str
    configuration_id: str
    algorithm: str
    registry_artifact: str | None
    approval_status: Literal['candidate', 'approved', 'rejected']
    available_locally: bool
    is_active: bool


class ModelsResponse(BaseModel):
    """Reviewed release catalog."""

    models: list[CatalogItem]


class ActiveResponse(BaseModel):
    """Serving identity and durable target status."""

    model_version: str | None
    configuration_id: str | None
    previous_model_version: str | None
    persisted_target_version: str | None
    activated_at: str | None
    model_ready: bool
    registry_sync_status: RegistryStatus


class TransitionResponse(BaseModel):
    """Committed local transition receipt."""

    status: Literal['success']
    previous_model_version: str | None
    active_model_version: str
    audit_id: str
    registry_sync_status: RegistryStatus


Rate = Annotated[float, Field(ge=0, le=1)]
Count = Annotated[int, Field(ge=0)]
ConfusionRow = Annotated[list[Count], Field(min_length=4, max_length=4)]


class ClassMetrics(BaseModel):
    """Per-class evaluation evidence in canonical class order."""

    quality_class: Literal['Poor', 'Needs Improvement', 'Good', 'Excellent']
    precision: Rate | None
    recall: Rate | None
    f1: Rate | None
    support: Count | None


class EvaluationItem(BaseModel):
    """Evaluation of a model on one identified partition."""

    model_version: str
    evaluation_split: str
    dataset_split_id: str
    accuracy: Rate | None
    macro_f1: Rate | None
    weighted_f1: Rate | None
    balanced_accuracy: Rate | None
    per_class_metrics: Annotated[list[ClassMetrics], Field(min_length=4, max_length=4)] | None
    confusion_matrix: Annotated[list[ConfusionRow], Field(min_length=4, max_length=4)] | None
    wandb_run_url: str | None


class EvaluationResponse(BaseModel):
    """Stored evaluation summaries."""

    items: list[EvaluationItem]


class AuditResponse(BaseModel):
    """Paginated, sanitized governance evidence."""

    items: list[AuditRecord]
    total: Count
    limit: Count
    offset: Count


@dataclass(frozen=True)
class CatalogEntry:
    """One reviewed version and its expected local integrity anchor."""

    model_version: str
    configuration_id: str
    algorithm: str
    registry_artifact: str | None
    approval_status: Literal['candidate', 'approved', 'rejected']
    path: Path
    digest: str
    items: list[dict[str, Any]]


def fault(status: int, code: str, message: str) -> HTTPException:
    """Return the agreed operations error envelope."""
    return HTTPException(status, {'code': code, 'message': message})


class ModelManagement:
    """Bind trusted releases and SQLite transitions to the shared runtime."""

    def __init__(self, params: dict[str, Any], runtime: RuntimeState, fallback: CatalogEntry,
                 load: Callable[[CatalogEntry], RuntimeSnapshot], *, demo_catalog: Path | None = None) -> None:
        self.config = params['phase3_governance']
        self.runtime = runtime
        self.fallback = fallback
        self.load = load
        production = ROOT / os.environ.get('MLOPS_GOVERNANCE_DB', self.config['database'])
        self.demo_catalog = demo_catalog
        demo_path = ROOT / self.config['demo_database']
        if (demo_path.resolve() == production.resolve()
                or (demo_path.exists() and production.exists() and demo_path.samefile(production))):
            raise ValueError('Demo and production must use separate governance databases')
        path = demo_path if demo_catalog is not None else production
        self.store = GovernanceStore(path, timeout_seconds=self.config['sqlite_timeout_seconds'])
        self.lock = Lock()
        self.entries = {fallback.model_version: fallback}
        self.actor = os.environ.get('MLOPS_ADMIN_SERVICE_ID', '')
        if demo_catalog is not None and self.actor:
            self.actor = f'demo:{self.actor}'
        self.token = os.environ.get('MLOPS_ADMIN_TOKEN', '').encode()
        self.initialized = False
        self.probe = params['phase2_api']['example_request']
        self.targets = {} if demo_catalog is not None else self.config['registry_sync_targets']

        def synchronize(intent: RegistryIntent) -> None:
            """Recheck current authorization before resuming a persisted remote intent."""
            reviewed = self.targets.get(intent.model_version)
            entry = self.entries.get(intent.model_version)
            if (reviewed is None or entry is None or entry.approval_status != 'approved'
                    or reviewed['artifact'] != intent.artifact or reviewed['digest'] != intent.digest
                    or entry.registry_artifact != intent.artifact):
                raise ValueError('Persisted intent is no longer authorized')
            sync_registry_alias(intent, base_url=params['phase2_retrieval']['base_url'],
                                timeout=self.config['registry_timeout_seconds'])

        self.registry = RegistryWorker(
            self.store, self.lock, synchronize, self.runtime_version,
            self.config['registry_retry_delays_seconds'], self.config['registry_poll_seconds'],
        )

    def runtime_version(self) -> str | None:
        """Identify the actual published runtime for Registry work."""
        active = self.runtime.capture()
        return active.model_version if active else None

    def start(self) -> None:
        """Resume only configured, production-scoped Registry work."""
        if self.targets and self.initialized:
            self.registry.start()

    def stop(self) -> None:
        """Stop optional external synchronization on shutdown."""
        self.registry.stop(self.config['registry_timeout_seconds'])

    def initialize(self) -> RuntimeSnapshot:
        """Recover the committed target, falling back to B0 only for an empty store."""
        configured = self.demo_catalog or os.environ.get('INTERVIEW_MODEL_CATALOG')
        entries = {self.fallback.model_version: self.fallback}
        if configured:
            catalog = (ROOT / configured).resolve()
            payload = json.loads(catalog.read_text(encoding='utf-8'))
            if payload['scope'] != ('demo' if self.demo_catalog else 'production'):
                raise ValueError('Catalog scope does not match this process')
            for row in payload['models']:
                version = row['model_version']
                if not VERSION.fullmatch(version) or row['approval_status'] not in {'candidate', 'approved', 'rejected'}:
                    raise ValueError('Invalid reviewed catalog entry')
                if version == self.fallback.model_version:
                    entries[version] = CatalogEntry(**{
                        **asdict(self.fallback), 'items': row['items'],
                    })
                    continue
                if version in entries or not re.fullmatch('[a-f0-9]{64}', row['digest']):
                    raise ValueError('Invalid duplicate or unpinned catalog entry')
                row['path'] = (catalog.parent / row['path']).resolve()
                entries[version] = CatalogEntry(**row)
        self.entries = entries
        self.store.initialize()
        current = self.store.active()
        self.initialized = True
        entry = self.entries.get(current.model_version) if current else self.entries[self.fallback.model_version]
        if entry is None or entry.approval_status != 'approved':
            raise ValueError('Persisted model is missing or no longer approved')
        return self.load(entry)

    def authorize(self, authorization: Annotated[str | None, Header()] = None) -> None:
        """Validate the configured service bearer credential without logging it."""
        scheme, _, value = (authorization or '').partition(' ')
        if not self.token or scheme.lower() != 'bearer' or not hmac.compare_digest(self.token, value.encode()):
            raise HTTPException(401, {'code': 'authentication_required', 'message': 'Administrator authentication required.'},
                                headers={'WWW-Authenticate': 'Bearer'})
        if not self.actor:
            raise fault(503, 'service_unavailable', 'Administrator service identity is unavailable.')

    def active(self) -> dict[str, Any]:
        """Report serving state separately from the committed recovery target."""
        with self.lock:
            snapshot = self.runtime.capture()
            try:
                state = self.store.active() if self.initialized else None
            except sqlite3.Error:
                state = None
        return {
            'model_version': snapshot.model_version if snapshot else None,
            'configuration_id': snapshot.configuration_id if snapshot else None,
            'previous_model_version': state.previous_model_version if state else None,
            'persisted_target_version': state.model_version if state else None,
            'activated_at': state.activated_at if state else None, 'model_ready': snapshot is not None,
            'registry_sync_status': state.registry_sync_status if state else 'not_configured',
        }

    def transition(self, action: Literal['promotion', 'rollback'], request: TransitionRequest,
                   target: str | None = None) -> dict[str, Any]:
        """Stage and smoke-test first, then persist and publish under the management lock."""
        with self.lock:
            snapshot = self.runtime.capture()
            serving = snapshot.model_version if snapshot else None
            event_id = str(uuid4())
            timestamp = datetime.now(timezone.utc).isoformat()
            reason = request.reason
            if self.token and self.token.decode() in reason:
                reason = '[redacted]'
            if (any(ord(character) < 32 for character in reason)
                    or re.search(r'(?i)(?:[a-z]:[\\/]|\\\\|/(?:home|users|mnt)/|bearer\s|password\s*=|token\s*=)', reason)):
                reason = '[redacted]'
            previous = serving
            try:
                if not self.initialized:
                    raise fault(503, 'service_unavailable', 'Governance storage is unavailable.')
                current = self.store.active()
                if request.expected_active_version != serving:
                    raise fault(409, 'active_version_conflict', 'Serving version differs from the expected version.')
                if action == 'rollback':
                    target = current.previous_model_version if current else None
                    if target is None:
                        raise fault(409, 'rollback_unavailable', 'There is no eligible previous version.')
                entry = self.entries.get(target or '')
                if entry is None:
                    raise fault(404 if action == 'promotion' else 409, 'not_found' if action == 'promotion' else 'rollback_unavailable',
                                'Requested model version is unavailable in the reviewed catalog.')
                if entry.approval_status != 'approved':
                    raise fault(409, 'model_not_approved', 'The requested model is not approved for activation.')
                if target == serving:
                    raise fault(409, 'state_conflict', 'Requested version is already serving.')
                try:
                    proposed = self.load(entry)
                    if proposed.predictor.predict_one(self.probe)['quality_label'] not in proposed.supported_classes:
                        raise ValueError('Smoke prediction class is invalid')
                except Exception:
                    raise fault(503, 'service_unavailable', 'The reviewed model bundle is unavailable or invalid.') from None
                remote = self.targets.get(entry.model_version)
                intent = None
                if remote and entry.registry_artifact == remote['artifact']:
                    intent = RegistryIntent(event_id, entry.model_version, remote['artifact'], remote['digest'],
                                            'production', 0, time())
                state = ActiveState(entry.model_version, previous, timestamp, 'pending' if intent else 'not_configured')
                event = AuditRecord(event_id, timestamp, action, self.actor, previous, target,
                                    state.model_version, reason, 'success', None, state.registry_sync_status)

                def commit(old: RuntimeSnapshot | None, new: RuntimeSnapshot) -> ModelChangeEvent:
                    """Commit before allowing the runtime to notify monitoring."""
                    if old is not snapshot or new is not proposed:
                        raise StateConflict('Runtime changed while staging')
                    self.store.commit_transition(expected=current, state=state, event=event, intent=intent)
                    return ModelChangeEvent(action, previous, new.model_version, timestamp, event_id)

                self.runtime.commit_and_publish(proposed, commit=commit)
                return {'status': 'success', 'previous_model_version': previous,
                        'active_model_version': state.model_version, 'audit_id': event_id,
                        'registry_sync_status': state.registry_sync_status}
            except (HTTPException, sqlite3.Error, StateConflict) as exc:
                error = exc if isinstance(exc, HTTPException) else (
                    fault(409, 'active_version_conflict', 'Committed active state changed.') if isinstance(exc, StateConflict)
                    else fault(503, 'service_unavailable', 'Governance storage operation failed.')
                )
                if self.initialized:
                    try:
                        self.store.append_audit(AuditRecord(
                            event_id, timestamp, action, self.actor, previous,
                            target if target and VERSION.fullmatch(target) else None,
                            serving, reason, 'failure', error.detail['code'], 'not_configured',
                        ))
                    except sqlite3.Error as failure:
                        LOGGER.error('Could not write failure audit event (%s)', type(failure).__name__)
                raise error from None

    def router(self) -> APIRouter:
        """Expose the agreed model management schemas under service authorization."""
        from fastapi import Depends

        router = APIRouter(dependencies=[Depends(self.authorize)])

        @router.get('/models', response_model=ModelsResponse)
        def models() -> dict[str, Any]:
            snapshot = self.runtime.capture()
            items = []
            for entry in sorted(self.entries.values(), key=lambda value: tuple(map(int, value.model_version.split('.')))):
                items.append({
                    'model_version': entry.model_version, 'configuration_id': entry.configuration_id,
                    'algorithm': entry.algorithm, 'registry_artifact': entry.registry_artifact,
                    'approval_status': entry.approval_status, 'available_locally': entry.path.is_dir(),
                    'is_active': snapshot is not None and snapshot.model_version == entry.model_version,
                })
            return {'models': items}

        router.add_api_route('/models/active', self.active, methods=['GET'], response_model=ActiveResponse)

        @router.get('/models/evaluation', response_model=EvaluationResponse)
        def evaluation(model_version: str | None = None) -> dict[str, Any]:
            if model_version is not None and model_version not in self.entries:
                raise fault(404, 'not_found', 'Unknown model version.')
            entries = self.entries.values() if model_version is None else [self.entries[model_version]]
            return {'items': [item for entry in entries for item in entry.items]}

        @router.post('/models/promote', response_model=TransitionResponse)
        def promote(request: PromoteRequest) -> dict[str, Any]:
            return self.transition('promotion', request, request.model_version)

        @router.post('/models/rollback', response_model=TransitionResponse)
        def rollback(request: TransitionRequest) -> dict[str, Any]:
            return self.transition('rollback', request)

        @router.get('/governance/audit', response_model=AuditResponse)
        def audit(limit: int = Query(self.config['audit_default_limit'], ge=1, le=self.config['audit_max_limit']),
                  offset: int = Query(0, ge=0), model_version: str | None = None,
                  action: Literal['approval', 'promotion', 'rollback', 'rejection'] | None = None) -> dict[str, Any]:
            try:
                if not self.initialized:
                    raise sqlite3.OperationalError()
                events, total = self.store.audit_page(limit=limit, offset=offset, model_version=model_version, action=action)
            except sqlite3.Error:
                raise fault(503, 'service_unavailable', 'Governance audit storage is unavailable.') from None
            return {'items': [asdict(event) for event in events], 'total': total, 'limit': limit, 'offset': offset}

        return router
