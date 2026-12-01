"""Resume separately authorized Registry updates without affecting local serving."""
from __future__ import annotations

import logging
import re
from threading import Event, Lock, Thread
from time import time
from typing import Callable, Sequence

from src.governance.store import GovernanceStore, RegistryIntent

LOGGER = logging.getLogger(__name__)


class RetryableRegistryError(RuntimeError):
    """A transient Registry failure with no safe success receipt."""


def sync_registry_alias(intent: RegistryIntent, *, base_url: str, timeout: int) -> None:
    """Pin the immutable artifact, mutate only its authorized alias and verify it."""
    if not re.fullmatch(r'[^/]+/wandb-registry-[^/]+/[^/:]+:v[0-9]+', intent.artifact) or intent.alias != 'production':
        raise ValueError('Registry intent does not identify an allowed immutable target and alias')
    import wandb

    try:
        api = wandb.Api(overrides={'base_url': base_url}, timeout=timeout)
        artifact = api.artifact(intent.artifact)
        if artifact.digest != intent.digest:
            raise ValueError('Registry digest differs from the approved identity')
        if intent.alias not in artifact.aliases:
            artifact.aliases = [*artifact.aliases, intent.alias]
            artifact.save()
        api.flush()
        verified = api.artifact(intent.artifact.rsplit(':', 1)[0] + ':' + intent.alias)
        if verified.digest != intent.digest or verified.id != artifact.id or verified.version != artifact.version:
            raise RetryableRegistryError('Registry alias has not converged')
    except (TimeoutError, ConnectionError, wandb.errors.CommError) as failure:
        original = getattr(failure, 'exc', failure)
        status = getattr(getattr(original, 'response', None), 'status_code', None)
        if status in (400, 401, 403, 404):
            raise ValueError('Registry authorization or configuration rejected') from None
        raise RetryableRegistryError('Registry request is temporarily unavailable') from None


class RegistryWorker:
    """Serialize the remote alias update with lifecycle intent changes."""

    def __init__(self, store: GovernanceStore, lock: Lock, sync: Callable[[RegistryIntent], None],
                 serving: Callable[[], str | None], delays: Sequence[float], poll: float) -> None:
        self.store, self.lock, self.sync, self.serving = store, lock, sync, serving
        self.delays, self.poll = tuple(delays), poll
        self.stopped = Event()
        self.thread: Thread | None = None

    def step(self, now: float | None = None) -> None:
        """Process a due intent once and retain retry state on failure."""
        with self.lock:
            intent = self.store.registry_intent()
            now = time() if now is None else now
            if intent is None or intent.due is None or intent.due > now or self.serving() != intent.model_version:
                return
            try:
                self.sync(intent)
            except RetryableRegistryError:
                retry = now + self.delays[intent.attempts] if intent.attempts < len(self.delays) else None
                self.store.finish_registry_attempt(intent, status='failed', next_attempt=retry)
                LOGGER.warning('Registry sync failed for audit %s; retry scheduled=%s', intent.audit_id, retry is not None)
            except Exception as failure:
                self.store.finish_registry_attempt(intent, status='failed', next_attempt=None)
                LOGGER.error('Registry sync requires operator correction for audit %s (%s)', intent.audit_id, type(failure).__name__)
            else:
                self.store.finish_registry_attempt(intent, status='synced', next_attempt=None)

    def _run(self) -> None:
        """Keep SQLite/API failures isolated from serving and request handling."""
        while not self.stopped.is_set():
            try:
                self.step()
            except Exception as failure:
                LOGGER.warning('Registry worker could not inspect or update state (%s)', type(failure).__name__)
            self.stopped.wait(self.poll)

    def start(self) -> None:
        """Start the single optional production worker."""
        self.stopped.clear()
        self.thread = Thread(target=self._run, name='registry-sync', daemon=True)
        self.thread.start()

    def stop(self, timeout: float) -> None:
        """Stop polling and allow an in-flight verified update to return."""
        self.stopped.set()
        if self.thread is not None:
            self.thread.join(timeout=timeout)
