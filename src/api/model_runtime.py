"""Verified model loading and publication of process-local serving snapshots."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import importlib
import importlib.util
import json
import logging
from pathlib import Path
import sys
from threading import Lock
from types import ModuleType
from typing import Any, Callable, Literal, Protocol

from src.inference.predict import BundlePredictor, local_path


class ServingPredictor(Protocol):
    """Inference surface shared by the frozen baseline and candidate adapters."""

    labels: dict[int, str]
    preprocessing: dict[str, Any]

    def predict_one(self, record: dict[str, str]) -> dict[str, Any]:
        """Predict one record without changing the serving snapshot."""


@dataclass(frozen=True)
class RuntimeSnapshot:
    """Strong reference to one serving predictor and its public metadata."""

    predictor: ServingPredictor
    model_version: str
    configuration_id: str
    supported_classes: tuple[str, ...]
    question_used_as_feature: bool
    limitations: tuple[str, ...]
    manifest_sha256: str | None = None


LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class ModelChangeEvent:
    """Metadata for one committed promotion or rollback."""

    action: Literal['promotion', 'rollback']
    previous_model_version: str | None
    model_version: str
    activated_at: str
    audit_id: str


class RuntimeState:
    """Coordinate snapshot capture, committed publication and ordered notification."""

    def __init__(self, on_model_changed: Callable[[ModelChangeEvent], None] | None = None) -> None:
        self._snapshot: RuntimeSnapshot | None = None
        self._publication_lock = Lock()
        self._management_lock = Lock()
        self._on_model_changed = on_model_changed

    def capture(self) -> RuntimeSnapshot | None:
        """Return the serving snapshot under the publication lock."""
        with self._publication_lock:
            return self._snapshot

    def set_lifespan_snapshot(self, snapshot: RuntimeSnapshot | None) -> None:
        """Set startup or shutdown state without reporting a model transition."""
        with self._management_lock, self._publication_lock:
            self._snapshot = snapshot

    def commit_and_publish(
        self,
        snapshot: RuntimeSnapshot,
        *,
        commit: Callable[[RuntimeSnapshot | None, RuntimeSnapshot], ModelChangeEvent],
    ) -> ModelChangeEvent:
        """Publish only after a synchronous governance commit returns successfully.

        The commit callable rechecks the expected version and eligibility against
        the supplied snapshots and returns the metadata of the committed audit row.
        """
        with self._management_lock:
            with self._publication_lock:
                event = commit(self._snapshot, snapshot)
                self._snapshot = snapshot
            if self._on_model_changed is not None:
                try:
                    self._on_model_changed(event)
                except Exception as error:
                    LOGGER.error(
                        'Monitoring model-change notification failed; audit_id=%s version=%s error_type=%s',
                        event.audit_id, event.model_version, type(error).__name__,
                    )
            return event


class ModelUnavailableError(RuntimeError):
    """An integrity, dependency or namespace mismatch prevents safe model loading."""


def digest(path: Path) -> str:
    """Hash a file without loading serialized objects."""
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def verified_module(name: str, path: Path, expected: str) -> ModuleType:
    """Load exact checksum-verified compatibility source without creating bytecode."""
    existing = sys.modules.get(name)
    if existing is not None:
        origin = getattr(existing, '__file__', None)
        if origin is None or digest(Path(origin)) != expected:
            raise ModelUnavailableError('Model runtime namespace collision')
        return existing
    parent_name, attribute = name.rsplit('.', 1)
    parent = importlib.import_module(parent_name)
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != expected:
        raise ModelUnavailableError('Compatibility source integrity failure')
    specification = importlib.util.spec_from_file_location(name, path)
    if specification is None:
        raise ModelUnavailableError('Compatibility source cannot be loaded')
    module = importlib.util.module_from_spec(specification)
    sys.modules[name] = module
    try:
        exec(compile(source, str(path), 'exec'), module.__dict__)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    setattr(parent, attribute, module)
    return module


def load_predictor(bundle: Path, manifest_filename: str, expected_sha256: str, expected_version: str, expected_configuration: str) -> BundlePredictor:
    """Verify the frozen trust anchor and all files before executing code/loading models."""
    bundle = bundle.resolve()
    manifest_path = local_path(bundle, manifest_filename)
    if digest(manifest_path) != expected_sha256:
        raise ModelUnavailableError('Frozen bundle manifest identity mismatch')
    manifest = json.loads(manifest_path.read_text())
    if manifest['bundle_version'] != expected_version or manifest['selected_configuration'] != expected_configuration:
        raise ModelUnavailableError('Frozen model identity mismatch')
    for relative, expected in manifest['files_sha256'].items():
        if digest(local_path(bundle, relative)) != expected:
            raise ModelUnavailableError('Frozen bundle file integrity failure')
    # Reuse the existing wrapper, and verify it is the frozen implementation too.
    wrapper = sys.modules['src.inference.predict']
    if digest(Path(wrapper.__file__)) != manifest['files_sha256']['src/inference/predict.py']:
        raise ModelUnavailableError('Inference wrapper differs from frozen bundle')
    for name in ['src.features.build_features', 'src.models.run_imbalance_experiments']:
        relative = name.replace('.', '/') + '.py'
        verified_module(name, local_path(bundle, relative), manifest['files_sha256'][relative])
    return BundlePredictor(bundle, manifest_filename)
