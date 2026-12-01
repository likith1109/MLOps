"""Verified training-only, deterministic reference features without raw-text artifacts."""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType

from src.monitoring.features import FixedVocabulary, build_vocabulary, extract_monitoring_features
from src.monitoring.schemas import (
    FEATURE_NAMES,
    FEATURE_SCHEMA_VERSION,
    QUALITY_CLASSES,
    MonitoringFeatures,
    PredictionEvent,
    identifier,
    nonnegative_int,
)

_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_INPUT_COLUMNS = ("question_id", "question", "reference_answer", "candidate_answer")


class ReferenceError(ValueError):
    """A sanitized reference/configuration/provenance failure; no input/path is echoed."""


def sha256_identifier(value: str) -> None:
    """Validate an immutable digest without accepting paths or free-form metadata."""
    if not isinstance(value, str) or not _SHA256.fullmatch(value):
        raise ReferenceError("invalid_sha256_identity")


def canonical_digest(value: object) -> str:
    """Hash canonical JSON; callers pass declared data rather than arbitrary artifacts."""
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
    ).hexdigest()


@dataclass(frozen=True, slots=True, kw_only=True)
class ReferenceSettings:
    """Explicit params.yaml settings; the only permitted source partition is train."""

    dataset_path: Path
    expected_sha256: str
    dataset_id: str
    dataset_revision: str
    partition: str
    reference_dir: Path
    selection_seed: int
    max_questions: int | None

    def __post_init__(self) -> None:
        """Validate the source, selection and private artifact configuration."""
        if not self.dataset_path.is_absolute() or not self.reference_dir.is_absolute():
            raise ReferenceError("reference_paths_must_be_absolute")
        sha256_identifier(self.expected_sha256)
        identifier(self.dataset_id)
        identifier(self.dataset_revision)
        if self.partition != "train":
            raise ReferenceError("reference_partition_must_be_train")
        if type(self.selection_seed) is not int or not 0 <= self.selection_seed <= 4294967295:
            raise ReferenceError("invalid_reference_seed")
        if self.max_questions is not None:
            nonnegative_int(self.max_questions)
            if self.max_questions == 0:
                raise ReferenceError("invalid_reference_question_limit")


def load_reference_settings(params_path: Path) -> ReferenceSettings:
    """Require explicit reference policy and cross-check the approved Phase 2 train source.

    No fallback to validation/test, a different file or an unpinned dataset is
    possible. Shared configuration is not modified by this component.
    """
    import yaml

    try:
        cfg = yaml.safe_load(params_path.read_text(encoding="utf-8-sig"))
        ref = cfg["phase3_monitoring"]["reference"]
        root = params_path.absolute().parent
        approved_path = (root / cfg["phase2_validation"]["train_path"]).resolve()
        configured_path = (root / ref["dataset_path"]).resolve()
        approved_sha = cfg["phase2_experiments"]["train_sha256"]
        if configured_path != approved_path or ref["expected_sha256"] != approved_sha:
            raise ReferenceError("reference_source_not_approved")
        directory = Path(os.environ.get("MLOPS_REFERENCE_DIR", ref["reference_dir"]))
        return ReferenceSettings(
            dataset_path=configured_path,
            expected_sha256=approved_sha,
            dataset_id=ref["dataset_id"],
            dataset_revision=ref["dataset_revision"],
            partition=ref["partition"],
            reference_dir=directory if directory.is_absolute() else root / directory,
            selection_seed=ref["selection_seed"],
            max_questions=ref["max_questions"],
        )
    except ReferenceError:
        raise
    except (OSError, KeyError, TypeError, ValueError, yaml.YAMLError):
        raise ReferenceError("invalid_or_missing_reference_configuration") from None


@dataclass(frozen=True, slots=True)
class TrainingCohort:
    """Ephemeral verified data for backend-only preparation/execution, never a log record."""

    settings: ReferenceSettings = field(repr=False)
    vocabulary: FixedVocabulary = field(repr=False)
    records: tuple[Mapping[str, str], ...] = field(repr=False)
    question_count: int
    cohort_digest: str
    human_labels: tuple[str, ...] = field(default=(), repr=False)


def _human_labels(rows: list[dict]) -> dict[int, str]:
    """Read existing canonical human labels; remove them before reference hashing."""
    labels = {}
    for row in rows:
        label = row.pop("quality_label")
        if type(label) is int and 0 <= label < len(QUALITY_CLASSES):
            label = QUALITY_CLASSES[label]
        if label not in QUALITY_CLASSES:
            raise ReferenceError("invalid_training_ground_truth")
        labels[id(row)] = label
    return labels


def load_training_cohort(
    settings: ReferenceSettings, *, include_human_labels: bool = False
) -> TrainingCohort:
    """Read the hash-verified train file once and select whole question groups.

    Ranking uses SHA-256(seed, question_id), not process hash/random defaults.
    Rows within a group sort by a canonical input digest. All rows of selected
    questions are kept; the vocabulary always uses the full training partition.
    The caller must not expose this ephemeral object through a UI/API or log.
    """
    try:
        data = settings.dataset_path.read_bytes()
    except OSError:
        raise ReferenceError("reference_training_data_unavailable") from None
    if hashlib.sha256(data).hexdigest() != settings.expected_sha256:
        raise ReferenceError("reference_training_digest_mismatch")
    try:
        import pandas as pd

        columns = [*_INPUT_COLUMNS, *(["quality_label"] if include_human_labels else [])]
        rows = pd.read_parquet(io.BytesIO(data), columns=columns).to_dict("records")
        labels = _human_labels(rows) if include_human_labels else {}
        if not rows or any(
            not isinstance(row[name], str) or not row[name].strip()
            for row in rows
            for name in _INPUT_COLUMNS
        ):
            raise ReferenceError("invalid_reference_training_records")
        vocabulary = build_vocabulary(
            rows,
            dataset_id=settings.dataset_id,
            dataset_revision=settings.dataset_revision,
            partition=settings.partition,
        )
        groups: dict[str, list[Mapping[str, str]]] = {}
        for row in rows:
            groups.setdefault(row["question_id"], []).append(row)
        selected = sorted(
            groups, key=lambda key: (canonical_digest([settings.selection_seed, key]), key)
        )
        if settings.max_questions is not None:
            selected = selected[: settings.max_questions]
        cohort = tuple(row for key in selected for row in sorted(groups[key], key=canonical_digest))
        return TrainingCohort(
            settings,
            vocabulary,
            tuple(MappingProxyType(dict(row)) for row in cohort),
            len(selected),
            canonical_digest(cohort),
            tuple(labels[id(row)] for row in cohort) if include_human_labels else (),
        )
    except ReferenceError:
        raise
    except Exception:
        raise ReferenceError("reference_training_read_failed") from None


@dataclass(frozen=True, slots=True, kw_only=True)
class ReferenceDistribution:
    """Immutable private numeric reference and provenance; no raw text or tokens exist."""

    dataset_id: str
    dataset_revision: str
    dataset_sha256: str
    partition: str
    selection_seed: int
    max_questions: int | None
    question_count: int
    cohort_digest: str
    vocabulary_digest: str
    vocabulary_token_count: int
    feature_schema_version: str
    features: tuple[MonitoringFeatures, ...]
    model_version: str | None = None
    runtime_manifest_sha256: str | None = None
    predictions: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        """Reject incompatible schemas, extra/raw feature fields and incomplete bindings."""
        identifier(self.dataset_id)
        identifier(self.dataset_revision)
        for digest in (self.dataset_sha256, self.cohort_digest, self.vocabulary_digest):
            sha256_identifier(digest)
        if self.partition != "train" or self.feature_schema_version != FEATURE_SCHEMA_VERSION:
            raise ReferenceError("incompatible_reference_schema_or_partition")
        if (
            type(self.features) is not tuple
            or not self.features
            or any(type(row) is not MonitoringFeatures for row in self.features)
        ):
            raise ReferenceError("invalid_reference_features")
        for row in self.features:
            row.__post_init__()
        nonnegative_int(self.question_count)
        nonnegative_int(self.vocabulary_token_count)
        if not 0 < self.question_count <= len(self.features):
            raise ReferenceError("invalid_reference_question_count")
        if type(self.selection_seed) is not int or not 0 <= self.selection_seed <= 4294967295:
            raise ReferenceError("invalid_reference_seed")
        if self.max_questions is not None:
            nonnegative_int(self.max_questions)
            if self.max_questions == 0 or self.question_count > self.max_questions:
                raise ReferenceError("invalid_reference_question_limit")
        self._validate_model_binding()

    def _validate_model_binding(self) -> None:
        """A prediction distribution always identifies its actual immutable runtime."""
        if (self.model_version is None) != (self.runtime_manifest_sha256 is None):
            raise ReferenceError("incomplete_reference_runtime_binding")
        if self.model_version is not None:
            identifier(self.model_version)
            sha256_identifier(self.runtime_manifest_sha256)
        if self.predictions is not None:
            if (
                self.model_version is None
                or type(self.predictions) is not tuple
                or len(self.predictions) != len(self.features)
            ):
                raise ReferenceError("invalid_prediction_reference_support")
            if any(label not in QUALITY_CLASSES for label in self.predictions):
                raise ReferenceError("invalid_prediction_reference_class")

    def to_dict(self) -> dict[str, object]:
        """Return only the declared artifact schema, including reproducible selection metadata."""
        return {
            "dataset_id": self.dataset_id,
            "dataset_revision": self.dataset_revision,
            "dataset_sha256": self.dataset_sha256,
            "partition": self.partition,
            "selection_seed": self.selection_seed,
            "max_questions": self.max_questions,
            "question_count": self.question_count,
            "cohort_digest": self.cohort_digest,
            "vocabulary_digest": self.vocabulary_digest,
            "vocabulary_token_count": self.vocabulary_token_count,
            "feature_schema_version": self.feature_schema_version,
            "features": [row.to_dict() for row in self.features],
            "model_version": self.model_version,
            "runtime_manifest_sha256": self.runtime_manifest_sha256,
            "predictions": None if self.predictions is None else list(self.predictions),
        }

    @property
    def reference_id(self) -> str:
        """Content identity changes on any provenance, binding or distribution change."""
        return canonical_digest(self.to_dict())


def prepare_reference(settings: ReferenceSettings) -> tuple[FixedVocabulary, ReferenceDistribution]:
    """Build the six existing schema-1.0.0 features, with no model loading or predictions."""
    cohort = load_training_cohort(settings)
    rows = tuple(
        extract_monitoring_features(
            row["candidate_answer"], row["reference_answer"], vocabulary=cohort.vocabulary
        )
        for row in cohort.records
    )
    reference = ReferenceDistribution(
        dataset_id=settings.dataset_id,
        dataset_revision=settings.dataset_revision,
        dataset_sha256=settings.expected_sha256,
        partition=settings.partition,
        selection_seed=settings.selection_seed,
        max_questions=settings.max_questions,
        question_count=cohort.question_count,
        cohort_digest=cohort.cohort_digest,
        vocabulary_digest=cohort.vocabulary.vocabulary_digest,
        vocabulary_token_count=len(cohort.vocabulary.tokens),
        feature_schema_version=FEATURE_SCHEMA_VERSION,
        features=rows,
    )
    return cohort.vocabulary, reference


def bind_model_reference(
    reference: ReferenceDistribution,
    *,
    model_version: str,
    runtime_manifest_sha256: str,
    prediction_events: Sequence[PredictionEvent] | None = None,
) -> ReferenceDistribution:
    """Bind Person 1's captured runtime and optional authoritative cohort predictions.

    This does not execute an alternative inference function. Events must be in
    the exact cohort order and match its extracted features; their predicted
    categories, never ground_truth or training labels, form the distribution.
    Person 1 verifies that the snapshot's manifest/version generated all events.
    """
    if reference.model_version is not None:
        raise ReferenceError("reference_already_bound")
    predictions = None
    if prediction_events is not None:
        events = tuple(prediction_events)
        if len(events) != len(reference.features):
            raise ReferenceError("prediction_reference_cohort_mismatch")
        for event, expected in zip(events, reference.features, strict=True):
            if type(event) is not PredictionEvent:
                raise ReferenceError("authoritative_prediction_events_required")
            event.__post_init__()
            actual = {
                name: getattr(event, name) for name in (*FEATURE_NAMES, "feature_schema_version")
            }
            if (
                event.status != "success"
                or event.model_version != model_version
                or actual != expected.to_dict()
            ):
                raise ReferenceError("prediction_reference_runtime_or_cohort_mismatch")
        predictions = tuple(event.predicted_quality for event in events)
    return replace(
        reference,
        model_version=model_version,
        runtime_manifest_sha256=runtime_manifest_sha256,
        predictions=predictions,
    )


def private_directory(directory: Path) -> None:
    """Create an owned private leaf directory without weakening an existing directory."""
    try:
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        if directory.is_symlink() or not directory.is_dir():
            raise ReferenceError("unsafe_reference_directory")
        if os.name == "posix" and (
            directory.stat().st_uid != os.geteuid() or directory.stat().st_mode & 0o777 != 0o700
        ):
            raise ReferenceError("unsafe_reference_permissions")
    except OSError:
        raise ReferenceError("reference_directory_unavailable") from None


def write_private_json(path: Path, payload: Mapping[str, object]) -> None:
    """Atomic create-only JSON with mode 0600; never overwrite an immutable artifact."""
    private_directory(path.parent)
    encoded = json.dumps(
        payload, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).encode("utf-8")
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, path)
        if os.name == "posix":
            descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
    except FileExistsError:
        raise ReferenceError("reference_artifact_already_exists") from None
    except OSError:
        raise ReferenceError("reference_artifact_write_failed") from None
    finally:
        if temporary is not None:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                raise ReferenceError("reference_temporary_cleanup_failed") from None


def save_reference(reference: ReferenceDistribution, reference_dir: Path) -> Path:
    """Save only private numeric features/categories and provenance, not raw records."""
    reference.__post_init__()
    private_directory(reference_dir)
    path = reference_dir / f"{reference.reference_id}.json"
    if path.exists() or path.is_symlink():
        if load_reference(path, expected_reference_id=reference.reference_id) != reference:
            raise ReferenceError("reference_artifact_identity_conflict")
        return path
    try:
        write_private_json(
            path, {"reference_id": reference.reference_id, "reference": reference.to_dict()}
        )
    except ReferenceError as error:
        if str(error) != "reference_artifact_already_exists":
            raise
        # Concurrent identical preparation is safe; no last-writer-wins overwrite.
        load_reference(path, expected_reference_id=reference.reference_id)
    return path


def load_reference(path: Path, *, expected_reference_id: str) -> ReferenceDistribution:
    """Load a trusted expected content identity and validate every declared artifact field."""
    sha256_identifier(expected_reference_id)
    try:
        if path.is_symlink() or not path.is_file():
            raise ReferenceError("unsafe_reference_artifact")
        if os.name == "posix" and (
            path.stat().st_uid != os.geteuid() or path.stat().st_mode & 0o077
        ):
            raise ReferenceError("unsafe_reference_permissions")
        payload = json.loads(path.read_text(encoding="utf-8"))
        if (
            set(payload) != {"reference_id", "reference"}
            or payload["reference_id"] != expected_reference_id
        ):
            raise ReferenceError("reference_artifact_identity_conflict")
        data = payload["reference"]
        data["features"] = tuple(MonitoringFeatures(**row) for row in data["features"])
        if data["predictions"] is not None:
            data["predictions"] = tuple(data["predictions"])
        reference = ReferenceDistribution(**data)
        if reference.reference_id != expected_reference_id:
            raise ReferenceError("reference_artifact_digest_mismatch")
        return reference
    except ReferenceError:
        raise
    except (OSError, KeyError, TypeError, ValueError):
        raise ReferenceError("reference_artifact_read_failed") from None
