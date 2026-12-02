"""Model-independent monitoring features; never imports frozen model preprocessing."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

from src.monitoring.schemas import (
    FEATURE_NAMES,
    FEATURE_SCHEMA_VERSION,
    MonitoringFeatures,
    identifier,
)

_WORDS = re.compile(r"[^\W_]+", re.UNICODE)
_WHITESPACE = re.compile(r"\s+", re.UNICODE)


def normalize_text(value: str) -> str | None:
    """Apply schema 1.0.0; invalid input is unavailable and empty input stays empty."""
    if not isinstance(value, str):
        return None
    normalized = unicodedata.normalize("NFKC", value).casefold()
    return _WHITESPACE.sub(" ", normalized).strip()


def tokenize(value: str) -> list[str]:
    """Expose the schema-1.0.0 tokenizer for controlled input transformations."""
    normalized = normalize_text(value)
    return [] if normalized is None else _WORDS.findall(normalized)


@dataclass(frozen=True, slots=True)
class FixedVocabulary:
    """Immutable training-token union held in memory; only provenance is persisted."""

    dataset_id: str
    dataset_revision: str
    partition: str
    tokens: frozenset[str] = field(repr=False)
    vocabulary_digest: str = field(init=False)
    feature_schema_version: str = field(default=FEATURE_SCHEMA_VERSION, init=False)

    def __post_init__(self) -> None:
        """Bind the vocabulary to training provenance and a deterministic SHA-256."""
        identifier(self.dataset_id)
        identifier(self.dataset_revision)
        if self.partition != "train":
            raise ValueError("Monitoring vocabulary must come from the training partition")
        if type(self.tokens) is not frozenset or any(
            not isinstance(token, str)
            or normalize_text(token) != token
            or not _WORDS.fullmatch(token)
            for token in self.tokens
        ):
            raise ValueError("Expected normalized immutable vocabulary tokens")
        canonical = json.dumps(
            sorted(self.tokens), ensure_ascii=False, separators=(",", ":")
        ).encode("utf-8")
        object.__setattr__(self, "vocabulary_digest", hashlib.sha256(canonical).hexdigest())

    def provenance(self) -> dict[str, str | int]:
        """Expose an identity manifest without exporting tokens or training text."""
        return {
            "dataset_id": self.dataset_id,
            "dataset_revision": self.dataset_revision,
            "partition": self.partition,
            "vocabulary_digest": self.vocabulary_digest,
            "feature_schema_version": self.feature_schema_version,
            "token_count": len(self.tokens),
        }


def build_vocabulary(
    training_rows: Iterable[Mapping[str, object]],
    *,
    dataset_id: str,
    dataset_revision: str,
    partition: str,
) -> FixedVocabulary:
    """Union both training text columns; caller verifies the dataset revision/split.

    No file is opened, no split is changed, and no training rows or tokens are
    written to storage. Missing training text is rejected rather than silently
    creating an incomplete reference vocabulary.
    """
    if partition != "train":
        raise ValueError("Monitoring vocabulary must come from the training partition")
    tokens: set[str] = set()
    for row in training_rows:
        if not isinstance(row, Mapping):
            raise ValueError("Expected training records")
        for column in ("candidate_answer", "reference_answer"):
            text = normalize_text(row.get(column))
            if text is None:
                raise ValueError("Training vocabulary requires both text columns")
            tokens.update(_WORDS.findall(text))
    return FixedVocabulary(dataset_id, dataset_revision, partition, frozenset(tokens))


def extract_monitoring_features(
    candidate_answer: str,
    reference_answer: str,
    *,
    vocabulary: FixedVocabulary | None = None,
) -> MonitoringFeatures:
    """Compute the exact six features using an explicitly frozen training vocabulary.

    Token counts include repetitions. Jaccard uses sets. Character counts are
    normalized Unicode code points. Missing text affects only dependent fields.
    A missing vocabulary differs from an available but empty vocabulary.
    """
    candidate = normalize_text(candidate_answer)
    reference = normalize_text(reference_answer)
    candidate_tokens = None if candidate is None else _WORDS.findall(candidate)
    reference_tokens = None if reference is None else _WORDS.findall(reference)
    similarity = None
    if candidate_tokens is not None and reference_tokens is not None:
        candidate_set, reference_set = set(candidate_tokens), set(reference_tokens)
        union = candidate_set | reference_set
        if union:
            similarity = len(candidate_set & reference_set) / len(union)
    oov = None
    if candidate_tokens and vocabulary is not None:
        oov = sum(token not in vocabulary.tokens for token in candidate_tokens) / len(
            candidate_tokens
        )
    return MonitoringFeatures(
        candidate_word_count=None if candidate_tokens is None else len(candidate_tokens),
        candidate_char_count=None if candidate is None else len(candidate),
        reference_word_count=None if reference_tokens is None else len(reference_tokens),
        reference_char_count=None if reference is None else len(reference),
        lexical_similarity=similarity,
        lexical_oov_ratio=oov,
    )


def feature_support(rows: Iterable[MonitoringFeatures]) -> dict[str, int]:
    """Count nonnull support per feature without discarding partially valid rows.

    This is a support count only, not a drift decision or performance metric.
    The later detector must enforce its configured minimum independently.
    """
    support = dict.fromkeys(FEATURE_NAMES, 0)
    for row in rows:
        if type(row) is not MonitoringFeatures:
            raise ValueError("Expected typed monitoring features")
        for name in FEATURE_NAMES:
            support[name] += getattr(row, name) is not None
    return support
