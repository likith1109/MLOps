"""Executable feature-definition examples using synthetic text, not model inference."""

from dataclasses import FrozenInstanceError

import pytest

from src.monitoring import build_vocabulary, extract_monitoring_features
from src.monitoring.features import FixedVocabulary, normalize_text


def test_unicode_normalization_and_literal_html() -> None:
    """NFKC precedes casefold; whitespace collapses without deleting markup/punctuation."""
    assert normalize_text("  Ａ\u00a0Straße\u2003K <BR/>\n ") == "a strasse k <br/>"
    features = extract_monitoring_features("Ａ\tStraße", "a strasse")
    assert features.candidate_word_count == 2
    assert features.candidate_char_count == len("a strasse")
    assert features.lexical_similarity == 1.0
    assert features.lexical_oov_ratio is None
    html = extract_monitoring_features("<BR/>!", "br")
    assert html.candidate_word_count == 1
    assert html.candidate_char_count == len("<br/>!")
    assert html.lexical_similarity == 1.0


def test_token_regex_repetitions_and_jaccard(vocabulary: FixedVocabulary) -> None:
    """Counts/OOV include repeated tokens; Jaccard discards repetitions and underscores."""
    result = extract_monitoring_features(
        "Stack_stack foreign foreign 42", "STACK queue 42", vocabulary=vocabulary
    )
    assert result.candidate_word_count == 5
    assert result.reference_word_count == 3
    assert result.candidate_char_count == len("stack_stack foreign foreign 42")
    assert result.reference_char_count == len("stack queue 42")
    assert result.lexical_similarity == pytest.approx(2 / 4)
    assert result.lexical_oov_ratio == pytest.approx(3 / 5)
    assert result.feature_schema_version == "1.0.0"


def test_codepoint_count_and_non_latin_words() -> None:
    """Combining characters normalize; emoji count as code points rather than bytes."""
    result = extract_monitoring_features("e\u0301 中文 १२ 😀", "É 中文")
    assert result.candidate_char_count == len("é 中文 १२ 😀")
    assert result.candidate_word_count == 3
    assert result.lexical_similarity == pytest.approx(2 / 3)


@pytest.mark.parametrize("text", ["", " \n\u2003", "___ !!!"])
def test_empty_token_lists_preserve_counts_and_unknown_ratios(text: str) -> None:
    """A tokenless answer is not an unknown character count or a fabricated similarity."""
    result = extract_monitoring_features(text, "")
    assert result.candidate_word_count == 0
    assert result.candidate_char_count == len(normalize_text(text))
    assert result.reference_word_count == result.reference_char_count == 0
    assert result.lexical_similarity is None
    assert result.lexical_oov_ratio is None


@pytest.mark.parametrize("invalid", [None, 42, True, [], {}, b"private"])
def test_missing_or_invalid_candidate_affects_only_dependent_features(
    invalid: object, vocabulary: FixedVocabulary
) -> None:
    """Invalid text does not become its Python string representation."""
    result = extract_monitoring_features(invalid, "A stack", vocabulary=vocabulary)
    assert result.candidate_word_count is None
    assert result.candidate_char_count is None
    assert result.lexical_similarity is None
    assert result.lexical_oov_ratio is None
    assert result.reference_word_count == 2
    assert result.reference_char_count == 7
    reversed_result = extract_monitoring_features("stack foreign", invalid, vocabulary=vocabulary)
    assert reversed_result.reference_word_count is None
    assert reversed_result.reference_char_count is None
    assert reversed_result.candidate_word_count == 2
    assert reversed_result.lexical_oov_ratio == 0.5
    assert reversed_result.lexical_similarity is None


def test_available_empty_vocabulary_differs_from_missing() -> None:
    """A fixed empty training vocabulary marks every nonempty candidate token OOV."""
    vocabulary = build_vocabulary(
        [], dataset_id="empty-fixture", dataset_revision="fixture-v1", partition="train"
    )
    assert (
        extract_monitoring_features("one one", "", vocabulary=vocabulary).lexical_oov_ratio == 1.0
    )
    assert extract_monitoring_features("one one", "").lexical_oov_ratio is None


def test_vocabulary_provenance_and_digest_are_order_independent() -> None:
    """Token unions use both training columns and never learn from incoming answers."""
    rows = [
        {"candidate_answer": "Ｂ b alpha", "reference_answer": "queue"},
        {"candidate_answer": "graph", "reference_answer": "Alpha"},
    ]
    first = build_vocabulary(
        rows, dataset_id="training-fixture", dataset_revision="revision1", partition="train"
    )
    second = build_vocabulary(
        reversed(rows),
        dataset_id="training-fixture",
        dataset_revision="revision1",
        partition="train",
    )
    assert first.tokens == frozenset(("b", "alpha", "queue", "graph"))
    assert first.vocabulary_digest == second.vocabulary_digest
    assert len(first.vocabulary_digest) == 64
    assert first.provenance()["dataset_revision"] == "revision1"
    assert first.provenance()["token_count"] == 4
    assert "tokens" not in first.provenance()
    assert "alpha" not in repr(first)
    for _ in range(2):
        assert (
            extract_monitoring_features("foreign", "alpha", vocabulary=first).lexical_oov_ratio
            == 1.0
        )
    assert first.tokens == second.tokens
    with pytest.raises(FrozenInstanceError):
        first.tokens = frozenset()
    changed = build_vocabulary(
        [{"candidate_answer": "different", "reference_answer": ""}],
        dataset_id="training-fixture",
        dataset_revision="revision2",
        partition="train",
    )
    assert changed.vocabulary_digest != first.vocabulary_digest


@pytest.mark.parametrize("partition", ["test", "validation", "val", "train-test"])
def test_only_training_partition_can_define_vocabulary(partition: str) -> None:
    """No held-out vocabulary or silent split mixing is allowed."""
    with pytest.raises(ValueError):
        build_vocabulary(
            [], dataset_id="fixture", dataset_revision="revision1", partition=partition
        )


def test_incomplete_training_rows_are_not_silently_ignored() -> None:
    """Missing training fields cannot produce a misleading complete provenance manifest."""
    with pytest.raises(ValueError):
        build_vocabulary(
            [{"candidate_answer": "secret raw fixture"}],
            dataset_id="fixture",
            dataset_revision="revision1",
            partition="train",
        )


def test_support_is_counted_per_feature_not_per_complete_row() -> None:
    """A missing reference does not throw away valid candidate support."""
    from src.monitoring.features import feature_support

    rows = [
        extract_monitoring_features("stack", None),
        extract_monitoring_features(None, "queue"),
        extract_monitoring_features("", ""),
    ]
    assert feature_support(rows) == {
        "candidate_word_count": 2,
        "candidate_char_count": 2,
        "reference_word_count": 2,
        "reference_char_count": 2,
        "lexical_similarity": 0,
        "lexical_oov_ratio": 0,
    }
    assert set(feature_support([]).values()) == {0}


def test_one_empty_token_set_has_real_zero_similarity() -> None:
    """Only an empty union is unavailable; disjoint nonempty unions have actual zero."""
    assert extract_monitoring_features("", "stack").lexical_similarity == 0.0
    assert extract_monitoring_features("queue", "").lexical_similarity == 0.0
