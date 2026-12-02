"""Reference provenance, deterministic selection, privacy and integrity tests."""

import hashlib
import json
import os
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest

from src.monitoring.references import (
    ReferenceError,
    ReferenceSettings,
    bind_model_reference,
    load_reference,
    load_reference_settings,
    load_training_cohort,
    prepare_reference,
    save_reference,
)

from .reference_fixtures import (
    RUNTIME_DIGEST,
    fixture_events,
)


def test_reproducible_reference_and_full_training_vocabulary(
    reference_settings: ReferenceSettings,
) -> None:
    """All six features and all training tokens are stable, without fitting on live data."""
    first_vocab, first = prepare_reference(reference_settings)
    second_vocab, second = prepare_reference(reference_settings)
    assert first == second
    assert first.reference_id == second.reference_id
    assert first_vocab.vocabulary_digest == second_vocab.vocabulary_digest
    assert (
        first.dataset_sha256
        == hashlib.sha256(reference_settings.dataset_path.read_bytes()).hexdigest()
    )
    assert first.partition == "train" and first.feature_schema_version == "1.0.0"
    assert first.predictions is None and first.model_version is None
    assert len(first.features) == 60 and first.question_count == 30
    assert all(row.lexical_oov_ratio == 0.0 for row in first.features)
    assert all(len(row.to_dict()) == 7 for row in first.features)
    limited_vocab, limited = prepare_reference(replace(reference_settings, max_questions=3))
    assert limited.vocabulary_digest == first.vocabulary_digest
    assert limited_vocab.tokens == first_vocab.tokens
    assert len(limited.features) == 6 and limited.question_count == 3
    counts = Counter(
        row["question_id"]
        for row in load_training_cohort(replace(reference_settings, max_questions=3)).records
    )
    assert set(counts.values()) == {2}
    assert limited.reference_id != first.reference_id
    assert prepare_reference(replace(reference_settings, max_questions=3))[1] == limited


def test_artifact_roundtrip_and_privacy(
    reference_settings: ReferenceSettings, bound_reference
) -> None:
    """Private artifacts contain numeric features/categories and identities, no input text."""
    path = save_reference(bound_reference, reference_settings.reference_dir)
    encoded = path.read_bytes()
    assert (
        load_reference(path, expected_reference_id=bound_reference.reference_id) == bound_reference
    )
    assert save_reference(bound_reference, reference_settings.reference_dir) == path
    assert path.read_bytes() == encoded
    for row in load_training_cohort(reference_settings).records:
        for name in ("question", "candidate_answer", "reference_answer"):
            assert row[name].encode() not in encoded
    assert b'"tokens"' not in encoded and b'"quality_label"' not in encoded
    assert str(reference_settings.dataset_path).encode() not in encoded
    if os.name == "posix":
        assert path.stat().st_mode & 0o777 == 0o600
        assert path.parent.stat().st_mode & 0o777 == 0o700


@pytest.mark.parametrize("partition", ["test", "validation", "val"])
def test_forbidden_reference_partition(
    reference_settings: ReferenceSettings, partition: str
) -> None:
    """There is no automatic fallback to held-out reference data."""
    with pytest.raises(ReferenceError, match="must_be_train"):
        replace(reference_settings, partition=partition)


def test_source_digest_and_missing_source_are_explicit(
    reference_settings: ReferenceSettings, tmp_path: Path
) -> None:
    """Read failures never substitute data or echo paths/answers."""
    with pytest.raises(ReferenceError, match="digest_mismatch"):
        prepare_reference(replace(reference_settings, expected_sha256="0" * 64))
    with pytest.raises(ReferenceError, match="training_data_unavailable") as error:
        prepare_reference(
            replace(reference_settings, dataset_path=tmp_path / "private-missing-data")
        )
    assert "private-missing-data" not in str(error.value)


def test_configuration_matches_approved_train_identity(
    reference_settings: ReferenceSettings, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A file labelled train must still match the approved path and digest in params."""
    import yaml

    params = reference_settings.dataset_path.parent / "params.yaml"
    config = yaml.safe_load(params.read_text())
    config["phase3_monitoring"]["reference"]["dataset_path"] = "test.parquet"
    params.write_text(yaml.safe_dump(config))
    with pytest.raises(ReferenceError, match="not_approved"):
        load_reference_settings(params)
    config["phase3_monitoring"]["reference"]["dataset_path"] = "train.parquet"
    config["phase3_monitoring"]["reference"]["expected_sha256"] = "0" * 64
    params.write_text(yaml.safe_dump(config))
    with pytest.raises(ReferenceError, match="not_approved"):
        load_reference_settings(params)
    config["phase3_monitoring"]["reference"]["expected_sha256"] = reference_settings.expected_sha256
    params.write_text(yaml.safe_dump(config))
    monkeypatch.setenv("MLOPS_REFERENCE_DIR", "private-override")
    assert load_reference_settings(params).reference_dir == params.parent / "private-override"


def test_integrity_schema_and_raw_field_rejection(
    reference_settings: ReferenceSettings, bound_reference
) -> None:
    """An expected immutable identity is checked independently of artifact claims."""
    path = save_reference(bound_reference, reference_settings.reference_dir)
    payload = json.loads(path.read_text())
    payload["reference"]["features"][0]["candidate_word_count"] += 1
    path.write_text(json.dumps(payload))
    with pytest.raises(ReferenceError, match="digest_mismatch"):
        load_reference(path, expected_reference_id=bound_reference.reference_id)
    payload["reference"]["candidate_answer"] = "RAW_ANSWER_SENTINEL"
    path.write_text(json.dumps(payload))
    with pytest.raises(ReferenceError):
        load_reference(path, expected_reference_id=bound_reference.reference_id)
    with pytest.raises(ReferenceError, match="incompatible_reference_schema"):
        replace(bound_reference, feature_schema_version="2.0.0")


def test_prediction_reference_requires_runtime_cohort_outputs(
    reference_settings: ReferenceSettings,
) -> None:
    """Human training labels cannot silently stand in for model prediction distributions."""
    _, reference = prepare_reference(reference_settings)
    events = fixture_events(reference_settings)
    bound = bind_model_reference(
        reference,
        model_version="1.0.0",
        runtime_manifest_sha256=RUNTIME_DIGEST,
        prediction_events=events,
    )
    assert bound.predictions == tuple(event.predicted_quality for event in events)
    assert bound.cohort_digest == reference.cohort_digest
    assert bound.features == reference.features
    assert bound.reference_id != reference.reference_id
    with pytest.raises(ReferenceError, match="cohort_mismatch"):
        bind_model_reference(
            reference,
            model_version="1.0.0",
            runtime_manifest_sha256=RUNTIME_DIGEST,
            prediction_events=events[:-1],
        )
    with pytest.raises(ReferenceError, match="runtime_or_cohort_mismatch"):
        bind_model_reference(
            reference,
            model_version="2.0.0",
            runtime_manifest_sha256=RUNTIME_DIGEST,
            prediction_events=events,
        )
    changed = (replace(events[0], candidate_word_count=999), *events[1:])
    with pytest.raises(ReferenceError, match="runtime_or_cohort_mismatch"):
        bind_model_reference(
            reference,
            model_version="1.0.0",
            runtime_manifest_sha256=RUNTIME_DIGEST,
            prediction_events=changed,
        )
    with pytest.raises(ReferenceError, match="already_bound"):
        bind_model_reference(bound, model_version="2.0.0", runtime_manifest_sha256=RUNTIME_DIGEST)


def test_reference_selection_is_row_order_independent(
    reference_settings: ReferenceSettings,
) -> None:
    """Input ordering does not change a selected cohort, but a changed file revision is tracked."""
    import pandas as pd

    _, before = prepare_reference(replace(reference_settings, max_questions=8))
    data = pd.read_parquet(reference_settings.dataset_path)
    data.iloc[::-1].to_parquet(reference_settings.dataset_path, index=False)
    digest = hashlib.sha256(reference_settings.dataset_path.read_bytes()).hexdigest()
    _, after = prepare_reference(
        replace(
            reference_settings,
            expected_sha256=digest,
            dataset_revision="fixture-reordered",
            max_questions=8,
        )
    )
    assert before.features == after.features
    assert before.cohort_digest == after.cohort_digest
    assert before.reference_id != after.reference_id
    cohort = load_training_cohort(replace(reference_settings, expected_sha256=digest))
    with pytest.raises(TypeError):
        cohort.records[0]["candidate_answer"] = "must stay immutable"
