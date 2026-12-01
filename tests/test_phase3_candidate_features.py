"""Fixture-only checks for deterministic, fold-fitted candidate features."""
from __future__ import annotations

from typing import Any

import numpy as np

from src.models.phase3.semantic_features import CandidateFeatures, Recipe, semantic_blocks
from src.utils.phase2_common import load_params


class FixtureEncoder:
    """Two-dimensional normalized vectors to expose deterministic alignment."""

    def encode(self, sentences: list[str], **kwargs: Any) -> np.ndarray:
        """Return fixture vectors independent of ordering and other inputs."""
        vector = {'stack': [1., 0.], 'queue': [0., 1.]}
        return np.asarray([vector.get(text, [.6, .8]) for text in sentences], dtype=np.float32)


def test_semantic_missing_concept_and_question_control() -> None:
    """A missing concept is exposed by coverage even for a related full answer."""
    cfg = load_params()['phase3_training']
    records = [{'question': 'queue', 'reference_answer': 'stack; queue', 'candidate_answer': 'stack'}]
    features = semantic_blocks(records, FixtureEncoder(), cfg, use_question=True)
    assert features['concept_coverage'][0, 2] == .5
    assert features['concept_coverage'][0, 3] == .5
    assert features['question_relevance'][0, 0] == 0
    no_question = semantic_blocks(records, FixtureEncoder(), cfg, use_question=False)
    assert 'question_relevance' not in no_question
    np.testing.assert_array_equal(no_question['concept_coverage'], features['concept_coverage'])


def test_fold_vocabulary_and_train_serve_parity() -> None:
    """Held-out terms stay outside TF-IDF and single-row transforms match batch."""
    cfg = load_params()['phase3_training']
    train = [{'question': 'stack', 'reference_answer': 'stack', 'candidate_answer': 'stack'}]
    validation = [
        {'question': 'queue', 'reference_answer': 'queue', 'candidate_answer': 'queue'},
        {'question': 'stack', 'reference_answer': 'stack', 'candidate_answer': 'stack'},
    ]
    encoder = FixtureEncoder()
    recipe = Recipe('fixture', 'logistic', encoder='minilm')
    pipeline = CandidateFeatures(recipe, cfg).fit(train, semantic_blocks(train, encoder, cfg, use_question=False))
    assert pipeline.tfidf is not None and 'queue' not in pipeline.tfidf.vocabulary_
    batch = pipeline.transform(validation, semantic_blocks(validation, encoder, cfg, use_question=False))
    single = pipeline.transform(validation[:1], semantic_blocks(validation[:1], encoder, cfg, use_question=False))
    np.testing.assert_allclose(batch[:1].toarray(), single.toarray())
