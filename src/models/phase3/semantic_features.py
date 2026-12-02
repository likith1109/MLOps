"""Phase 3 candidate features for grouped training and local inference."""
from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Protocol

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler

from src.inference.predict import clean_record


class Encoder(Protocol):
    """Normalized local text encoder."""

    def encode(self, sentences: list[str], **kwargs: Any) -> np.ndarray:
        """Return one normalized embedding per sentence."""


@dataclass(frozen=True)
class Recipe:
    """An exact candidate classifier and feature variant."""

    name: str
    algorithm: str
    encoder: str | None = None
    lexical: bool = True
    interactions: bool = True
    question: bool = False
    weighted: bool = False


def clean_inputs(records: list[dict[str, str]], preprocessing: dict[str, Any]) -> list[dict[str, str]]:
    """Use the same raw input cleaning for candidate fitting and serving."""
    return [clean_record(record, preprocessing) for record in records]


def lexical_proxies(records: list[dict[str, str]], settings: dict[str, Any]) -> np.ndarray:
    """Calculate normalized overlap, missing-token and length-ratio proxies."""
    tokenizer = re.compile(settings['token_pattern'])
    features = []
    for record in records:
        candidate = tokenizer.findall(record['candidate_answer'].casefold())
        reference = tokenizer.findall(record['reference_answer'].casefold())
        candidate_tokens, reference_tokens = set(candidate), set(reference)
        shared = candidate_tokens & reference_tokens
        coverage = len(shared) / max(len(reference_tokens), 1)
        features.append([
            coverage, 1 - coverage, len(shared) / max(len(candidate_tokens | reference_tokens), 1),
            len(candidate), len(reference), len(candidate) / max(len(reference), 1),
        ])
    return np.asarray(features, dtype=np.float32)


def semantic_blocks(
    records: list[dict[str, str]], encoder: Encoder, settings: dict[str, Any], *, use_question: bool,
) -> dict[str, np.ndarray]:
    """Encode unique strings once and derive semantic interaction proxies."""
    boundary = re.compile(settings['concept_separator'])
    pairs = []
    texts: dict[str, int] = {}
    for record in records:
        reference, candidate = record['reference_answer'], record['candidate_answer']
        reference_parts = [part.strip() for part in boundary.split(reference) if part.strip()] or [reference]
        candidate_parts = [part.strip() for part in boundary.split(candidate) if part.strip()] or [candidate]
        question = record['question'] if use_question else None
        keys = [reference, candidate, *reference_parts, *candidate_parts]
        if question is not None:
            keys.append(question)
        for key in keys:
            texts.setdefault(key, len(texts))
        pairs.append((reference, candidate, reference_parts, candidate_parts, question))

    vectors = encoder.encode(
        list(texts), batch_size=settings['batch_size'], normalize_embeddings=True,
        convert_to_numpy=True, show_progress_bar=False,
    )
    similarity, coverage, interaction, relevance = [], [], [], []
    for reference, candidate, reference_parts, candidate_parts, question in pairs:
        ref = vectors[texts[reference]]
        ans = vectors[texts[candidate]]
        similarity.append([np.dot(ref, ans), np.linalg.norm(ref - ans)])
        alignment = vectors[[texts[key] for key in reference_parts]] @ vectors[[texts[key] for key in candidate_parts]].T
        matches = alignment.max(axis=1)
        covered = np.mean(matches >= settings['concept_match_threshold'])
        coverage.append([matches.mean(), matches.min(), covered, 1 - covered])
        interaction.append(np.concatenate((np.abs(ref - ans), ref * ans)))
        if question is not None:
            query = vectors[texts[question]]
            relevance.append([np.dot(query, ans), np.dot(query, ref)])
    result = {name: np.asarray(values, dtype=np.float32) for name, values in (
        ('similarity', similarity), ('concept_coverage', coverage), ('interactions', interaction),
    )}
    if use_question:
        result['question_relevance'] = np.asarray(relevance, dtype=np.float32)
    return result


def numeric_blocks(
    records: list[dict[str, str]], recipe: Recipe, embeddings: dict[str, np.ndarray], settings: dict[str, Any],
) -> dict[str, np.ndarray]:
    """Select recipe blocks in a fixed train/serve order."""
    blocks = {}
    if recipe.lexical:
        lexical = lexical_proxies(records, settings)
        blocks = {'lexical_coverage': lexical[:, :3], 'answer_length': lexical[:, 3:]}
    if recipe.encoder:
        for key in ('similarity', 'concept_coverage', 'interactions', 'question_relevance'):
            if key == 'interactions' and not recipe.interactions:
                continue
            if key == 'question_relevance' and not recipe.question:
                continue
            blocks[key] = embeddings[key]
    return blocks


class CandidateFeatures:
    """Fold-fitted numerical scaling and candidate TF-IDF with shared inference transforms."""

    def __init__(self, recipe: Recipe, settings: dict[str, Any]) -> None:
        self.recipe = recipe
        self.settings = settings
        self.scaler = StandardScaler()
        self.tfidf = TfidfVectorizer(
            max_features=settings['max_lexical_features'], ngram_range=tuple(settings['lexical_ngram_range']),
            dtype=np.float32,
        ) if recipe.lexical else None

    def fit(self, records: list[dict[str, str]], embeddings: dict[str, np.ndarray]) -> CandidateFeatures:
        """Fit only on the rows supplied by the training fold."""
        blocks = numeric_blocks(records, self.recipe, embeddings, self.settings)
        self.scaler.fit(np.column_stack(list(blocks.values())))
        if self.tfidf is not None:
            self.tfidf.fit([record['candidate_answer'] for record in records])
        return self

    def transform(
        self, records: list[dict[str, str]], embeddings: dict[str, np.ndarray], *, mask: str | None = None,
    ) -> sparse.csr_matrix:
        """Transform rows and optionally remove a numeric block for a sensitivity check."""
        blocks = numeric_blocks(records, self.recipe, embeddings, self.settings)
        numeric = self.scaler.transform(np.column_stack(list(blocks.values())))
        offset = 0
        for name, block in blocks.items():
            width = block.shape[1]
            if name == mask:
                numeric[:, offset:offset + width] = 0
            offset += width
        if self.tfidf is None:
            return sparse.csr_matrix(numeric)
        lexical = self.tfidf.transform([record['candidate_answer'] for record in records])
        return sparse.hstack([numeric, lexical], format='csr')
