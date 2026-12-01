"""Deterministic, bounded input plans; never predict or persist raw interview text."""

from __future__ import annotations

import random
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path

from src.monitoring.features import tokenize
from src.monitoring.references import TrainingCohort
from src.monitoring.schemas import QUALITY_CLASSES, SCENARIOS


@dataclass(frozen=True, slots=True, kw_only=True)
class SimulationSettings:
    """Required params.yaml workload and transformation controls."""

    max_batch_size: int
    workers: int
    queued_jobs: int
    monitoring_interval_seconds: int
    periodic_user_assessments: bool
    short_word_count: int
    long_repetitions: int
    max_candidate_chars: int
    unrelated_words: tuple[str, ...]
    unrelated_word_count: int
    vocabulary_prefix: str
    vocabulary_word_count: int
    quality_target: str

    def __post_init__(self) -> None:
        """Reject unsafe or missing configuration before accepting jobs."""
        for name in (
            "max_batch_size",
            "workers",
            "monitoring_interval_seconds",
            "short_word_count",
            "long_repetitions",
            "max_candidate_chars",
            "unrelated_word_count",
            "vocabulary_word_count",
        ):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError("Invalid simulation configuration")
        if type(self.queued_jobs) is not int or self.queued_jobs < 0:
            raise ValueError("Invalid queue capacity")
        if type(self.periodic_user_assessments) is not bool:
            raise ValueError("Invalid assessment schedule")
        if not self.unrelated_words or any(
            not isinstance(x, str) or not x.strip() for x in self.unrelated_words
        ):
            raise ValueError("Missing unrelated vocabulary")
        if (
            not self.vocabulary_prefix
            or tokenize(self.vocabulary_prefix) != [self.vocabulary_prefix]
            or self.quality_target not in QUALITY_CLASSES
        ):
            raise ValueError("Invalid scenario policy")


def load_simulation_settings(params_path: Path) -> SimulationSettings:
    """Read component settings without changing shared Phase 3 configuration."""
    import yaml

    try:
        section = yaml.safe_load(params_path.read_text())["phase3_monitoring"]["simulation"]
        return SimulationSettings(
            **{**section, "unrelated_words": tuple(section["unrelated_words"])}
        )
    except (OSError, KeyError, TypeError, ValueError, yaml.YAMLError):
        raise ValueError("Invalid or missing simulation configuration") from None


@dataclass(frozen=True, slots=True)
class PlannedInput:
    """Ephemeral executor input and inherited human truth, excluded from repr/logging."""

    payload: Mapping[str, str] = field(repr=False)
    ground_truth: str | None


def plan_inputs(
    cohort: TrainingCohort,
    settings: SimulationSettings,
    *,
    batch_size: int,
    seed: int,
    scenario: str | None,
) -> Iterator[PlannedInput]:
    """Bootstrap unchanged train rows or apply documented text-only transformations.

    Ground truth is inherited only for unchanged rows. Quality-shift selects a
    configured human class; it never assigns a label to modified text. No test
    split, model predictions, user inputs or live monitoring window are used.
    """
    if type(batch_size) is not int or not 1 <= batch_size <= settings.max_batch_size:
        raise ValueError("Invalid batch size")
    if type(seed) is not int or not 0 <= seed <= 4294967295:
        raise ValueError("Invalid seed")
    if scenario is not None and scenario not in SCENARIOS:
        raise ValueError("Invalid scenario")
    if len(cohort.human_labels) != len(cohort.records):
        raise ValueError("Verified human labels required")
    pool = list(range(len(cohort.records)))
    if scenario == "quality_distribution_shift":
        pool = [index for index in pool if cohort.human_labels[index] == settings.quality_target]
    if not pool:
        raise ValueError("Scenario cohort unavailable")
    rng = random.Random(seed)
    transformations = random.Random(seed)
    for _ in range(batch_size):
        index = rng.choice(pool)
        row = cohort.records[index]
        candidate = row["candidate_answer"]
        truth = cohort.human_labels[index]
        candidate = _transform(candidate, scenario, settings, cohort, transformations)
        if scenario not in (None, "quality_distribution_shift"):
            candidate = candidate[: settings.max_candidate_chars]
            truth = None
        yield PlannedInput(
            {
                "question": row["question"],
                "reference_answer": row["reference_answer"],
                "candidate_answer": candidate,
            },
            truth,
        )


def _transform(
    candidate: str,
    scenario: str | None,
    settings: SimulationSettings,
    cohort: TrainingCohort,
    rng: random.Random,
) -> str:
    """Apply bounded scenario text transformations using the existing tokenizer."""
    if scenario == "short_answers":
        candidate = " ".join(tokenize(candidate)[: settings.short_word_count])
    elif scenario == "long_answers":
        candidate = ((candidate + " ") * settings.long_repetitions)[: settings.max_candidate_chars]
    elif scenario == "unrelated_answers":
        candidate = " ".join(
            rng.choice(settings.unrelated_words) for _ in range(settings.unrelated_word_count)
        )
    elif scenario == "vocabulary_shift":
        words = []
        for _ in range(settings.vocabulary_word_count):
            word = f"{settings.vocabulary_prefix}{rng.getrandbits(64):016x}"
            while word in cohort.vocabulary.tokens:
                word += "x"
            words.append(word)
        candidate = " ".join(words)
    return candidate
