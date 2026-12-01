"""Reproducible bounded transformations and verified inherited truth only."""

from dataclasses import replace

import pytest

from src.monitoring.features import extract_monitoring_features
from src.monitoring.references import load_training_cohort
from src.monitoring.schemas import SCENARIOS
from src.monitoring.simulation import plan_inputs


@pytest.mark.parametrize("scenario", (None, *SCENARIOS))
def test_reproducible_privacy_and_ground_truth(reference_settings, simulation_settings, scenario):
    cohort = load_training_cohort(reference_settings, include_human_labels=True)
    kwargs = {"batch_size": 50, "seed": 42, "scenario": scenario}
    one = list(plan_inputs(cohort, simulation_settings, **kwargs))
    assert one == list(plan_inputs(cohort, simulation_settings, **kwargs))
    assert len(one) == 50
    originals = [dict(row) for row in cohort.records]
    for item in one:
        assert set(item.payload) == {"question", "reference_answer", "candidate_answer"}
        assert "candidate_answer" not in repr(item)
        if scenario in (None, "quality_distribution_shift"):
            matching = [
                i
                for i, row in enumerate(originals)
                if all(row[k] == v for k, v in item.payload.items())
            ]
            assert item.ground_truth in {cohort.human_labels[i] for i in matching}
        else:
            assert item.ground_truth is None
            assert len(item.payload["candidate_answer"]) <= simulation_settings.max_candidate_chars
        if scenario == "vocabulary_shift":
            assert (
                extract_monitoring_features(
                    item.payload["candidate_answer"],
                    item.payload["reference_answer"],
                    vocabulary=cohort.vocabulary,
                ).lexical_oov_ratio
                == 1
            )
        if scenario == "short_answers":
            assert (
                extract_monitoring_features(
                    item.payload["candidate_answer"], item.payload["reference_answer"]
                ).candidate_word_count
                <= simulation_settings.short_word_count
            )
        if scenario == "quality_distribution_shift":
            assert item.ground_truth == simulation_settings.quality_target


def test_label_loading_preserves_reference_identity(reference_settings):
    base = load_training_cohort(reference_settings)
    labeled = load_training_cohort(reference_settings, include_human_labels=True)
    assert base.records == labeled.records
    assert base.cohort_digest == labeled.cohort_digest
    assert base.vocabulary == labeled.vocabulary
    assert base.human_labels == ()
    assert len(labeled.human_labels) == len(labeled.records)


@pytest.mark.parametrize(
    "changes",
    [
        {"batch_size": 0},
        {"batch_size": 201},
        {"batch_size": True},
        {"seed": -1},
        {"seed": 4294967296},
        {"seed": True},
        {"scenario": "malicious"},
    ],
)
def test_invalid_plan(reference_settings, simulation_settings, changes):
    cohort = load_training_cohort(reference_settings, include_human_labels=True)
    with pytest.raises(ValueError):
        list(
            plan_inputs(
                cohort,
                simulation_settings,
                **{**{"batch_size": 10, "seed": 42, "scenario": None}, **changes},
            )
        )


def test_missing_human_labels_fail_closed(reference_settings, simulation_settings):
    cohort = load_training_cohort(reference_settings)
    with pytest.raises(ValueError):
        list(plan_inputs(cohort, simulation_settings, batch_size=1, seed=42, scenario=None))
    cohort = replace(cohort, human_labels=tuple("Good" for _ in cohort.records))
    with pytest.raises(ValueError):
        list(
            plan_inputs(
                cohort,
                simulation_settings,
                batch_size=1,
                seed=42,
                scenario="quality_distribution_shift",
            )
        )
