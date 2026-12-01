"""Explicitly synthetic reference/transport fixtures, never production model evidence."""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

import pytest

from src.monitoring.drift import DriftAssessor, DriftSettings, load_drift_settings
from src.monitoring.features import extract_monitoring_features
from src.monitoring.references import (
    ReferenceDistribution,
    ReferenceSettings,
    bind_model_reference,
    load_reference_settings,
    load_training_cohort,
    prepare_reference,
)
from src.monitoring.schemas import QUALITY_CLASSES, PredictionEvent

NOW = datetime(2026, 12, 1, tzinfo=timezone.utc)

RUNTIME_DIGEST = hashlib.sha256(b"synthetic-runtime-fixture-not-a-model").hexdigest()


@pytest.fixture
def reference_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ReferenceSettings:
    """Write a synthetic train-only Parquet and its actual checksum into test params."""
    import pandas as pd
    import yaml

    monkeypatch.delenv("MLOPS_REFERENCE_DIR", raising=False)
    rows = [
        {
            "question_id": f"q-{index // 2}",
            "question": f"Explain fixture concept {index // 2}",
            "reference_answer": "stack element " + "push " * (index % 3 + 1),
            "candidate_answer": "stack " + "element " * (index % 7 + 1) + f"token{index}",
            "quality_label": index % 4,
        }
        for index in range(60)
    ]
    path = tmp_path / "train.parquet"
    pd.DataFrame(rows).to_parquet(path, index=False)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    data = yaml.safe_load(Path(__file__).with_name("reference_params.yaml").read_text())
    data["phase2_experiments"]["train_sha256"] = digest
    data["phase3_monitoring"]["reference"]["expected_sha256"] = digest
    params = tmp_path / "params.yaml"
    params.write_text(yaml.safe_dump(data))
    return load_reference_settings(params)


@pytest.fixture
def drift_settings() -> DriftSettings:
    """Read statistical parameters from test params, not implementation defaults."""
    return load_drift_settings(Path(__file__).with_name("reference_params.yaml"))


@pytest.fixture
def assessor(reference_settings: ReferenceSettings, drift_settings: DriftSettings) -> DriftAssessor:
    """A deterministic clock makes test assessments reproducible apart from event IDs."""
    return DriftAssessor(drift_settings, reference_settings.reference_dir, clock=lambda: NOW)


def fixture_events(
    settings: ReferenceSettings,
    *,
    shifted: bool = False,
    source: str = "user",
    model_version: str = "1.0.0",
) -> tuple[PredictionEvent, ...]:
    """Create labelled transport fixtures with real extracted features, not a fake predictor.

    Categories deliberately exercise schema/statistical behavior; no model is
    present. Modified-text fixtures never receive a ground-truth label.
    """
    cohort = load_training_cohort(settings)
    events = []
    for index, row in enumerate(cohort.records):
        candidate = "unrelated banana airplane " * 40 if shifted else row["candidate_answer"]
        features = extract_monitoring_features(
            candidate, row["reference_answer"], vocabulary=cohort.vocabulary
        )
        events.append(
            PredictionEvent(
                prediction_id=str(
                    uuid5(NAMESPACE_URL, f"synthetic-fixture-{source}-{model_version}-{index}")
                ),
                timestamp=NOW.isoformat(),
                model_version=model_version,
                predicted_quality="Poor"
                if shifted
                else QUALITY_CLASSES[index % len(QUALITY_CLASSES)],
                latency_ms=1.0,
                **features.to_dict(),
                source=source,
                scenario="unrelated_answers" if source == "simulation_drift" else None,
                batch_id=None if source == "user" else "fixture-batch",
                ground_truth=None,
                status="success",
                error_code=None,
            )
        )
    return tuple(events)


@pytest.fixture
def bound_reference(reference_settings: ReferenceSettings) -> ReferenceDistribution:
    """Attach explicit fixture events; training quality_label is never used as prediction."""
    _, reference = prepare_reference(reference_settings)
    return bind_model_reference(
        reference,
        model_version="1.0.0",
        runtime_manifest_sha256=RUNTIME_DIGEST,
        prediction_events=fixture_events(reference_settings),
    )


def assess_kwargs(reference: ReferenceDistribution, *, source: str = "user") -> dict[str, str]:
    """Return explicitly supplied runtime/reference partition identity for test calls."""
    return {
        "model_version": reference.model_version,
        "runtime_manifest_sha256": reference.runtime_manifest_sha256,
        "vocabulary_digest": reference.vocabulary_digest,
        "source": source,
    }
