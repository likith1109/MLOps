"""Explicit synthetic telemetry fixtures; never model results or benchmark evidence."""

from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import pytest

from src.monitoring import MonitoringSettings, PredictionEvent, build_vocabulary, load_settings
from src.monitoring.features import FixedVocabulary
from src.monitoring.schemas import MonitoringAssessment, MonitoringWindow, Performance
from src.monitoring.storage import SQLiteStore

from .reference_fixtures import (
    assessor as assessor,
)
from .reference_fixtures import (
    bound_reference as bound_reference,
)
from .reference_fixtures import (
    drift_settings as drift_settings,
)
from .reference_fixtures import (
    reference_settings as reference_settings,
)
from .stage1_fixtures import (
    job_environment as job_environment,
)
from .stage1_fixtures import (
    simulation_settings as simulation_settings,
)

NOW = datetime(2026, 12, 1, tzinfo=timezone.utc)


@pytest.fixture
def settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> MonitoringSettings:
    """Use an isolated private directory, never the shared monitoring database."""
    monkeypatch.delenv("MLOPS_MONITORING_DB", raising=False)
    cfg = load_settings(Path(__file__).with_name("params.yaml"))
    return replace(cfg, database_path=tmp_path / "private-monitoring" / "test.sqlite3")


@pytest.fixture
def vocabulary() -> FixedVocabulary:
    """A tiny explicitly synthetic training partition for deterministic feature tests."""
    return build_vocabulary(
        [{"candidate_answer": "a stack stack", "reference_answer": "a queue"}],
        dataset_id="synthetic-training-fixture",
        dataset_revision="fixture-v1",
        partition="train",
    )


@pytest.fixture
def event() -> PredictionEvent:
    """A transport-independent schema fixture; its class is not an actual prediction."""
    return PredictionEvent(
        prediction_id=str(uuid4()),
        timestamp=NOW.isoformat(),
        model_version="1.0.0",
        predicted_quality="Good",
        latency_ms=1.25,
        candidate_word_count=2,
        candidate_char_count=7,
        reference_word_count=2,
        reference_char_count=7,
        lexical_similarity=1.0,
        lexical_oov_ratio=None,
        feature_schema_version="1.0.0",
        source="user",
        scenario=None,
        batch_id=None,
        ground_truth=None,
        status="success",
        error_code=None,
    )


@pytest.fixture
def store(settings: MonitoringSettings) -> SQLiteStore:
    """Initialize only test-local metadata storage."""
    result = SQLiteStore(settings)
    result.initialize()
    return result


@pytest.fixture
def assessment() -> MonitoringAssessment:
    """Unavailable assessment fixture with no invented detector scores or performance."""
    return MonitoringAssessment(
        model_version="1.0.0",
        data_drift_status="insufficient_data",
        prediction_drift_status="insufficient_data",
        drifted_feature_count=None,
        total_monitored_features=6,
        drifted_feature_share=None,
        sample_size=0,
        reference_dataset_id="synthetic-training-fixture",
        feature_schema_version="1.0.0",
        last_checked_at=None,
        features=(),
        performance=Performance(
            labeled_sample_count=0, accuracy=None, macro_f1=None, per_class_recall=None
        ),
        result_id="assessment-fixture",
        source="simulation_normal",
        scenario=None,
        window=MonitoringWindow(start_time=None, end_time=None, max_predictions=100),
    )
