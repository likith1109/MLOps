"""Nonfatal logging, privacy and standalone import behavior using synthetic fixtures."""

import os
import sqlite3
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import pytest

from src.monitoring import MonitoringService, MonitoringSettings, PredictionEvent, load_settings
from src.monitoring.features import FixedVocabulary
from src.monitoring.schemas import FEATURE_NAMES

from .conftest import NOW
from .test_storage import row_count


def test_service_callable_and_rejected_attempt_rules(
    settings: MonitoringSettings, vocabulary: FixedVocabulary, event: PredictionEvent
) -> None:
    """The logger only accepts authoritative metadata and does not perform inference."""
    service = MonitoringService(settings, vocabulary, clock=lambda: NOW)
    assert not settings.database_path.exists()
    service.initialize()
    assert service.state().ready
    service(event)
    failure = replace(
        event,
        prediction_id=str(uuid4()),
        status="error",
        predicted_quality=None,
        error_code="prediction_failed",
    )
    service.record_prediction(failure)
    for code in ("invalid_request", "invalid_answer", "model_unavailable"):
        service.record_prediction_error(model_version=None, source="user", code=code)
    unavailable = replace(failure, prediction_id=str(uuid4()), model_version=None)
    service.record_prediction(unavailable)
    assert row_count(service.store, "prediction_events") == 2
    assert row_count(service.store, "operational_errors") == 0
    state = service.state()
    assert state.prediction_errors[("1.0.0", "user")] == 1
    assert state.prediction_errors[("unavailable", "user")] == 4
    assert not state.logging_errors
    assert service.store.get_prediction(failure.prediction_id).model_version == "1.0.0"
    service.shutdown()
    assert not service.state().ready


def test_missing_vocabulary_does_not_fabricate_oov(
    settings: MonitoringSettings, event: PredictionEvent
) -> None:
    """Counts and lexical Jaccard remain available while readiness reports missing OOV."""
    service = MonitoringService(settings, None, clock=lambda: NOW)
    service.initialize()
    features = service.extract_monitoring_features("A stack", "a queue")
    assert features.lexical_similarity == pytest.approx(1 / 3)
    assert features.lexical_oov_ratio is None
    assert features.candidate_word_count == 2
    assert service.state().storage_ready
    assert not service.state().features_ready
    assert not service.state().ready
    service(event)
    assert service.store.get_prediction(event.prediction_id) == event


def test_unexpected_feature_failure_is_sanitized_and_nonfatal(
    settings: MonitoringSettings, vocabulary: FixedVocabulary, caplog: pytest.LogCaptureFixture
) -> None:
    """A failed extractor returns nulls and never logs an exception containing text."""
    service = MonitoringService(settings, vocabulary, clock=lambda: NOW)
    service.initialize()
    marker = "RAW_REFERENCE_CANDIDATE_TRANSCRIPT_SECRET"
    with patch(
        "src.monitoring.service.extract_monitoring_features", side_effect=RuntimeError(marker)
    ):
        features = service.extract_monitoring_features(marker, marker)
    assert all(getattr(features, name) is None for name in FEATURE_NAMES)
    assert not service.state().ready
    assert service.state().feature_failures == 1
    assert marker not in caplog.text
    assert row_count(service.store, "operational_errors") == 1
    service.extract_monitoring_features("stack", "queue")
    assert service.state().ready
    for path in settings.database_path.parent.iterdir():
        if path.is_file():
            assert marker.encode() not in path.read_bytes()


def test_write_failure_keeps_inference_caller_safe_and_recovers(
    settings: MonitoringSettings,
    vocabulary: FixedVocabulary,
    event: PredictionEvent,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Failures increment safe diagnostics; later successful writes can restore readiness."""
    service = MonitoringService(settings, vocabulary, clock=lambda: NOW)
    service.initialize()
    marker = "RAW_QUESTION_CREDENTIAL_PATH"
    with patch.object(service.store, "append_prediction", side_effect=OSError(marker)):
        assert service.record_prediction(event) is None
    state = service.state()
    assert not state.ready
    assert state.logging_errors[("1.0.0", "user")] == 1
    assert marker not in caplog.text
    assert row_count(service.store, "prediction_events") == 0
    assert row_count(service.store, "operational_errors") == 1
    service(event)
    assert service.state().ready
    assert service.store.get_prediction(event.prediction_id) == event
    with pytest.raises(TypeError):
        state.logging_errors[("1.0.0", "user")] = 999


def test_locked_database_is_nonfatal_and_bounded(
    settings: MonitoringSettings, vocabulary: FixedVocabulary, event: PredictionEvent
) -> None:
    """Real SQLite writer contention exhausts the configured timeout without crashing a caller."""
    service = MonitoringService(
        replace(settings, sqlite_busy_timeout_ms=20), vocabulary, clock=lambda: NOW
    )
    service.initialize()
    with sqlite3.connect(settings.database_path, isolation_level=None) as blocker:
        blocker.execute("BEGIN IMMEDIATE")
        service(event)
        assert not service.state().ready
        assert service.state().logging_errors[("1.0.0", "user")] == 1
        blocker.rollback()
    assert service.store.get_prediction(event.prediction_id) is None
    service(event)
    assert service.state().ready
    assert service.store.get_prediction(event.prediction_id) == event


def test_initialization_corruption_and_invalid_events_never_expose_payload(
    settings: MonitoringSettings, vocabulary: FixedVocabulary, caplog: pytest.LogCaptureFixture
) -> None:
    """Unavailable storage and arbitrary dictionaries are not persisted or leaked."""
    marker = "SECRET_RAW_AUDIO_USER_ID"
    settings.database_path.parent.mkdir(mode=0o700)
    descriptor = os.open(settings.database_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    os.write(descriptor, b"corrupt-db-fixture")
    os.close(descriptor)
    service = MonitoringService(settings, vocabulary, clock=lambda: NOW)
    service.initialize()
    assert not service.state().ready
    assert service.state().storage_failures == 1
    service.record_prediction({"candidate_answer": marker})
    assert service.state().logging_errors[("unavailable", "user")] == 1
    assert marker not in caplog.text
    assert marker.encode() not in settings.database_path.read_bytes()


def test_concurrent_service_diagnostics_and_duplicate_ids(
    settings: MonitoringSettings, vocabulary: FixedVocabulary, event: PredictionEvent
) -> None:
    """Threaded callers retain one event per ID and thread-safe failure counts."""
    service = MonitoringService(settings, vocabulary, clock=lambda: NOW)
    service.initialize()
    with ThreadPoolExecutor(max_workers=6) as executor:
        list(executor.map(service, [event] * 12))
    assert row_count(service.store, "prediction_events") == 1
    assert service.state().logging_errors[("1.0.0", "user")] == 11
    assert row_count(service.store, "operational_errors") == 11


def test_retention_failure_reports_degraded_state(
    settings: MonitoringSettings, vocabulary: FixedVocabulary
) -> None:
    """Maintenance failure is observable without throwing into the owner lifecycle."""
    service = MonitoringService(settings, vocabulary, clock=lambda: NOW)
    service.initialize()
    with patch.object(service.store, "prune", side_effect=OSError("sensitive fixture path")):
        assert service.apply_retention() is None
    assert not service.state().ready
    assert service.state().storage_failures == 1
    assert service.apply_retention() is not None
    assert service.state().ready


def test_explicit_yaml_settings_and_environment_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No production path, timeout or retention policy is silently hardcoded."""
    params = Path(__file__).with_name("params.yaml")
    monkeypatch.setenv("MLOPS_MONITORING_DB", str(tmp_path / "private" / "override.sqlite3"))
    assert load_settings(params).database_path == tmp_path / "private" / "override.sqlite3"
    monkeypatch.setenv("MLOPS_MONITORING_DB", "relative-fixture.sqlite3")
    assert load_settings(params).database_path == params.parent / "relative-fixture.sqlite3"
    invalid = tmp_path / "params.yaml"
    invalid.write_text("phase3_monitoring: {}")
    with pytest.raises(ValueError, match="Invalid or missing"):
        load_settings(invalid)
    monkeypatch.setenv("MLOPS_MONITORING_DB", ":memory:")
    with pytest.raises(ValueError):
        load_settings(params)


def test_package_import_needs_no_api_model_or_vendor_dependency(tmp_path: Path) -> None:
    """A Python -S subprocess imports only stdlib and opens no monitoring files."""
    program = """
import sys
import src.monitoring
for name in ('fastapi', 'pydantic', 'streamlit', 'numpy', 'pandas', 'sklearn',
             'evidently', 'prometheus_client', 'src.api.app', 'src.inference.predict', 'yaml'):
    assert name not in sys.modules, name
"""
    result = subprocess.run(
        [sys.executable, "-B", "-S", "-c", program],
        cwd=Path(__file__).resolve().parents[2],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_provenance_conflict_stays_degraded_after_unrelated_maintenance(
    settings: MonitoringSettings,
    vocabulary: FixedVocabulary,
    event: PredictionEvent,
) -> None:
    """A changed vocabulary must not become healthy merely because pruning succeeds."""
    from src.monitoring import build_vocabulary

    original = MonitoringService(settings, vocabulary, clock=lambda: NOW)
    original.initialize()
    original(event)
    changed = build_vocabulary(
        [{"candidate_answer": "different", "reference_answer": "vocabulary"}],
        dataset_id=vocabulary.dataset_id,
        dataset_revision="fixture-v2",
        partition="train",
    )
    conflicting = MonitoringService(settings, changed, clock=lambda: NOW)
    conflicting.initialize()
    conflicting(replace(event, prediction_id=str(uuid4())))
    assert not conflicting.state().ready
    assert conflicting.state().logging_errors[("1.0.0", "user")] == 1
    assert conflicting.apply_retention() is not None
    conflicting.extract_monitoring_features("different", "vocabulary")
    assert not conflicting.state().features_ready
    assert not conflicting.state().ready
    assert row_count(original.store, "prediction_events") == 1


def test_extraction_and_logging_never_persist_input_text(
    settings: MonitoringSettings,
    vocabulary: FixedVocabulary,
    event: PredictionEvent,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Scan DB and sidecars after actual extraction plus a metadata-only write."""
    candidate = "candidate-private-marker-do-not-persist"
    reference = "reference-private-marker-do-not-persist"
    service = MonitoringService(settings, vocabulary, clock=lambda: NOW)
    service.initialize()
    features = service.extract_monitoring_features(candidate, reference)
    service(replace(event, **features.to_dict()))
    assert service.store.get_prediction(event.prediction_id).candidate_char_count == len(candidate)
    assert service.apply_retention() is not None
    for path in settings.database_path.parent.iterdir():
        if path.is_file():
            contents = path.read_bytes()
            assert candidate.encode() not in contents
            assert reference.encode() not in contents
    assert candidate not in caplog.text
    assert reference not in caplog.text
