"""Exercise the shared inference handoff with a deterministic predictor fixture."""

from dataclasses import replace
import sqlite3
from typing import Any

from fastapi import HTTPException
from fastapi.testclient import TestClient
import pytest

from src.api import app as api
from src.api.model_runtime import ModelChangeEvent


class FixturePredictor:
    """Count inference calls and optionally produce a fixture failure."""

    manifest = {'bundle_version': '1.0.0', 'selected_configuration': 'B0'}
    labels = {2: 'Good'}
    preprocessing = {
        'required_columns': ['question', 'candidate_answer', 'reference_answer'],
        'predictive_columns': ['candidate_answer', 'reference_answer'],
        'strict_fields': True,
        'candidate_html_pattern': r'<br\s*/?>',
        'candidate_column': 'candidate_answer',
        'strip': True,
        'whitespace_pattern': r'\s+',
        'reject_empty_columns': ['candidate_answer'],
    }

    def __init__(self) -> None:
        self.calls = 0
        self.fail = False

    def predict_one(self, record: dict[str, str]) -> dict[str, str]:
        """Return a fixture category after recording the call."""
        self.calls += 1
        if self.fail:
            raise RuntimeError('private fixture failure')
        return {'quality_label': 'Good'}


def test_http_and_simulation_use_the_pinned_version(monkeypatch: pytest.MonkeyPatch) -> None:
    """One call and event per prediction, even with a different active version."""
    predictor = FixturePredictor()
    monkeypatch.setattr(api, 'load_predictor', lambda *args: predictor)
    events: list[api.PredictionEvent] = []
    application = api.create_app(record_prediction=events.append)
    payload = api.PredictionRequest(question='Question?', reference_answer='Expected', candidate_answer='Answer')

    with TestClient(application) as client:
        runtime = application.state.capture_runtime()
        assert runtime is not None
        assert client.get('/health').json() == {'status': 'ok', 'model_ready': True}
        assert client.get('/model/info').json() == {
            'model_version': '1.0.0',
            'supported_classes': ['Good'],
            'question_used_as_feature': False,
            'limitations': list(api.read_settings().limitations),
        }
        old_predictor = FixturePredictor()
        pinned_fixture = replace(runtime, predictor=old_predictor, model_version='fixture-old')
        assert client.post('/predict', json=payload.model_dump()).json() == {
            'predicted_quality': 'Good', 'model_version': '1.0.0',
        }
        result = application.state.execute_prediction(
            payload, runtime=pinned_fixture,
            context=api.PredictionContext(source='simulation_normal', batch_id='fixture-run'),
        )
        assert result.model_version == 'fixture-old'
        assert application.state.capture_runtime() is runtime

    assert application.state.capture_runtime() is None
    assert predictor.calls == old_predictor.calls == 1
    assert [(event.source, event.model_version) for event in events] == [
        ('user', '1.0.0'), ('simulation_normal', 'fixture-old'),
    ]


def test_failure_boundaries_and_telemetry_isolation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reject invalid input early, log inference errors, and isolate telemetry failures."""
    predictor = FixturePredictor()
    monkeypatch.setattr(api, 'load_predictor', lambda *args: predictor)
    events: list[api.PredictionEvent] = []

    def feature_failure(candidate_answer: str, reference_answer: str) -> api.MonitoringFeatures:
        """Simulate unavailable feature extraction."""
        raise RuntimeError('private fixture feature error')

    def write_failure(event: api.PredictionEvent) -> None:
        """Capture the attempt before simulating an unavailable sink."""
        events.append(event)
        raise RuntimeError('private fixture write error')

    application = api.create_app(extract_monitoring_features=feature_failure, record_prediction=write_failure)
    request: dict[str, Any] = {'question': 'Question?', 'reference_answer': 'Expected', 'candidate_answer': 'Answer'}
    with TestClient(application) as client:
        assert client.post('/predict', json={}).status_code == 422
        assert client.post('/predict', json={**request, 'candidate_answer': '<br>'}).status_code == 422
        assert predictor.calls == 0
        assert events == []

        assert client.post('/predict', json=request).status_code == 200
        assert events[0].status == 'success'
        assert events[0].lexical_similarity is None

        predictor.fail = True
        response = client.post('/predict', json=request)
        assert response.status_code == 500
        assert response.json()['detail']['code'] == 'prediction_failed'
        assert 'private fixture' not in response.text

    assert predictor.calls == len(events) == 2
    assert events[1].model_version == '1.0.0'
    assert events[1].predicted_quality is None
    assert events[1].status == 'error'
    assert events[1].error_code == 'prediction_failed'


@pytest.mark.parametrize('action', ['promotion', 'rollback'])
def test_notification_follows_commit_and_publication(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, action: str,
) -> None:
    """A failed transaction emits no event and a failed callback preserves the switch."""
    monkeypatch.setattr(api, 'load_predictor', lambda *args: FixturePredictor())
    observed = []
    with sqlite3.connect(':memory:') as governance:
        governance.execute('CREATE TABLE active (version TEXT NOT NULL)')
        governance.execute('INSERT INTO active VALUES (?)', ('1.0.0',))
        governance.commit()

        def notify(event: ModelChangeEvent) -> None:
            """Observe both committed state and the published pointer from inside the hook."""
            observed.append((
                governance.in_transaction,
                governance.execute('SELECT version FROM active').fetchone()[0],
                application.state.capture_runtime().model_version,
                event,
            ))
            raise RuntimeError('private callback exception')

        application = api.create_app(on_model_changed=notify)
        with TestClient(application):
            state = application.state.runtime_state
            previous = state.capture()
            target = replace(previous, model_version='fixture-target')
            event = ModelChangeEvent(action, previous.model_version, target.model_version, '2026-12-01T00:00:00Z', 'fixture-audit-id')

            def failed_commit(current: api.RuntimeSnapshot | None, proposed: api.RuntimeSnapshot) -> ModelChangeEvent:
                """Abort a fixture transaction before publication."""
                with governance:
                    governance.execute('UPDATE active SET version = ?', (proposed.model_version,))
                    raise sqlite3.OperationalError('fixture commit failed')

            with pytest.raises(sqlite3.OperationalError):
                state.commit_and_publish(target, commit=failed_commit)
            assert state.capture() is previous
            assert observed == []

            def commit(current: api.RuntimeSnapshot | None, proposed: api.RuntimeSnapshot) -> ModelChangeEvent:
                """Commit the fixture version before returning its event."""
                assert current is previous
                with governance:
                    governance.execute('UPDATE active SET version = ?', (proposed.model_version,))
                return event

            assert state.commit_and_publish(target, commit=commit) == event
            assert state.capture() is target
            assert observed == [(False, target.model_version, target.model_version, event)]
            assert 'notification failed; audit_id=fixture-audit-id' in caplog.text
            assert 'private callback exception' not in caplog.text
