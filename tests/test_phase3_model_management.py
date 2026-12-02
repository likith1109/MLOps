"""Verify production rejection, isolated activation and persistent recovery."""
from __future__ import annotations

import json
import os
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from src.api import app as api


def configure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    """Keep each test's runtime state and credentials isolated."""
    params = api.load_params()
    params['phase3_governance']['demo_database'] = str(tmp_path / 'demo.sqlite3')
    monkeypatch.setattr(api, 'load_params', lambda: params)
    monkeypatch.setenv('MLOPS_GOVERNANCE_DB', str(tmp_path / 'production.sqlite3'))
    monkeypatch.setenv('MLOPS_ADMIN_TOKEN', 'fixture-only')
    monkeypatch.setenv('MLOPS_ADMIN_SERVICE_ID', 'fixture-service')
    return {'Authorization': 'Bearer fixture-only'}


def test_production_rejects_candidate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A catalog candidate is rejected and the failure is audited before any load."""
    headers = configure(tmp_path, monkeypatch)
    catalog = tmp_path / 'catalog.json'
    catalog.write_text(json.dumps({'scope': 'production', 'models': [{
        'model_version': '2.0.0', 'configuration_id': 'P3-C1', 'algorithm': 'LogisticRegression',
        'registry_artifact': None, 'approval_status': 'candidate', 'path': 'absent',
        'digest': 'a' * 64, 'items': [],
    }]}), encoding='utf-8')
    monkeypatch.setenv('INTERVIEW_MODEL_CATALOG', str(catalog))
    with TestClient(api.create_app()) as client:
        assert client.get('/models').status_code == 401
        assert client.get('/models', headers={'Authorization': 'Bearer wrong'}).status_code == 401
        listed = client.get('/models', headers=headers).json()['models']
        assert listed[1]['approval_status'] == 'candidate'
        malformed = client.post('/models/promote', headers=headers, json={'model_version': '2.0.0'})
        assert malformed.json()['detail']['code'] == 'invalid_request'
        active = client.get('/models/active', headers=headers).json()['model_version']
        denied = client.post('/models/promote', headers=headers, json={
            'model_version': '2.0.0', 'expected_active_version': active, 'reason': 'fixture review',
        })
        assert denied.status_code == 409
        matching = client.get('/governance/audit?model_version=2.0.0', headers=headers).json()
        assert matching['total'] == 1
        assert matching['items'][0]['error_code'] == 'model_not_approved'
        assert client.get('/models/active', headers=headers).json()['model_version'] == active


def test_real_demo_restart_rollback_and_notifications(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Switch real local bundles without altering any production approval or state."""
    catalog = os.environ.get('PHASE3_TEST_DEMO_CATALOG')
    if not catalog:
        pytest.skip('Set PHASE3_TEST_DEMO_CATALOG to a verified local demo catalog for real offline integration')
    headers = configure(tmp_path, monkeypatch)
    events = []
    records = []
    request = api.load_params()['phase2_api']['example_request']
    application = api.create_app(_demo_catalog=Path(catalog), on_model_changed=events.append, record_prediction=records.append)
    with TestClient(application) as client:
        assert client.get('/health').json() == {'status': 'ok', 'model_ready': True}
        original = application.state.capture_runtime()
        promoted = client.post('/models/promote', headers=headers, json={
            'model_version': '2.0.0', 'reason': 'isolated test', 'expected_active_version': '1.0.0',
        })
        assert promoted.status_code == 200, promoted.json()
        assert client.post('/predict', json=request).json()['model_version'] == '2.0.0'
        application.state.execute_prediction(
            api.PredictionRequest(**request), runtime=original, context=api.PredictionContext(source='simulation_normal'),
        )
        assert [record.model_version for record in records] == ['2.0.0', '1.0.0']
        assert [event.model_version for event in events] == ['2.0.0']

    missing_catalog = tmp_path / 'missing-demo-catalog.json'
    configured = json.loads(Path(catalog).read_text(encoding='utf-8'))
    for entry in configured['models']:
        if 'path' in entry:
            entry['path'] = str(Path(catalog).parent / entry['path'])
        if entry['model_version'] == '2.0.0':
            entry['path'] = str(tmp_path / 'missing-bundle')
    missing_catalog.write_text(json.dumps(configured), encoding='utf-8')
    with TestClient(api.create_app(_demo_catalog=missing_catalog)) as client:
        degraded = client.get('/models/active', headers=headers).json()
        assert degraded['persisted_target_version'] == '2.0.0'
        assert degraded['model_version'] is None and not degraded['model_ready']
        assert client.post('/predict', json=request).status_code == 503

    with TestClient(api.create_app(_demo_catalog=Path(catalog), on_model_changed=events.append)) as client:
        state = client.get('/models/active', headers=headers).json()
        assert state['model_version'] == state['persisted_target_version'] == '2.0.0'
        assert client.get('/models/evaluation?model_version=2.0.0', headers=headers).json()['items'][1]['evaluation_split'] == 'test'
        rejected = client.post('/models/promote', headers=headers, json={
            'model_version': '3.0.0', 'reason': 'isolated rejection', 'expected_active_version': '2.0.0',
        })
        assert rejected.json()['detail']['code'] == 'model_not_approved'
        result = client.post('/models/rollback', headers=headers, json={
            'reason': 'isolated restore', 'expected_active_version': '2.0.0',
        })
        assert result.status_code == 200
        assert client.post('/predict', json=request).json()['model_version'] == '1.0.0'
        assert client.get('/governance/audit', headers=headers).json()['total'] == 3
    assert [event.model_version for event in events] == ['2.0.0', '1.0.0']
    assert not (tmp_path / 'production.sqlite3').exists()
