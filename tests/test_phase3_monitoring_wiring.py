"""Verify the Person 1 composition seam independently of POSIX monitoring storage."""
from __future__ import annotations

from types import ModuleType
from typing import Any
from pathlib import Path
import sys

from fastapi.testclient import TestClient
import pytest

from src.api import app as api


def test_single_prediction_and_monitoring_failure(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Route one executed event and count pre-inference rejection without a row."""
    instances = []

    class Binding:
        """Test adapter that fails after observing a successful prediction."""

        routers: tuple = ()

        def __init__(self, path: Any, capture: Any, execute: Any, request: Any, context: Any, digest: Any) -> None:
            self.events: list = []
            self.rejections: list = []
            self.versions: list = []
            instances.append(self)

        def start(self) -> None:
            """No external storage needed for the composition test."""

        def stop(self) -> None:
            """No external worker needed for the composition test."""

        def set_runtime(self, version: str | None) -> None:
            self.versions.append(version)

        def features(self, candidate: str, reference: str) -> dict[str, Any]:
            return {'feature_schema_version': '1.0.0'}

        def complete(self, event: dict[str, Any]) -> None:
            self.events.append(event)
            raise RuntimeError('fixture monitoring write failed')

        def reject(self, version: str | None, source: str, code: str) -> None:
            self.rejections.append((version, source, code))

    module = ModuleType('src.api.monitoring_binding')
    module.MonitoringBinding = Binding
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setenv('MLOPS_MONITORING_PARAMS', str(tmp_path / 'fixture.yaml'))
    monkeypatch.setenv('MLOPS_GOVERNANCE_DB', str(tmp_path / 'governance.sqlite3'))
    payload = api.load_params()['phase2_api']['example_request']
    app = api.create_app()
    with TestClient(app) as client:
        assert client.post('/predict', json={}).status_code == 422
        predictor = app.state.capture_runtime().predictor
        invoke = predictor.predict_one
        calls = []

        def spy(record: dict[str, str]) -> dict[str, Any]:
            """Count actual inference calls rather than deducing them from metrics."""
            calls.append(True)
            return invoke(record)

        monkeypatch.setattr(predictor, 'predict_one', spy)
        response = client.post('/predict', json=payload)
        assert response.status_code == 200
        assert response.json()['model_version'] == '1.0.0'
        assert len(calls) == len(instances[0].events) == 1
        assert instances[0].events[0]['model_version'] == '1.0.0'
        assert instances[0].rejections == [(None, 'user', 'invalid_request')]
    assert instances[0].versions == ['1.0.0', None]
