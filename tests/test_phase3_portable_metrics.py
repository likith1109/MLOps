"""Regression for metrics registration without the optional POSIX scheduler."""

import subprocess
import sys


def test_disabled_monitoring_imports_no_scheduler() -> None:
    """Import and start FastAPI while explicitly forbidding scheduler imports."""
    script = """
import importlib.abc
import os
import sys
from tempfile import TemporaryDirectory

class BlockScheduler(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'src.monitoring.jobs':
            raise AssertionError('Metrics registration imported the POSIX scheduler')

sys.meta_path.insert(0, BlockScheduler())
os.environ.pop('MLOPS_MONITORING_PARAMS', None)
os.environ.pop('INTERVIEW_MODEL_CATALOG', None)
os.environ['MLOPS_ADMIN_TOKEN'] = 'test-only'
with TemporaryDirectory() as root:
    os.environ['INTERVIEW_MODEL_BUNDLE'] = root + '/missing'
    os.environ['MLOPS_GOVERNANCE_DB'] = root + '/state.sqlite3'
    from fastapi.testclient import TestClient
    from src.api.app import app

    with TestClient(app) as client:
        assert client.get('/health').status_code == 200
        assert client.get('/metrics').status_code == 401
        assert client.get('/metrics', headers={'Authorization': 'Bearer test-only'}).status_code == 503
"""
    subprocess.run([sys.executable, "-c", script], check=True, timeout=45)
