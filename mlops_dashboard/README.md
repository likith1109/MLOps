# MLOps Control Center (`mlops_dashboard`)

Standalone Streamlit administrative dashboard (port `8502`) for model registry inspection, evaluation comparison, guarded promotion/rollback, prediction & drift monitoring, and governance audit logs.

## Quickstart

```bash
python3.11 -m venv mlops_dashboard/.venv
mlops_dashboard/.venv/bin/python -m pip install -r mlops_dashboard/requirements-dev.txt

export BACKEND_URL="http://127.0.0.1:8000"
export MLOPS_ADMIN_TOKEN="<backend-admin-bearer-token>"
export MLOPS_DASHBOARD_ACCESS_TOKEN="<separate-dashboard-gate-token>"

mlops_dashboard/.venv/bin/python -m streamlit run mlops_dashboard/app.py --server.address 127.0.0.1 --server.port 8502
```

## Tests

```bash
python3 -B -m pytest -c mlops_dashboard/pytest.ini mlops_dashboard/tests -v
```

## Container Build & Smoke Run

```bash
docker build --file mlops_dashboard/Dockerfile --tag interview-mlops-dashboard:local .
docker run --rm -p 127.0.0.1:8502:8502 \
  -e BACKEND_URL=http://host.docker.internal:8000 \
  -e MLOPS_ADMIN_TOKEN="<backend-admin-bearer-token>" \
  -e MLOPS_DASHBOARD_ACCESS_TOKEN="<separate-dashboard-gate-token>" \
  interview-mlops-dashboard:local
```

See [docs/phase3/dashboard_and_devops.md](../docs/phase3/dashboard_and_devops.md) for full Compose, GHCR, and integration details.
