# Phase 3: MLOps Dashboard, Docker Compose & CI/CD Runbook (Person 3)

This document covers Person 3's deliverables on branch `phase-3-dashboard-devops` based on `docs/phase3/INTEGRATION_SPEC.md`.

## 1. Architecture & Component Ownership

- **MLOps Control Center (`mlops_dashboard/`):** Standalone Streamlit administration interface on port `8502`. It performs no local model loading, training, or scoring; every operation is executed server-side against the shared FastAPI backend (`BACKEND_URL`).
- **Container & Compose Orchestration (`compose.yaml`, `compose.ghcr.yaml`, `mlops_dashboard/Dockerfile`):** Extends the Phase 2 stack while keeping `backend` (`8000`) and `frontend` (`8501`) backward compatible.
- **CI/CD & GHCR (`.github/workflows/frontend-ci.yml`, `.github/workflows/ghcr-delivery.yml`):** Preserves the `Frontend CI` workflow name, `test-and-build` job, and `main`-only `GHCR Delivery` gate while adding `mlops-dashboard` testing, Compose checks, container health smoke checks, and source-only GHCR publishing.

## 2. Environment Variables & Security Model

Copy [`.env.example`](../../.env.example) to `.env` for local usage (`.env` is Git-ignored; never commit real secrets).

| Variable | Required For | Purpose |
|---|---|---|
| `MLOPS_DASHBOARD_ACCESS_TOKEN` | `mlops-dashboard` | Server-side gate token verified with `hmac.compare_digest` before rendering dashboard controls |
| `MLOPS_ADMIN_TOKEN` | `mlops-dashboard`, `backend` (Phase 3) | Server-side Bearer token sent in `Authorization: Bearer <token>` to `/models*`, `/governance/*`, `/monitoring/*` |
| `BACKEND_URL` | `mlops-dashboard`, `frontend` | `http://localhost:8000` locally or `http://backend:8000` inside Compose |
| `BACKEND_TIMEOUT_SECONDS` | `mlops-dashboard`, `frontend` | Request timeout in seconds (default `15`) |
| `COMPOSE_MODEL_BUNDLE` | `compose.yaml` | Relative path beneath `artifacts/phase2/` to the verified model bundle |
| `COMPOSE_BACKEND_UID` / `COMPOSE_BACKEND_GID` | `compose.yaml` | Container user IDs (default `10001:10001`) |
| `MLOPS_GOVERNANCE_DB` / `MLOPS_MONITORING_DB` / `MLOPS_REFERENCE_DIR` | `backend` (Phase 3) | Container paths inside persistent named volumes (`/runtime/governance`, `/runtime/monitoring`) |
| `GRAFANA_URL` / `PROMETHEUS_URL` / `WANDB_DASHBOARD_URL` | `mlops-dashboard` | Links displayed in the sidebar and governance panel |
| `GF_SECURITY_ADMIN_USER` / `GF_SECURITY_ADMIN_PASSWORD` | `grafana` | Credentials for Grafana (anonymous login and sign-ups are disabled) |

Security safeguards:
- **Fail-closed startup:** `mlops_dashboard/config.py` blocks startup if `MLOPS_ADMIN_TOKEN` or `MLOPS_DASHBOARD_ACCESS_TOKEN` is missing, blank, or identical.
- **Zero browser/client secret exposure:** `MLOPS_ADMIN_TOKEN` is stored only in server-side memory (`repr=False`) and redacted from `DashboardAPIError` messages.
- **No frontend privilege leakage:** The Interview Preparation `frontend` container never receives `MLOPS_ADMIN_TOKEN` or `MLOPS_DASHBOARD_ACCESS_TOKEN`.
- **Redirect protection:** HTTP redirects (`3xx`) are disallowed (`allow_redirects=False`).

## 3. Running the MLOps Dashboard Locally

```bash
python3.11 -m venv mlops_dashboard/.venv
mlops_dashboard/.venv/bin/python -m pip install -r mlops_dashboard/requirements-dev.txt

export BACKEND_URL="http://127.0.0.1:8000"
export MLOPS_ADMIN_TOKEN="<your-admin-token>"
export MLOPS_DASHBOARD_ACCESS_TOKEN="<your-separate-gate-token>"

mlops_dashboard/.venv/bin/python -m streamlit run mlops_dashboard/app.py --server.address 127.0.0.1 --server.port 8502
```

Open `http://127.0.0.1:8502` and unlock with `MLOPS_DASHBOARD_ACCESS_TOKEN`.

## 4. Docker Compose Topology & Monitoring Profile

### Services & Ports (Loopback-Bound)
- `backend`: `127.0.0.1:8000`
- `frontend` (Interview Studio): `127.0.0.1:8501`
- `mlops-dashboard` (Admin UI): `127.0.0.1:8502`
- `prometheus` (`monitoring` profile): `127.0.0.1:9090`
- `grafana` (`monitoring` profile): `127.0.0.1:3000`

### Standard Application Stack
```bash
export COMPOSE_MODEL_BUNDLE=artifacts/phase2/private-handoff/bundle
export MLOPS_ADMIN_TOKEN="<your-admin-token>"
export MLOPS_DASHBOARD_ACCESS_TOKEN="<your-separate-gate-token>"

docker compose -f compose.yaml config --quiet
docker compose -f compose.yaml up -d --wait --wait-timeout 120
```

### Persistent Volumes & Permissions
- `governance_data` -> `/runtime/governance` (`backend`, pre-created for UID/GID `10001` in `src/api/Dockerfile`)
- `monitoring_data` -> `/runtime/monitoring` (`backend`, pre-created for UID/GID `10001` in `src/api/Dockerfile`)
- `prometheus_data` -> `/prometheus`
- `grafana_data` -> `/var/lib/grafana`

If overriding `COMPOSE_BACKEND_UID`/`GID` away from `10001:10001`, ensure named volume ownership matches the chosen UID/GID.

### Monitoring Profile (`prometheus` + `grafana`)
`prometheus` and `grafana` are gated behind the Compose `monitoring` profile:

```bash
export GF_SECURITY_ADMIN_PASSWORD="<your-grafana-admin-password>"
docker compose -f compose.yaml --profile monitoring config --quiet
docker compose -f compose.yaml --profile monitoring up -d
```

**Important integration note:** Person 2's Prometheus scrape configuration (`monitoring/prometheus/`) and Grafana provisioning/dashboards (`monitoring/grafana/`) have not yet been merged into `phase-3-integration`. No placeholder config files or empty `monitoring/` bind mounts are created in `compose.yaml`. Once Person 2's `monitoring/` directory is merged and verified, mount those read-only paths into `prometheus` and `grafana`.

## 5. GHCR Images & CI/CD

`GHCR Delivery` runs after `Frontend CI` (`test-and-build`) succeeds on `main`, building source-only contexts via `git archive` and publishing:
- `ghcr.io/<owner>/<repo>/backend:sha-<40-char-sha>`
- `ghcr.io/<owner>/<repo>/frontend:sha-<40-char-sha>`
- `ghcr.io/<owner>/<repo>/mlops-dashboard:sha-<40-char-sha>`

Run published images on an authorized host:
```bash
export GHCR_REPOSITORY=likith1109/mlops
export IMAGE_TAG=sha-<full-40-char-sha>
export COMPOSE_MODEL_BUNDLE=artifacts/phase2/private-handoff/bundle
export MLOPS_ADMIN_TOKEN="<your-admin-token>"
export MLOPS_DASHBOARD_ACCESS_TOKEN="<your-separate-gate-token>"

docker compose -f compose.yaml -f compose.ghcr.yaml config --quiet
docker compose -f compose.yaml -f compose.ghcr.yaml pull
docker compose -f compose.yaml -f compose.ghcr.yaml up -d --no-build --pull never --wait --wait-timeout 180
```

## 6. Dependencies & Known Limitations

- **Person 1 backend routes pending merge:** `/models`, `/models/active`, `/models/evaluation`, `/models/promote`, `/models/rollback`, `/governance/audit`, and `MLOPS_ADMIN_TOKEN` validation are not yet present in `src/api/app.py` on this baseline commit (`0130f1d`). Until merged, the dashboard cleanly displays HTTP `404` / unavailable-endpoint notices while still serving `GET /health` and `GET /model/info`.
- **Person 2 monitoring routes & configs pending merge:** `/monitoring/*`, `/metrics`, and `monitoring/` configs are not yet merged on `0130f1d`. Drift/prediction tabs report `404` gracefully without fabricating metrics, and `prometheus`/`grafana` remain under `--profile monitoring` without synthetic scrape files.
- **Metrics formatting:** Nullable metrics (`accuracy`, `macro_f1`, `drifted_feature_share`, etc.) always render as `N/A`, never `0`.
