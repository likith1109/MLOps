<div align="center">

<img src="docs/assets/banner.svg" alt="AI-Based Interview Preparation Assistant MLOps Banner" width="100%" />

# AI-Based Interview Preparation Assistant
### Reproducible MLOps Pipeline · Verified FastAPI Serving · MLOps Control Center

<p>
  <a href="https://github.com/likith1109/MLOps">
    <img src="https://readme-typing-svg.demolab.com?font=JetBrains+Mono&weight=600&size=17&pause=1100&color=FF8C00&center=true&vCenter=true&width=760&lines=Reproducible+DVC+%26+MLflow+Pipelines;SHA-256+Verified+FastAPI+Inference;Server-Side+Gated+MLOps+Control+Center;Source-Only+GHCR+Continuous+Delivery" alt="Typing SVG" />
  </a>
</p>

[![Frontend CI](https://github.com/likith1109/MLOps/actions/workflows/frontend-ci.yml/badge.svg)](https://github.com/likith1109/MLOps/actions/workflows/frontend-ci.yml)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-FF6B00?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![DVC](https://img.shields.io/badge/DVC-Pipeline_Tracked-FF8C00?style=flat-square&logo=dvc&logoColor=white)](https://dvc.org/)
[![MLflow](https://img.shields.io/badge/MLflow-Experiment_Tracking-FFA726?style=flat-square&logo=mlflow&logoColor=white)](https://mlflow.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Inference_API-1A1A1A?style=flat-square&logo=fastapi&logoColor=FF8C00)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Studio_%26_Admin_UI-1A1A1A?style=flat-square&logo=streamlit&logoColor=FF8C00)](https://streamlit.io/)
[![Docker](https://img.shields.io/badge/Docker-Compose_%26_GHCR-1A1A1A?style=flat-square&logo=docker&logoColor=FF8C00)](https://www.docker.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-0D1117?style=flat-square)](LICENSE)

</div>

---

## Overview

The **AI-Based Interview Preparation Assistant** evaluates candidate short-answer interview responses against a reference answer and classifies answer quality into four ordinal categories derived from human grader scores (`score_avg` on a 0–5 scale) in the **Mohler ASAG** corpus (`nkazi/MohlerASAG`, `cleaned` / `open_ended`, 2,273 answers across 81 data-structures questions, CC BY 4.0):

| Class ID | Quality Label | `score_avg` Range |
|---:|---|---|
| `0` | **Poor** | `[0.0, 2.0)` |
| `1` | **Needs Improvement** | `[2.0, 3.5)` |
| `2` | **Good** | `[3.5, 4.5)` |
| `3` | **Excellent** | `[4.5, 5.0]` |

**Why MLOps:** Rather than shipping an unverified notebook model, this system enforces grouped `question_id` splits to prevent data leakage, DVC-reproducible feature and training stages, SHA-256 verified bundle loading at API startup, isolated Streamlit applications with zero client-side model loading, and Phase 3 governance, drift monitoring, and GHCR continuous delivery.

---

## System Architecture

```mermaid
flowchart LR
    subgraph P1["Data & Modeling (Phase 1 & 2 — Completed)"]
        RAW["Mohler ASAG<br/>(data/raw)"] --> DVC["DVC 7-Stage Pipeline<br/>(dvc.yaml)"]
        DVC --> GX["Great Expectations<br/>& Grouped Splits"]
        GX --> FEAT["Feature Pipeline<br/>(2,824 TF-IDF + Length + Sim)"]
        FEAT --> TRAIN["Model Training & MLflow<br/>(LogReg vs B0 RF v1.0.0)"]
        TRAIN --> REG["W&B Model Registry<br/>& Checksummed Bundle"]
    end

    subgraph P2["Serving & UIs (Phase 2 & 3 — Implemented)"]
        REG -. "Read-only bundle mount<br/>(SHA-256 verified)" .-> API["Shared FastAPI Backend<br/>:8000 (1 Worker)"]
        STUDIO["Interview Studio<br/>:8501 (frontend/)"] -- "POST /predict" --> API
        ADMIN["MLOps Control Center<br/>:8502 (mlops_dashboard/)"] -- "Bearer MLOPS_ADMIN_TOKEN" --> API
    end

    subgraph P3["Lifecycle, Monitoring & Governance (Phase 3 PRs #2 & #3 — Pending Integration)"]
        API --> LOGS["SQLite Prediction Logs<br/>& Governance Store"]
        LOGS --> DRIFT["Evidently AI Drift<br/>& Simulation Jobs"]
        API --> PROM["Prometheus :9090<br/>(profile: monitoring)"]
        PROM --> GRAF["Grafana :3000<br/>(profile: monitoring)"]
        API --> AUDIT["Promotion, Rollback<br/>& Audit Trail"]
    end
```

<details>
<summary>Visual Topology &amp; Lifecycle Diagrams (SVG)</summary>

![System Service Topology](docs/assets/architecture.svg)

![End-to-End MLOps Lifecycle](docs/assets/mlops_lifecycle.svg)

</details>

---

## Technology Stack

| Domain | Technologies |
|---|---|
| **Programming Language** | ![Python 3.11](https://img.shields.io/badge/Python-3.11-FF6B00?style=flat-square&logo=python&logoColor=white) |
| **Data Engineering** | ![DVC](https://img.shields.io/badge/DVC-v3-FF8C00?style=flat-square&logo=dvc&logoColor=white) ![Pandas](https://img.shields.io/badge/Pandas-3.0-1A1A1A?style=flat-square&logo=pandas&logoColor=FF8C00) ![PyArrow](https://img.shields.io/badge/PyArrow-Parquet-1A1A1A?style=flat-square) ![Great Expectations](https://img.shields.io/badge/Great_Expectations-Validation-1A1A1A?style=flat-square) |
| **Machine Learning** | ![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.9.1-FF6B00?style=flat-square&logo=scikit-learn&logoColor=white) ![NumPy](https://img.shields.io/badge/NumPy-2.4-1A1A1A?style=flat-square&logo=numpy&logoColor=FF8C00) ![Joblib](https://img.shields.io/badge/Joblib-1.6.0-1A1A1A?style=flat-square) |
| **Experiment Tracking** | ![MLflow](https://img.shields.io/badge/MLflow-Local_Tracking-FFA726?style=flat-square&logo=mlflow&logoColor=white) ![W&B](https://img.shields.io/badge/Weights_%26_Biases-Experiments-1A1A1A?style=flat-square&logo=weightsandbiases&logoColor=FF8C00) |
| **Backend** | ![FastAPI](https://img.shields.io/badge/FastAPI-0.162.2-1A1A1A?style=flat-square&logo=fastapi&logoColor=FF8C00) ![Pydantic](https://img.shields.io/badge/Pydantic-2.14.3-1A1A1A?style=flat-square) ![Uvicorn](https://img.shields.io/badge/Uvicorn-ASGI-1A1A1A?style=flat-square) |
| **Frontend** | ![Streamlit](https://img.shields.io/badge/Streamlit-Studio_%26_Dashboard-FF6B00?style=flat-square&logo=streamlit&logoColor=white) ![Requests](https://img.shields.io/badge/Requests-Server_HTTP-1A1A1A?style=flat-square) |
| **Model Registry** | ![W&B Registry](https://img.shields.io/badge/W%26B_Registry-Private_Collection-1A1A1A?style=flat-square&logo=weightsandbiases&logoColor=FF8C00) |
| **Monitoring** | ![Evidently](https://img.shields.io/badge/Evidently-0.7.23_(PR_%233)-1A1A1A?style=flat-square) ![Prometheus](https://img.shields.io/badge/Prometheus-v2.55.1-1A1A1A?style=flat-square&logo=prometheus&logoColor=FF8C00) ![Grafana](https://img.shields.io/badge/Grafana-11.3.1-1A1A1A?style=flat-square&logo=grafana&logoColor=FF8C00) |
| **Containerization** | ![Docker](https://img.shields.io/badge/Docker-Non--Root_Images-1A1A1A?style=flat-square&logo=docker&logoColor=FF8C00) ![Docker Compose](https://img.shields.io/badge/Compose-v5.4-1A1A1A?style=flat-square) ![GHCR](https://img.shields.io/badge/GHCR-SHA_Images-1A1A1A?style=flat-square&logo=github&logoColor=FF8C00) |
| **CI/CD** | ![GitHub Actions](https://img.shields.io/badge/GitHub_Actions-Frontend_CI_%26_GHCR-1A1A1A?style=flat-square&logo=githubactions&logoColor=FF8C00) |
| **Testing** | ![PyTest](https://img.shields.io/badge/PyTest-Unit_%26_AppTest-FF8C00?style=flat-square&logo=pytest&logoColor=white) ![HTTPX](https://img.shields.io/badge/HTTPX-ASGI_Tests-1A1A1A?style=flat-square) |
| **Governance** | ![SQLite](https://img.shields.io/badge/SQLite-Audit_%26_Logs-1A1A1A?style=flat-square&logo=sqlite&logoColor=FF8C00) ![SHA-256](https://img.shields.io/badge/SHA--256-Bundle_Verification-1A1A1A?style=flat-square) |

---

## Phase-Wise Project Progress

| Phase | Scope | Status | Details |
|---|---|---|---|
| **Phase 0** | Repository foundation, `params.yaml`, DVC/Makefile/pyproject | **Completed** | [`docs/PROJECT_STATUS.md`](docs/PROJECT_STATUS.md) |
| **Phase 1** | Mohler ASAG ingestion, grouped split, TF-IDF + RF (`0.3925` macro-F1), MLflow, `dvc repro` | **Completed** | [`reports/phase1/phase1_report.md`](reports/phase1/phase1_report.md) |
| **Phase 2** | GX validation, frozen B0 `v1.0.0` bundle, FastAPI `:8000`, Interview Studio `:8501`, Compose & GHCR | **Completed** | [`docs/phase2/final_evaluation_and_bundle.md`](docs/phase2/final_evaluation_and_bundle.md) |
| **Phase 3 (Person 3)** | Separate MLOps Control Center (`mlops_dashboard/` `:8502`), Compose `monitoring` profile, `.env.example`, CI/GHCR updates | **Completed (Local)** | [`docs/phase3/dashboard_and_devops.md`](docs/phase3/dashboard_and_devops.md) |
| **Phase 3 (Person 1)** | Model catalog, P3-C1/C2 candidates, promotion/rollback APIs, governance SQLite | **Implemented on PR #2 — Awaiting Integration** | Open PR `#2` (`phase-3-model-governance` -> `phase-3-integration`) |
| **Phase 3 (Person 2)** | Prediction logging, Evidently drift, Prometheus `/metrics`, Grafana dashboards, Studio redesign | **Implemented on PR #3 — Awaiting Integration** | Open PR `#3` (`phase-3-monitoring` -> `phase-3-integration`) |
| **Phase 3 (Runtime)** | Live Docker builds, full-stack startup, W&B multi-model retrieval | **Blocked Locally** | Docker daemon stopped locally; W&B credentials not provisioned on this host |
| **Phase 4** | Automated drift-triggered retraining & shadow rollout | **Planned** | Outside mandatory Phase 3 scope per `INTEGRATION_SPEC.md` |
| **Phase 5** | Full fairness, bias, and compliance dossier | **Planned** | [`docs/governance/README.md`](docs/governance/README.md) |

---

## Phase 3 MLOps Control Center

![MLOps Control Center Preview](docs/assets/dashboard_preview.svg)

Built with Streamlit in [`mlops_dashboard/`](mlops_dashboard/README.md) on port **`8502`**, strictly separated from the candidate-facing Interview Studio (`8501`) and performing zero local model loading:

- **Server-Side Access Gate:** Fails closed if `MLOPS_ADMIN_TOKEN` or `MLOPS_DASHBOARD_ACCESS_TOKEN` is missing, blank, or identical; verifies gate login in constant time (`hmac.compare_digest`).
- **System Overview:** Queries `GET /health`, `GET /model/info`, and `GET /models/active`, surfacing degraded-mode readiness and reviewed model limitations.
- **Model Registry & Evaluation:** Consumes `GET /models` and `GET /models/evaluation`, displaying approval/local availability, per-class metrics, canonical `4x4` confusion matrices, W&B run links, and `N/A` for null metrics.
- **Promotion & Rollback:** Executes `POST /models/promote` and `POST /models/rollback` with explicit confirmation checkboxes, `1..500` character justification reasons, `expected_active_version` concurrency checks, and `null` recovery support.
- **Monitoring, Prediction Logs & Simulations:** Consumes `GET /monitoring/status`, `GET /monitoring/history`, paginated `GET /monitoring/predictions`, `POST /monitoring/run-normal`, `POST /monitoring/induce-drift` (all 5 scenarios), `GET /monitoring/runs/{run_id}`, and confirmation-guarded `POST /monitoring/reset`.
- **Governance & Audit Trail:** Paginated, filterable `GET /governance/audit` log plus sidebar links to Grafana, Prometheus, W&B, and FastAPI Swagger.

*(When connected to the current Phase 2 backend prior to merging PR #2 and PR #3, unmerged Phase 3 endpoints cleanly display `HTTP 404` / unavailable-endpoint notices without fabricating data.)*

---

## Docker Architecture

Defined in [`compose.yaml`](compose.yaml) and [`compose.ghcr.yaml`](compose.ghcr.yaml) with loopback-only host bindings, `no-new-privileges:true`, `cap_drop: ALL`, and non-root container users (`UID 10001`):

| Service | Host Port | Profile | Purpose | Persistence / Mounts |
|---|---:|---|---|---|
| `backend` | `127.0.0.1:8000` | default | FastAPI inference & admin API (`1` worker) | `COMPOSE_MODEL_BUNDLE` (`:ro,Z`), `governance_data`, `monitoring_data` |
| `frontend` | `127.0.0.1:8501` | default | Interview Studio UI (no admin tokens) | Stateless |
| `mlops-dashboard` | `127.0.0.1:8502` | default | Admin Control Center (depends on healthy `backend`) | Stateless |
| `prometheus` | `127.0.0.1:9090` | `monitoring` | Metrics scraper (`prom/prometheus:v2.55.1`) | `prometheus_data` |
| `grafana` | `127.0.0.1:3000` | `monitoring` | Dashboards (`grafana/grafana:11.3.1`, auth required) | `grafana_data` |

- **Environment configuration:** Copy [`.env.example`](.env.example) to `.env` (never commit `.env`).
- **Monitoring profile:** `prometheus` and `grafana` are gated under `--profile monitoring` until Person 2's `monitoring/` configuration directory from PR #3 is merged into `phase-3-integration`.
- **GHCR override:** `docker compose -f compose.yaml -f compose.ghcr.yaml ...` switches `backend`, `frontend`, and `mlops-dashboard` to `ghcr.io/<owner>/<repo>/<component>:sha-<40-char-sha>` images (`build: !reset null`).

---

## Quick Start

### 1. Clone & Create Environment

```bash
git clone https://github.com/likith1109/MLOps.git
cd MLOps
python3.11 -m venv .venv
source .venv/bin/activate
```

### 2. Install Dashboard Dependencies & Configure Secrets

```bash
pip install -r mlops_dashboard/requirements-dev.txt
cp .env.example .env
# Edit .env with distinct MLOPS_ADMIN_TOKEN and MLOPS_DASHBOARD_ACCESS_TOKEN values
```

### 3. Retrieve Private Model Bundle (Required for Live Inference)

```bash
# Option A: Verified private handoff ZIP (see docs/phase2/teammate_handoff.md)
# sha256sum artifacts/phase2/b0-inference-v1.0.0-private-handoff.zip
# Expected: d1c6fa30fb65429f94f75b3f8231eda1424dcce37605ba77b0b0c4751c53840f

# Option B: Private W&B Registry (requires authorized account; see docs/phase2/model_retrieval.md)
pip install -r requirements-model-retrieval.txt
python src/models/retrieve_model.py
```

### 4. Start Services

**Local Python processes (backend + dashboard):**

```bash
export INTERVIEW_MODEL_BUNDLE="$PWD/artifacts/phase2/private-handoff/bundle"
export BACKEND_URL="http://127.0.0.1:8000"
export MLOPS_ADMIN_TOKEN="<your-admin-token>"
export MLOPS_DASHBOARD_ACCESS_TOKEN="<your-separate-gate-token>"

python -B src/api/app.py
python -B -m streamlit run mlops_dashboard/app.py --server.address 127.0.0.1 --server.port 8502
```

**Docker Compose (requires running Docker daemon and verified `COMPOSE_MODEL_BUNDLE`):**

```bash
export COMPOSE_MODEL_BUNDLE=artifacts/phase2/private-handoff/bundle
export MLOPS_ADMIN_TOKEN="<your-admin-token>"
export MLOPS_DASHBOARD_ACCESS_TOKEN="<your-separate-gate-token>"

docker compose -f compose.yaml config --quiet
docker compose -f compose.yaml up -d --wait --wait-timeout 120
# Optional monitoring profile:
docker compose -f compose.yaml --profile monitoring up -d
```

### 5. Run Tests & Shut Down

```bash
python -B -m pytest -c mlops_dashboard/pytest.ini mlops_dashboard/tests -v
python -B -m pytest -c frontend/pytest.ini frontend/tests
docker compose -f compose.yaml down
```

---

## Model Lifecycle

Per [`docs/phase3/INTEGRATION_SPEC.md`](docs/phase3/INTEGRATION_SPEC.md):

| `model_version` | `configuration_id` | Status on Current Branch |
|---|---|---|
| `1.0.0` | `B0` | Frozen Phase 2 Random Forest — **production-approved baseline** (reused test macro-F1 `0.3925`, accuracy `0.5901`) |
| `2.0.0` | `P3-C1` | Candidate model implemented on Person 1 PR #2 (demo-only switching target once merged) |
| `3.0.0` | `P3-C2` | Second candidate implemented on Person 1 PR #2 (kept ineligible for governance rejection demos) |

- **Production vs. Demonstration Isolation:** Production keeps `B0` (`1.0.0`) active with a separate production catalog and SQLite store; demonstration switching (`B0 -> C1 -> rollback B0`, rejecting unapproved `C2` with `409`) runs in an isolated demo environment with separate credentials and databases.
- **Immutable References:** Deployment identifiers pin exact W&B artifact versions and SHA-256 manifests—never `:latest`.

---

## Monitoring & Observability

Planned and implemented across [`docs/phase3/INTEGRATION_SPEC.md`](docs/phase3/INTEGRATION_SPEC.md) and Person 2's open PR #3 (`phase-3-monitoring`):
- **Prediction Logging:** Privacy-safe SQLite metadata (`prediction_id`, `timestamp`, `model_version`, `predicted_quality`, `latency_ms`, 6 model-independent lexical/length features, `source`, `scenario`, `ground_truth`) — zero raw text or PII stored.
- **Evidently AI Drift Detection:** Fixed training-cohort reference baselines (`data/processed/train.parquet`), `insufficient_data` (<30 samples) and `unavailable` states, plus 5 controlled drift scenarios (`short_answers`, `long_answers`, `unrelated_answers`, `vocabulary_shift`, `quality_distribution_shift`).
- **Prometheus & Grafana:** 17-metric Prometheus exposition contract (`/metrics`) and provisioned Grafana dashboards (`:3000`) integrated via `--profile monitoring` once PR #3 merges.

---

## Testing & Validation

Verified results executed on branch `phase-3-dashboard-devops`:

| Suite / Check | Command | Result | Notes |
|---|---|---|---|
| **MLOps Dashboard** | `python3 -B -m pytest -c mlops_dashboard/pytest.ini mlops_dashboard/tests -v` | **39 passed** | Config, API client, `AppTest` UI, Compose/CI checks, ASGI boundary |
| **Interview Frontend** | `python3 -B -m pytest -c frontend/pytest.ini frontend/tests` | **37 passed, 1 skipped** | `test_verified_bundle_frontend_prediction` skipped (private bundle absent) |
| **Non-Bundle Core Tests** | `python3 -B -m pytest -o addopts="" -ra -q tests/test_split.py tests/test_features.py tests/test_model_retrieval.py` | **39 passed** | Training/GX/bundle tests require isolated `.venv-experiments`/`.venv-gx`/bundle |
| **Compose Validation** | `docker-compose -f compose.yaml ... config --quiet` | **Passed** | Default, `--profile monitoring`, `compose.backend.example.yaml`, `compose.ghcr.yaml` |
| **Docker Daemon & Builds** | `docker info` | **Blocked locally** | Docker Desktop daemon not running on this host; container builds/up unverified locally |

---

## Repository Structure

```text
MLOps/
├── .env.example                 # Non-secret environment variable template
├── .dockerignore                # Deny-by-default build context allowlist
├── .github/workflows/
│   ├── frontend-ci.yml          # Frontend CI: tests, Compose checks, container smoke checks
│   └── ghcr-delivery.yml        # Main-only source-only GHCR image publishing
├── compose.yaml                 # Local stack (backend, frontend, mlops-dashboard, monitoring profile)
├── compose.ghcr.yaml            # GHCR sha-tagged image deployment override
├── dvc.yaml / dvc.lock          # 7-stage DVC pipeline & pinned hashes
├── params.yaml                  # Centralized Phase 1 & Phase 2 hyperparameters/paths
├── configs/config.yaml          # Global logging & MLflow defaults
├── src/
│   ├── api/                     # FastAPI inference service (app.py, model_runtime.py, Dockerfile)
│   ├── data/                    # Mohler ingestion, preprocessing, grouped split, GX validation
│   ├── evaluation/              # Metrics & confusion matrix plotting
│   ├── features/                # TF-IDF, length & reference-similarity transformers
│   ├── inference/               # Frozen B0 BundlePredictor wrapper
│   ├── models/                  # Phase 1 training & Phase 2 validation/bundle/retrieval scripts
│   └── utils/                   # Shared YAML/SHA-256 helpers & W&B tracking
├── frontend/                    # Interview Studio Streamlit app (:8501), Dockerfile, tests/
├── mlops_dashboard/             # MLOps Control Center Streamlit app (:8502), Dockerfile, tests/
├── docs/
│   ├── assets/                  # Redesigned dark-futuristic SVG illustrations
│   ├── dataset/                 # Mohler ASAG spec, collection & faculty dossier
│   ├── phase2/                  # Validation, B0 bundle, FastAPI, W&B & GHCR docs
│   └── phase3/                  # INTEGRATION_SPEC.md & dashboard_and_devops.md
├── reports/                     # Phase 1 evaluation report, metrics.json & figures
└── tests/                       # Phase 1 & Phase 2 automated test suites
```

---

## Security & Privacy

- **Fail-Closed Secrets:** `MLOPS_ADMIN_TOKEN` and `MLOPS_DASHBOARD_ACCESS_TOKEN` must be provided separately at runtime via `.env` / environment variables; neither is ever defaulted, logged, or rendered in browser HTML/JS.
- **Privilege Separation:** The candidate-facing `frontend` container never receives administrative tokens.
- **No Raw Text Telemetry or Private Artifacts in Git:** `.gitignore` and `.dockerignore` exclude `.env*`, `data/`, `models/*.joblib`, `artifacts/`, `wandb/`, `mlruns/`, and `runtime/`.
- **Non-Root Containers & Loopback Bindings:** Containers run as UID `10001` with `no-new-privileges:true` and `cap_drop: ALL`, bound strictly to `127.0.0.1`.

---

## Contributors & Academic Context

- **Course:** `AI252TA` — Machine Learning Operations (Semester V)
- **Team Workstreams (Phase 3):**
  - **Person 1:** Model training, W&B Registry, model runtime & governance (`phase-3-model-governance`, PR `#2`)
  - **Person 2:** Prediction logging, Evidently drift, Prometheus/Grafana & Interview Studio (`phase-3-monitoring`, PR `#3`)
  - **Person 3:** MLOps Control Center, Docker Compose, GHCR & CI/CD (`phase-3-dashboard-devops`)
- **License:** [MIT License](LICENSE)
