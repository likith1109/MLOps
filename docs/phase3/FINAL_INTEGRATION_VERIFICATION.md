# Final Phase 3 local integration verification

Verification date: December 2, 2026. Scope: isolated `MLOps-phase3-demo` worktree, branch `phase3-local-demo`; integration PR targets `phase-3-integration`. No production approvals, model files, original repository files, or active Docker services were changed during this final verification.

## Evidence and remaining gates

- [x] Independently read live FastAPI `/health`: HTTP 200, `model_ready: true`.
- [x] Independently read Prometheus targets: `http://backend:8000/metrics`, health `up`, empty `lastError`; `up{job="interview-backend"}=1`.
- [x] Independently read real exported gauges: active model `1.0.0`, monitoring readiness `1`; normal and drift simulation windows each contain **100** samples. Normal: **0/6** drifted features, overall data drift `0`. Shifted: **4/6**, overall data drift `1`. The operator identified that shifted job as `unrelated_answers`; the public metrics identify its source as `simulation_drift`, not its scenario. No new simulation was submitted here.
- [x] Independently read Grafana `/api/health`: database `ok`, version `11.3.1`. Dashboard provisioning/browser operation and five-container health were confirmed by the operator; this process cannot inspect Docker or authenticate into Grafana's UI.
- [x] Operator confirmed authenticated `/monitoring/status` and `/metrics` HTTP 200 and real `/predict`. This process also exercised both protected endpoints and real B0 prediction in a **separate native application check**, with actual verified training input and temporary SQLite/reference state.
- [x] Separate **native**, loopback-only governance rehearsal on documented port **8001** used the existing `src/api/demo.py`, a new demo database at the configured `phase3_governance.demo_database`, and a private **B0-only inventory catalog** (`scope=demo`, no candidate rows). It used a random distinct credential, no Registry writes and no production monitoring. Real results: unauthenticated `/models` **401**, only approved B0 **1.0.0** listed, real prediction **Excellent / 1.0.0**, absent C1 request **404 / not_found**, one real failed-transition audit entry. B0 and that audit entry survived stopping/restarting this process. The process is stopped; private state remains ignored. An absent-candidate 404 is **not** evidence of an unapproved-candidate 409.
- [ ] Full C1/C2 governance demonstration: **blocked**. No private `2.0.0` or `3.0.0` candidate manifests or reviewed catalogs were found in the available private-model roots or this worktree's Phase 3 artifacts. The available monitoring interpreter also lacks the pinned candidate encoder stack (Torch, Transformers, Sentence Transformers, XGBoost). No candidate was invented, activated or assigned approval. C1 activation, C1 persistence, C2 rejection and rollback to B0 therefore remain unverified live. Existing component tests cover the rejection contract; the real-candidate lifecycle test retains its explicit missing-catalog skip.
- [x] No Docker rebuild/restart was performed: Docker socket access is denied. Existing `phase3demo` ports, containers, networks and volumes remain untouched. Live scraping was verified through HTTP, independently of daemon access.

The drift evidence concerns controlled **input feature distributions**, not prediction drift, model accuracy or real-world performance. The local policy has no invented class-distribution reference: prediction drift remains unavailable until Person 1 provisions actual manifest-bound reference predictions.

## Why the 404 and 503 failures happened

The application mounted inference and management routers but omitted the existing metrics router. The repair registers **that router once** in the authoritative app and resolves its exporter from the current monitoring lifespan binding. Authentication runs first. Missing monitoring yields authenticated 503 instead of a hidden route or unauthenticated data; optional vendor imports remain lazy. Existing inference counters, captured-runtime attribution, readiness and version notifications are preserved.

The second failure was configuration: `MLOPS_MONITORING_PARAMS` defaulted to empty, so no monitoring binding or monitoring routes initialized. Root `params.yaml` only supplied the feature schema. The complete local deployment policy supplies the actual approved training input, drift/simulation/metrics settings and private persistent paths. It does not alter the shared Compose defaults, backend image recipe, frozen inference, or governance approvals.

Prometheus already uses `authorization.type: Bearer` with `/run/secrets/mlops_admin_token`, supplied from the **same** administrator token as the backend. Keep this mechanism. Do not put credentials in YAML, URLs, command arguments, screenshots or Git. Successful live scraping proves the currently running credential path is compatible; this agent did not read its value.

## Portable private setup

Public deployment inputs:

- `configs/phase3-local-demo/params.yaml`: complete reviewed policy, independently pinned training checksum, schema `1.0.0`, fixed vocabulary/reference generation and actual-runtime binding.
- `configs/phase3-local-demo/compose.override.yaml`: canonical reusable override; **use this Git-tracked file directly**, rather than relying on `/tmp/phase3demo.override.yaml`.
- `configs/phase3-local-demo/environment.example`: sanitized placeholders, isolated ports and dashboard links; not usable credentials.

Required private inputs: an authorized copy of B0's verified bundle and Mohler **training** Parquet. Expected training SHA-256 is `f8918ad16e914f231c979144282e02e3326b83207b75b038d1ec9a7d6db6a894` (1,561 rows), also independently approved in root params. The helper verifies bytes before copying; it never substitutes fixtures/test data. B0 manifest must match root `phase2_api.expected_manifest_sha256`; the existing loader verifies its complete artifact inventory before deserialization. Acquire missing artifacts through the private retrieval procedure in [the lifecycle handoff](PERSON3_MODEL_LIFECYCLE_HANDOFF.md), with read-only Registry access. Do not give serving/demo processes alias-write credentials.

From the isolated worktree, create a **private file outside Git** and provision independent real credentials there. Existing operators must reuse the current secrets and private bundle copy, not rotate them for cleanup:

```bash
umask 077
export PHASE3_ENV_FILE=/absolute/private/location/phase3demo.env
test ! -e "$PHASE3_ENV_FILE" && cp configs/phase3-local-demo/environment.example "$PHASE3_ENV_FILE"
chmod 600 "$PHASE3_ENV_FILE"
# Edit privately: absolute PHASE3_TRAINING_SOURCE and PHASE3_MODEL_COPY,
# existing backend UID/GID, independent admin/dashboard/Grafana secrets.
# Never run with REPLACE_WITH placeholders; do not enable shell tracing.
set -a
. "$PHASE3_ENV_FILE"
set +a
```

Use Python 3.11 in a separate monitoring environment with `requirements-api-test.txt` and `requirements-phase3-monitoring.txt`; keep the frozen Phase 2 inference environment separate. Set `PHASE3_PYTHON` to that interpreter, for example:

```bash
python3.11 -m venv /tmp/phase3-monitoring-venv
export PHASE3_PYTHON=/tmp/phase3-monitoring-venv/bin/python
"$PHASE3_PYTHON" -m pip install -r requirements-api-test.txt -r requirements-phase3-monitoring.txt
"$PHASE3_PYTHON" -B src/monitoring/prepare_local_deployment.py \
  --params configs/phase3-local-demo/params.yaml --host
"$PHASE3_PYTHON" -B src/monitoring/validate_local_deployment.py \
  --params configs/phase3-local-demo/params.yaml
```

The helper stages an identical 0600 file under ignored `runtime/phase3demo-input/` (0700). It reads the originals without changing or SELinux-relabeling them. For legacy compatibility it also installs the reviewed override in `/tmp`; the startup commands below do not require that copy. Host paths are supplied through environment placeholders and fail closed when missing/nonabsolute.

## Reproducible Docker launch and safe recovery

Run from the isolated worktree root with the correct private environment file. Compose must support `!override` (2.24.4+). First validate without printing resolved secrets:

```bash
demo=(docker compose --env-file "$PHASE3_ENV_FILE" -p phase3demo \
  -f compose.yaml -f configs/phase3-local-demo/compose.override.yaml \
  --profile monitoring --profile monitoring-setup)
"${demo[@]}" config --quiet
```

On the **already healthy stack**, no launch/recreation is required. When an authorized backend update is needed, this sequence touches only the backend and a new one-shot setup container:

```bash
"${demo[@]}" build backend &&
"${demo[@]}" run --rm --no-deps monitoring-setup &&
"${demo[@]}" up -d --no-deps backend
```

For a **new isolated deployment only**, build the three local application images and start the supported services after preparing inputs:

```bash
"${demo[@]}" build backend frontend mlops-dashboard &&
"${demo[@]}" run --rm --no-deps monitoring-setup &&
"${demo[@]}" up -d backend frontend mlops-dashboard prometheus grafana
```

Setup has no network, credentials, model or governance mounts. Root is used only for create-only private monitoring leaves, with dropped capabilities except CHOWN/DAC_OVERRIDE; the backend remains nonroot with the configured UID/GID. Existing wrong ownership, unsafe symlinks or changed data fail closed, never trigger recursive chmod/chown. SELinux `:ro,Z` applies to the dedicated model copy/config/staged input; backend training volume is read-only. Do not bind/relabel the original Phase 2 artifacts. Monitoring state persists in project-scoped `monitoring_data`; verified input in `monitoring_inputs`; governance remains in its separate existing volume. SQLite sidecars need writable private state directories.

If Docker requires interactive sudo, use the operator's approved access workflow and private environment file. Do not change socket permissions. Never use reset, prune, volume removal or orphan cleanup. To pause a rehearsal safely, use `"${demo[@]}" stop` only when explicitly intended, then `start` to retain all state; this final verification did not execute those commands.

## Live verification commands

Ports: API **18000**, Interview Studio **18501**, administrative dashboard **18502**, Prometheus **19090**, Grafana **13000**, all loopback-bound. Phase 2's ports are unchanged.

```bash
curl -fsS http://127.0.0.1:18000/health
curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:18000/metrics # 401
curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:18000/monitoring/status # 401
```

Use the secret **in memory**, never as a curl argument. With the private environment already exported, this checks protected routes and makes one real inference request (normal telemetry side effect; no governance change):

```bash
"$PHASE3_PYTHON" -B - <<'PY'
import json, logging, os, urllib.request
from prometheus_client.parser import text_string_to_metric_families
from src.utils.phase2_common import load_params
logging.basicConfig(level=logging.INFO)
base = 'http://127.0.0.1:18000'
for path in ('/monitoring/status', '/metrics'):
    req = urllib.request.Request(base + path, headers={
        'Authorization': 'Bearer ' + os.environ['MLOPS_ADMIN_TOKEN']})
    with urllib.request.urlopen(req, timeout=15) as response:
        payload = response.read().decode()
        assert response.status == 200
        if path == '/metrics':
            assert list(text_string_to_metric_families(payload))
        logging.info('%s HTTP %s', path, response.status)
req = urllib.request.Request(base + '/predict',
    data=json.dumps(load_params()['phase2_api']['example_request']).encode(),
    headers={'Content-Type': 'application/json'})
with urllib.request.urlopen(req, timeout=15) as response:
    result = json.load(response)
    assert result['model_version'] == '1.0.0'
    logging.info('Real prediction version=%s quality=%s', result['model_version'], result['predicted_quality'])
PY
curl -fsS http://127.0.0.1:19090/api/v1/targets
curl -fsSG http://127.0.0.1:19090/api/v1/query \
  --data-urlencode 'query=up{job="interview-backend"}'
curl -fsSG http://127.0.0.1:19090/api/v1/query \
  --data-urlencode 'query=interview_drifted_features'
curl -fsSG http://127.0.0.1:19090/api/v1/query \
  --data-urlencode 'query=interview_monitoring_sample_size'
curl -fsS http://127.0.0.1:13000/api/health
```

Expect target UP, empty scrape error and `up=1` after the normal five-second scrape. Grafana uses provisioned real Prometheus series; choose `simulation_normal` / `simulation_drift` to view controlled runs. A missing/insufficient user window must not be described as confirmed no drift. Inspect sanitized backend startup logs if authenticated endpoints return 503; never dump container environment or full Compose configuration.

## Complete governance demo: prerequisite-gated handoff

Person 1 supplies the integrity-verified C1/C2 bundles, their exact pinned encoder requirements and **reviewed demo catalog**. Person 3 provides isolated candidate mounts/container packaging if Docker is used. The existing retrieval instructions verify Registry/archive/manifest/file identities; serving does not need retrieval credentials. Do not generate substitute candidate rows, guessed evaluation metrics or approvals just to unblock this presentation.

The existing demo launcher reads loopback host/port and **separate demo database** from root `phase3_governance`; current values are `127.0.0.1:8001` and `artifacts/phase3/demo/governance.sqlite3`. That database now contains this B0-only rehearsal's real rejection audit. Review it before reuse; do not delete/reset it. It is not the active Docker governance database. The demo launcher rejects a production-scoped catalog and a database overlapping production. Keep Registry sync disabled. Supply a distinct demo credential privately, not the `phase3demo` administrator credential. Leave production monitoring disabled for this process; use `MLOPS_DEMO_MONITORING_PARAMS` only after separately preparing demo-scoped references/state under its documented isolation root.

After all prerequisites are supplied, the supported launch path is:

```bash
# In a separate shell/environment with a distinct privately provisioned demo token.
# Set INTERVIEW_MODEL_BUNDLE to verified B0; INTERVIEW_MODEL_CATALOG remains empty.
# Set PHASE3_DEMO_CATALOG to the absolute reviewed demo-catalog.json.
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2
export MLOPS_ADMIN_SERVICE_ID=phase3-isolated-governance-demo
export MLOPS_MONITORING_PARAMS= MLOPS_DEMO_MONITORING_PARAMS=
"$PHASE3_PYTHON" -B src/api/demo.py "$PHASE3_DEMO_CATALOG"
```

Use authenticated `/models`, `/models/active`, `/models/evaluation`, `/governance/audit` on **8001 only**. Exact transition bodies: promote C1 at `/models/promote` with `{"model_version":"2.0.0","expected_active_version":"1.0.0","reason":"Isolated approved demo"}`; reject C2 using version `3.0.0` and the **actual** current expected version (409 `model_not_approved` only if catalog lists it as candidate); rollback `/models/rollback` with `{"expected_active_version":"2.0.0","reason":"Restore isolated demo B0"}`. Before each transition inspect actual state. Verify real `/predict` versions, restart **only the separate demo process**, then read active target/audit. Stop it with Ctrl-C. Do not call any transition on port 18000. No C1 activation or rollback is claimed in this report.

## Regressions and review boundaries

Final command results are recorded below. Transport fixtures and synthetic file-operation fixtures exist only in component tests; deployment checks use actual verified private inputs. The full real-candidate test's missing-artifact skip is unchanged, not added to hide a failure.

- Monitoring/governance/runtime integration: **349 passed, 1 skipped** in the final combined run (including the **14** local-deployment cases). The skip requires the absent verified candidate catalog.
- Interview Studio/frontend integration: **55 passed**, including real private-B0 frontend/API checks, using the existing Streamlit interpreter read-only.
- Frozen inference-only FastAPI suite: **26 passed** in its separate API environment.
- Ruff monitoring source/tests: clean. Changed app/binding: clean with existing C901 findings excluded on the command line; unfiltered Ruff still reports the three unchanged baseline complexities (48/12/15). No lint policy was weakened.
- In-memory Python compilation: **41 files**; `pip check`: no broken requirements; canonical Compose `config --quiet`: passed without daemon access; `git diff --check`: passed.
- Troubleshooting: the first cross-environment run failed because a real-model wiring test lacked the private bundle override. Supplying the approved B0 path resolved it. Running the frozen API dependency-exclusion assertion in the monitoring environment then correctly failed on its required PyArrow installation; the complete API suite passed in its proper inference-only environment. Frontend collection initially lacked Streamlit in the monitoring environment and subsequently passed in the existing frontend interpreter. No test assertions were loosened and no packages were removed to conceal these environment differences.

Reproduce with verified B0 and dedicated interpreters (private environment already exported):

```bash
export INTERVIEW_MODEL_BUNDLE="$PHASE3_MODEL_COPY"
# Use an unused private local test DB, never the active Docker database.
export MLOPS_GOVERNANCE_DB="$PWD/runtime/final-test-governance.sqlite3"
"$PHASE3_PYTHON" -B -m pytest tests/monitoring \
  tests/test_phase3_prediction_handoff.py tests/test_phase3_governance_store.py \
  tests/test_phase3_registry_sync.py tests/test_phase3_model_management.py \
  tests/test_phase3_candidate_features.py tests/test_phase3_monitoring_wiring.py \
  -o addopts='' -p no:cacheprovider -q
"$PHASE3_API_PYTHON" -B -m pytest tests/test_api.py -o addopts='' -p no:cacheprovider -q
"$PHASE3_FRONTEND_PYTHON" -B -m pytest frontend/tests -o addopts='' -p no:cacheprovider -q
ruff check --no-cache src/monitoring tests/monitoring
ruff check --no-cache --ignore C901 src/api/app.py src/api/monitoring_binding.py
"$PHASE3_PYTHON" -m pip check
git diff --check
```

`PHASE3_API_PYTHON` must point to a separate interpreter installed from `requirements-api-test.txt` **without** monitoring/training extras. `PHASE3_FRONTEND_PYTHON` needs the existing frontend and API integration requirements. These commands do not install into or modify the original repository's environments.

Review the exact changed-file list with `git show --stat` on the integration commit. Changes comprise app metrics registration and binding deduplication; lazy authenticated metrics dependency; local params/Compose/environment templates; create-only setup/real validation helpers; metrics/application/deployment regressions; and the two historical troubleshooting records plus this final handoff. No shared Compose/Dockerfile/CI, model, frontend or production approval file is changed. Private data, references, model bundles and SQLite remain ignored and unstaged.
