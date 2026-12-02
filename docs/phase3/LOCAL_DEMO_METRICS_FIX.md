> Historical troubleshooting record. The operator subsequently confirmed successful live initialization and scraping. See [final integration verification](FINAL_INTEGRATION_VERIFICATION.md) for the current portable procedure and evidence boundaries.

# Isolated local-demo metrics routing fix

Scope: `<isolated-worktree>`, branch `phase3-local-demo`. The worktree was clean before editing. No original-worktree files, secrets, Compose files, model/inference files or containers were modified. No commit, push or merge was performed.

## Source fix

The existing `MonitoringBinding` constructed both monitoring and metrics routers, but `app.py` mounted them only after optional monitoring initialization succeeded. Unconfigured/failed monitoring could therefore hide `/metrics` entirely while `/health` and inference remained healthy.

The authoritative app now registers the existing `create_metrics_router()` during app construction. A FastAPI dependency resolves the current binding's **same** `MonitoringMetrics` instance at request time. No duplicate endpoint, exporter, prediction path or counter is implemented. `application.state.metrics_provider` exposes that dependency for supported test overrides.

- Missing/invalid administrator authentication: **401**, with Bearer challenge.
- Configured, initialized monitoring and valid authentication: **200**, existing Prometheus exposition and content type.
- No monitoring binding and valid authentication: **503 service_unavailable**, rather than a misleading 404 or fabricated healthy metrics.
- Optional Prometheus dependency loading stays lazy so the minimal inference environment can still import/start the app independently of telemetry.

The binding now contributes only its `/monitoring/*` router; the app owns the single root `/metrics` registration. Existing prediction completion/error hooks, runtime notifications, storage, durations and collector logic are preserved. Regression tests exercise prediction observation exactly once, one logged row, startup/runtime version reporting, repeated scrapes and repeated lifespan entry.

## Credential and live-state investigation

The actual isolated demo ports, confirmed from its override, are backend **18000**, Prometheus **19090**, frontend **18501**, dashboard **18502**, Grafana **13000**. Ports 8000/8501 belong to the preserved Phase 2 stack and must not be recreated or used as proof of the demo fix.

Read-only HTTP checks against the isolated demo observed:

- `http://127.0.0.1:18000/health`: 200, `model_ready: true`.
- `http://127.0.0.1:18000/metrics`: 404 on the currently running image.
- Demo OpenAPI: no `/metrics` or `/monitoring/*` routes.
- Prometheus target: `http://backend:8000/metrics`, `health: down`, `server returned HTTP status 404 Not Found`.

The **running** Prometheus `/api/v1/status/config` confirms:

```yaml
job_name: interview-backend
metrics_path: /metrics
scheme: http
scrape_interval: 5s
authorization:
  type: Bearer
  credentials_file: /run/secrets/mlops_admin_token
```

Its discovery file is `/etc/prometheus/targets/backend.yml`. The checked-in target is `backend:8000`. Compose supplies the Prometheus secret from the same `MLOPS_ADMIN_TOKEN` environment variable used by backend authentication. This is the compatible mechanism; no plaintext credential is required in scrape configuration.

No existing secret value was read, changed or printed. The actual mounted file's readability/content and equality with the backend's configured credential remain unverified because direct Docker access is denied, including outside the sandbox; `sudo -n docker ...` reports that a password is required. Do not change socket permissions, add a public metrics exemption or rotate the token as a workaround.

**The live Prometheus failure is not claimed fixed.** No backend rebuild/recreation could be performed. A missing/failed monitoring configuration may additionally need correction: the base Compose default for `MLOPS_MONITORING_PARAMS` is empty, and the port override does not set it. Registration makes that condition visible as authenticated 503; it does not substitute test data, fake observations or an unapproved config path.

## Validation

- **326 tests passed**: all monitoring tests plus the captured-runtime/prediction handoff tests. The new app-factory tests use the existing explicitly labeled predictor fixture and checksum-verified synthetic training fixtures in temporary storage; they are not real model results.
- After simplifying provider wiring, the affected **22 tests passed again**.
- Python compilation, `pip check`, and `git diff --check` passed.
- Ruff passes for the metrics modules and monitoring tests, and for all changed files with the existing C901 violations excluded on the command line (no project lint config was changed).
- Full changed-file Ruff still reports the same three pre-existing C901 violations, verified against HEAD: `create_app` complexity 48, its lifespan complexity 12, and `MonitoringBinding.__init__` complexity 15. This narrow fix does not refactor those unrelated control flows.
- Existing mounting-test setup now uses a FastAPI dependency override instead of adding a duplicate `/metrics` route. Its prediction-validation, authentication and successful exposition assertions are preserved. A new route-registration test uses public OpenAPI duplicate-operation warnings because the pinned FastAPI version stores included routers hierarchically.
- Real private-bundle API tests could not run from this worktree: the configured local bundle directory is unavailable. The running demo's healthy model was observed through HTTP, but it was not replaced or copied into the worktree.

Commands used from this worktree:

```bash
/tmp/person2-m2-venv/bin/python -B -m pytest \
  tests/monitoring tests/test_phase3_prediction_handoff.py \
  -o addopts='' -o cache_dir=/tmp/phase3-local-demo-pytest-cache -q
ruff check --no-cache src/monitoring tests/monitoring
ruff check --no-cache --ignore C901 \
  src/api/app.py src/api/monitoring_binding.py src/monitoring/metrics_routes.py \
  tests/monitoring/test_application_metrics.py tests/monitoring/test_metrics_routes.py
/tmp/person2-m2-venv/bin/python -B -m pip check
git diff --check
```

## Safe rebuild and live verification

Run these only from the isolated worktree, using the **unchanged demo environment/credentials** originally used to start `phase3demo`. Do not use placeholder secrets or dump resolved Compose environment/configuration. The existing override was verified to use the isolated backend image tag `interview-backend:phase3demo`.

```bash
cd ~/MLOps-phase3-demo
test "$(git branch --show-current)" = phase3-local-demo
: "${MLOPS_ADMIN_TOKEN:?Reload the existing demo environment without changing its secret}"

docker compose -p phase3demo -f compose.yaml \
  -f /tmp/phase3demo.override.yaml --profile monitoring build backend

docker compose -p phase3demo -f compose.yaml \
  -f /tmp/phase3demo.override.yaml --profile monitoring \
  up -d --no-deps backend
```

These commands select only this project's backend, preserve its volumes and do not restart Prometheus or Phase 2. No `down`, volume removal, prune or orphan cleanup is required. If Docker requires sudo, use your approved local access procedure while preserving the original demo environment; do not paste secrets into commands/chat.

Ensure `MLOPS_MONITORING_PARAMS` identifies the already approved, readable **container-side** monitoring params file and that its checksum-approved training reference and private storage mounts are available. Reuse existing configuration; do not point production/demo monitoring at synthetic test fixtures. If authenticated `/metrics` returns 503, inspect the demo backend's sanitized startup log and resolve this prerequisite before expecting scrape success. No unrelated Compose/reference-data change is supplied by this routing patch.

First verify unauthorized behavior and health on the isolated port:

```bash
curl -i http://127.0.0.1:18000/metrics
curl -fsS http://127.0.0.1:18000/health
```

Expected: 401 with Bearer challenge; health retains `model_ready: true`. Test authenticated exposition **without printing or putting the secret into command arguments** by making the request inside the backend using its existing environment:

```bash
docker compose -p phase3demo -f compose.yaml \
  -f /tmp/phase3demo.override.yaml --profile monitoring exec -T backend \
  python - <<'PY'
import os
import urllib.request
from prometheus_client.parser import text_string_to_metric_families
from src.api.app import read_settings
request = urllib.request.Request(
    f'http://127.0.0.1:{read_settings().port}/metrics',
    headers={'Authorization': 'Bearer ' + os.environ['MLOPS_ADMIN_TOKEN']},
)
with urllib.request.urlopen(request, timeout=10) as response:
    families = list(text_string_to_metric_families(response.read().decode()))
    assert response.status == 200
    assert any(family.name == 'interview_monitoring_ready' for family in families)
    print('Authenticated exposition: HTTP 200; valid metric families:', len(families))
PY
```

Finally inspect actual Prometheus target/query results after its normal five-second scrape interval:

```bash
curl -fsS 'http://127.0.0.1:19090/api/v1/targets'
curl -fsSG 'http://127.0.0.1:19090/api/v1/query' \
  --data-urlencode 'query=up{job="interview-backend"}'
```

Only a successful authenticated backend response **and** the actual Prometheus target becoming healthy with `up=1` establish the live fix. A subsequent single real website prediction should add one observation with the actual returned model version/class and one logged row; repeated scrapes must not increment prediction counts. If Prometheus reports 401 after backend authentication succeeds, check the mounted file's readability and that it contains the same unchanged token, without printing its value. Do not weaken authentication.

## Exact changed files

- `src/api/app.py`
- `src/api/monitoring_binding.py`
- `src/monitoring/metrics_routes.py`
- `tests/monitoring/test_application_metrics.py` (new)
- `tests/monitoring/test_metrics_routes.py` (dependency-override setup only)
- `docs/phase3/LOCAL_DEMO_METRICS_FIX.md` (new)
