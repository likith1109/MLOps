> Historical troubleshooting record. The operator subsequently confirmed successful live initialization and scraping. See [final integration verification](FINAL_INTEGRATION_VERIFICATION.md) for the current portable procedure and evidence boundaries.

# Local phase3demo monitoring initialization

## Cause and scope

Worktree: `~/MLOps-phase3-demo`, branch `phase3-local-demo`. The previous uncommitted authenticated metrics-router repair is preserved.

The confirmed empty `MLOPS_MONITORING_PARAMS` makes the app skip `MonitoringBinding` construction. Consequently the repaired root `/metrics` dependency has no exporter and returns authenticated **503**, while `/monitoring/status` is never mounted and returns **404**. Root `params.yaml` contains only the feature-schema setting and cannot serve as the complete monitoring policy. The existing workstation demo YAML additionally uses host-relative input and `/tmp` output paths, which are unsuitable for persistent container monitoring.

This fix supplies an explicit complete local deployment policy, an approved input mount, and private persistent storage. It does not change the app/router/inference implementation, root params, shared Compose, Dockerfile, production model approval, governance databases, secrets or the original `~/MLOps` directory.

## Reviewed configuration and provenance

`configs/phase3-local-demo/params.yaml` contains the store, schema, reference, drift, simulation and metrics sections required by the actual loaders. It derives the monitoring policy from the reviewed component demo configuration, not test fixtures.

Actual read-only verification:

- Training source: the absolute approved file in `PHASE3_TRAINING_SOURCE`.
- SHA-256: `f8918ad16e914f231c979144282e02e3326b83207b75b038d1ec9a7d6db6a894`, matching root `phase2_experiments.train_sha256`.
- Parquet metadata: **1,561 training rows**, all eight agreed columns. No rows, raw answers or human-score values were printed or modified.
- The copied model manifest in the private bundle in `PHASE3_MODEL_COPY` matches root `phase2_api.expected_manifest_sha256`. The existing frozen loader verified the real B0 bundle during local application validation; no model file was changed.

The host preparation helper independently checks the deployment dataset pin against the repository approval, verifies the original data bytes and B0 manifest, and stages an identical **0600** copy in the isolated worktree's ignored `runtime/phase3demo-input/` directory (**0700**). The original dataset and model are read only. Only the staged input receives a private Docker/SELinux bind label, avoiding a relabel of the original Phase 2 dataset. Neither the dataset nor private reference artifacts enter Git or the image build context; `.gitignore` and the deny-by-default `.dockerignore` already exclude them.

The complete training cohort retains the existing deterministic grouped selection, vocabulary construction, schema-1.0.0 features and checksum checks. `MonitoringBinding` constructs the fixed input reference and binds it to the **actual captured runtime version and manifest digest**. The local policy explicitly leaves `reference_bindings: {}`: no human labels or guessed categories are substituted for model prediction distributions. Data-drift monitoring works; prediction-distribution drift is honestly `unavailable` until actual same-cohort, same-model predictions are provisioned through Person 1's reviewed reference process. This is not a blocker for initialization, authenticated exposition or Prometheus scraping.

The existing assessor persists private immutable reference/evidence artifacts into the reference volume during assessment. Reference identities are reproducible and remain separate from live/user/simulation windows; no live traffic updates the fixed baseline.

## Container paths and permissions

The canonical override is `configs/phase3-local-demo/compose.override.yaml`. A matching copy is installed at the existing `/tmp/phase3demo.override.yaml`.

| Purpose | Container path | Mount/access |
| --- | --- | --- |
| Complete monitoring policy | `/etc/interview-monitoring/params.yaml` | read-only bind from this worktree |
| Verified train input | `/runtime/monitoring-input/phase3demo/train.parquet` | `monitoring_inputs` named volume, **read-only in backend** |
| SQLite | `/runtime/monitoring/phase3demo/predictions.sqlite3` | existing project-scoped `monitoring_data` volume; private leaf 0700, DB created 0600 |
| References/evidence | `/runtime/monitoring/phase3demo/references` | same persistent monitoring volume, private directory 0700 |

The backend override sets **literal nonempty** `MLOPS_MONITORING_PARAMS`, `MLOPS_MONITORING_DB` and `MLOPS_REFERENCE_DIR` values for those paths. The base Compose empty default cannot override them. Existing backend image tag, private model read-only mount, governance mount, credentials and isolated port bindings are preserved.

An explicit, short-lived `monitoring-setup` service prepares only new private monitoring/input leaves. It uses the newly built backend image, no network, no model/governance mounts and no administrator credential. It runs as root solely for narrow ownership setup with `cap_drop: ALL`, `cap_add: CHOWN,DAC_OVERRIDE`, and `no-new-privileges`. It does not run a server or become a sixth persistent service.

Its target UID/GID use the **same** `COMPOSE_BACKEND_UID`/`COMPOSE_BACKEND_GID` values and defaults as the non-root backend. It verifies the staged input checksum again before installing the input file. The backend sees the input volume read-only. Named volumes automatically use the `phase3demo` project namespace; no external or Phase 2 volume name is specified.

Preparation is idempotent for an identical private input and correct existing ownership. It rejects changed checksums, symlinks, escaping volume paths, root runtime UID, and existing wrong ownership/permissive modes. It never recursively chmods/chowns a volume or overwrites a different dataset. Existing monitoring/governance state is not reset or deleted. If an old private leaf has unexpected ownership, stop and inspect that exact path rather than broadening permissions.

No Dockerfile change is needed: its existing `COPY src/monitoring/` and source allowlist already package the setup helper. The reviewed config and input are runtime mounts; the verified dataset stays out of the image.

## Checks actually performed

1. Approved source checksum, Parquet metadata, B0 manifest checksum and staged-copy checksum matched. The staged copy is mode 0600 and ignored by Git.
2. All monitoring settings loaders accepted the complete deployment configuration.
3. Client-side Compose validation passed with both monitoring profiles using **`config --quiet`**, without printing resolved environment values or secrets. The Docker daemon was not needed for that check.
4. **335 monitoring/prediction-handoff tests passed** (including nine new deployment/file-permission tests). Synthetic bytes appear only in explicitly labeled temporary file-operation unit tests, never in the deployment reference.
5. Ruff for the monitoring source/tests, Python compilation, `pip check` and `git diff --check` passed. The previous app/binding's unrelated existing C901 findings are unchanged; this task adds no edits there.
6. A separate local app validation used the **real private B0**, the **actual verified 1,561-row training input**, actual feature construction, existing app inference and real SQLite/Prometheus collection with temporary isolated monitoring/governance state. It observed:
   - model version **1.0.0**, model ready;
   - unauthenticated monitoring and metrics rejected with 401;
   - authenticated `/monitoring/status`: **200**;
   - authenticated `/metrics`: **200**, monitoring readiness **1**;
   - one real example prediction returned **Excellent**, one logged/observed prediction;
   - runtime-bound reference ID `08ff53cdd9ed0df479f76ff89e200b9ce6a8982e665eb91d588381360cb484f8`;
   - data drift **insufficient_data** for the one-observation window, prediction drift **unavailable** without model-specific class reference predictions. No performance score was invented.

This local check used no mock predictor and no synthetic reference. Its random local test credential was never printed, reused as a deployment credential or stored in configuration. Temporary state was removed after validation; no live governance or production model state was opened or changed.

**Live Docker verification remains blocked:** this process cannot access the Docker socket, even outside the sandbox. No image rebuild, setup container or backend recreation was executed here. The running Prometheus target is not claimed UP until the operator runs the commands below and verifies it.

## Exact operator commands

Use the **same existing demo environment and credentials** used to launch `phase3demo`, including its model bundle path/copy and backend UID/GID. Do not regenerate credentials or source placeholder secrets. If Docker requires sudo, use the previously approved local access method while preserving the required environment; do not change Docker socket permissions or paste secret values into arguments/chat.

```bash
cd ~/MLOps-phase3-demo
test "$(git branch --show-current)" = phase3-local-demo

# Read/verify originals, stage a private local copy, install the reviewed override.
/tmp/person2-m2-venv/bin/python -B src/monitoring/prepare_local_deployment.py \
  --params configs/phase3-local-demo/params.yaml --host

# Optional repeat of the real-model check; uses temporary local state, not Docker.
/tmp/person2-m2-venv/bin/python -B src/monitoring/validate_local_deployment.py \
  --params configs/phase3-local-demo/params.yaml

demo=(docker compose -p phase3demo -f compose.yaml \
  -f /tmp/phase3demo.override.yaml --profile monitoring --profile monitoring-setup)

"${demo[@]}" config --quiet

# Stop on any build/checksum/ownership error. Only the isolated backend is recreated.
"${demo[@]}" build backend &&
"${demo[@]}" run --rm --no-deps monitoring-setup &&
"${demo[@]}" up -d --no-deps backend
```

The setup container's `--rm` removes only that newly created one-shot container, not volumes. There is no `down`, prune, volume removal, governance reset or other-service recreation. Ports remain backend **18000**, Prometheus **19090**, frontend **18501**, admin dashboard **18502**, Grafana **13000**. Do not touch Phase 2's 8000/8501 services.

Verify health and authentication without exposing a token:

```bash
curl -fsS http://127.0.0.1:18000/health
curl -i http://127.0.0.1:18000/metrics
curl -i http://127.0.0.1:18000/monitoring/status

# Authenticated requests use the backend's already-configured credential in memory.
"${demo[@]}" exec -T backend python - <<'PY'
import json
import logging
import os
import urllib.request
from prometheus_client.parser import text_string_to_metric_families
from src.api.app import read_settings
logging.basicConfig(level=logging.INFO)
base = f'http://127.0.0.1:{read_settings().port}'
for path in ('/monitoring/status', '/metrics'):
    request = urllib.request.Request(base + path, headers={
        'Authorization': 'Bearer ' + os.environ['MLOPS_ADMIN_TOKEN'],
    })
    with urllib.request.urlopen(request, timeout=10) as response:
        body = response.read().decode()
        assert response.status == 200
        if path == '/metrics':
            families = list(text_string_to_metric_families(body))
            assert any(family.name == 'interview_monitoring_ready' for family in families)
            logging.info('%s: HTTP 200, valid metric families=%d', path, len(families))
        else:
            result = json.loads(body)
            logging.info('%s: HTTP 200, version=%s, data status=%s',
                         path, result['model_version'], result['data_drift_status'])
PY

# Wait for the normal 5-second scrape, then inspect the actual demo target.
curl -fsS 'http://127.0.0.1:19090/api/v1/targets'
curl -fsSG 'http://127.0.0.1:19090/api/v1/query' \
  --data-urlencode 'query=up{job="interview-backend"}'
```

Success requires model readiness and continued real `/predict`, both authenticated monitoring endpoints returning 200, and Prometheus reporting `health: up`, empty `lastError`, and `up=1`. Prometheus already supplies Bearer authentication from `/run/secrets/mlops_admin_token`; that mechanism/configuration is unchanged. If backend authentication succeeds but scraping returns 401, inspect the existing mounted secret's readability/equality without printing it. If initialization still fails, inspect the isolated backend's sanitized startup logs and verify the setup job succeeded with the same UID/GID as backend.

## Files in this task

New public files:

- `configs/phase3-local-demo/params.yaml`
- `configs/phase3-local-demo/compose.override.yaml`
- `src/monitoring/prepare_local_deployment.py`
- `src/monitoring/validate_local_deployment.py`
- `tests/monitoring/test_local_deployment.py`
- `docs/phase3/LOCAL_DEMO_MONITORING_SETUP.md`

Updated isolated external configuration: `/tmp/phase3demo.override.yaml` (same content as the canonical override).

Private generated input: `runtime/phase3demo-input/train.parquet` (ignored, 0600; original source unchanged). Validation creates/removes only private temporary state under `runtime/phase3demo-validation/`. Existing uncommitted router-fix files from the previous task remain intact. No shared branch, original-worktree file, secret, model file, approval or running container was changed.
