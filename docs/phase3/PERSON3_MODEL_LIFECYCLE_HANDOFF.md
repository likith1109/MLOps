# Person 3 model lifecycle handoff

The existing public API and Person 2 prediction and notification interfaces remain in place. The Phase 3 source backend adds administrative model catalog, evaluation, activation, rollback and audit endpoints. Use the schemas in the [integration specification](INTEGRATION_SPEC.md) and the running backend's OpenAPI document.

## Admin and state

- Send `Authorization: Bearer <token>` from server-side dashboard code on each `/models` and `/governance/audit` call. Provision `MLOPS_ADMIN_TOKEN` and `MLOPS_ADMIN_SERVICE_ID` for the backend. Keep the dashboard-side user gate separate. Omit both from the interview frontend.
- Set `INTERVIEW_MODEL_CATALOG` to the reviewed read-only production catalog. Set `MLOPS_GOVERNANCE_DB` to a persistent writable SQLite path. Start at most one inference worker. The B0 mount remains configured through `INTERVIEW_MODEL_BUNDLE`.
- `GET /models/active` distinguishes the serving version from the persisted target. A missing or corrupt persisted release leaves readiness false. Recovery requires an explicit reviewed activation or eligible rollback.
- A promotion POST requires `model_version`, a nonblank `reason`, and `expected_active_version`. A rollback POST requires `reason` and `expected_active_version`. Use the current serving ID or null when no model is serving. A stale expected version returns 409. Catalog and manifest approval are both required for new production releases. Keep production at B0.
- Treat candidate storage as read-only and private. The B0 runtime preserves its existing requirements. The separate candidate/demo environment must also include the pinned encoder stack listed in the release requirements. Include the new Person 1 runtime and governance sources in the container and GHCR source allowlists during coordinated packaging. Existing Phase 2 images lack those modules and keep the legacy B0-only API. Setting governance environment variables on such an image fails at startup.
- A successful transaction records the audit row, active target, and any authorized Registry intent atomically before snapshot publication and monitoring notification. `registry_sync_status` is `not_configured` for the current catalogs. The optional production worker uses exact artifact references and digests, retains retries across restart, and sets `synced` only after rereading the remote alias. It is disabled for the demo. Leave `registry_sync_targets` empty until a production alias target is explicitly approved.

## Isolated demonstration

Generate the reviewed production and demo catalogs from the verified local artifacts. Both candidates remain experimental in their manifests and the production catalog. Only the demo catalog approves C1 for demonstration. C2 remains ineligible there to show governance rejection.

```powershell
$phase3 = './.venv-phase3/Scripts/python.exe'
& $phase3 -m pip install -r requirements-api-test.txt
& $phase3 -B src/models/phase3/prepare_catalogs.py phase3-20261201T120859Z
$run = 'artifacts/phase3/experiments/phase3-20261201T120859Z'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:OMP_NUM_THREADS = '2'
# Provision a distinct local demo credential through the existing secret workflow.
$env:MLOPS_ADMIN_SERVICE_ID = 'phase3-demo'
& $phase3 -B src/api/demo.py "$run/demo-catalog.json"
```

The demo entry point binds only to the configured loopback address and separate port, and uses the configured separate demo SQLite database. It rejects a database shared with production. The production launcher does not accept a demo catalog. Use a fresh isolated demo database for the initial switch sequence, or inspect the existing state before repeating it. Never point a production dashboard at the demo service.

On the demo backend, confirm `/health`, list `/models` and `/models/evaluation`, and get the serving identity. Generate a normal prediction. Promote C1 with expected version `1.0.0` and show that the next prediction reports `2.0.0`. Restart the demo process and verify `/models/active` still reports `2.0.0`. Attempt to promote C2 and show HTTP 409 with `model_not_approved`. Roll back with expected version `2.0.0`, confirm subsequent predictions use B0, and show the separate audit log. A call without a bearer returns 401. Use only the explicitly scoped demo credential.

The live loopback check exercised this sequence with the real packaged models. Activation and rollback returned 200, the restart retained C1, and the rejected C2 request returned 409. Three demo audit rows were recorded. The production database fingerprint remained identical. The smoke servers were stopped after verification.

For the regression covering degraded startup and pinned Person 2 predictions, set `PHASE3_TEST_DEMO_CATALOG` to the absolute verified demo catalog path and run `python -m pytest -o addopts= -p no:cacheprovider -q tests/test_phase3_model_management.py tests/test_phase3_governance_store.py tests/test_phase3_candidate_features.py frontend/tests/test_api_integration.py` in the Phase 3 environment. Use the separate Phase 2 API environment to run `tests/test_api.py tests/test_model_retrieval.py tests/test_phase3_prediction_handoff.py`.

## Team integration

Person 2 can continue using the existing runtime capture, prediction, logging and post-commit notification hooks. Person 1 retains the app wiring; Person 2 owns the monitoring router, service lifecycle and actual instrumentation. Person 3 owns container packaging and dashboard connections. Share the isolated demo URL only for the coordinated demo process. No changes to the frontend, monitoring service, Docker, or CI are included in this work.

To enable the composed production monitoring routes after integrating Person 2's branch, set `MLOPS_MONITORING_PARAMS` to the reviewed YAML. It needs the `phase3_monitoring` store, reference, drift, simulation and metrics sections. Use a separate `MLOPS_MONITORING_DB` on an owned local POSIX filesystem. Person 2's controller uses `fcntl` and POSIX ownership checks. For prediction drift, provision verified distributions in the reference directory and map runtime manifest SHA-256 to reference ID in `phase3_monitoring.reference_bindings`. Without a binding, the adapter supplies the feature baseline and prediction drift remains unavailable.

For the Linux lifecycle demonstration with monitoring, pass a separate `MLOPS_DEMO_MONITORING_PARAMS` file to the demo process. Its monitoring database and reference directory must resolve under the isolated demo governance directory configured in `params.yaml`. The demo ignores the production monitoring database override for its data path and rejects overlapping configured production paths. The default Windows loopback demo keeps monitoring unconfigured.

After the monitoring package lands, run `python -B src/models/phase3/prepare_monitoring_references.py <catalog.json> <monitoring.yaml>` offline for each scope. It verifies the training fingerprint, loads the pinned bundles, and binds the resulting class distribution to the exact model manifest and monitoring cohort. It skips versions without approval in the selected catalog. Place the contents of the generated `reference-bindings.json` under `phase3_monitoring.reference_bindings` in the corresponding deployment YAML and retain the referenced JSON files in the private reference directory. Translate local workstation paths to container mount paths. This provisioning performs inference on the training cohort in isolation from request logging and scoring.

Local provisioning produced and reloaded a B0 reference for production and separate B0 and C1 references for the demo. Each used 1,561 verified training answers. The ignored `production-monitoring.yaml` and `demo-monitoring.yaml` staging files have the exact bindings. The files contain private derived features and stay in restricted storage. The Linux scheduler and deployment checks are still pending.

In the Linux image, add Person 1's management, registry and monitoring-binding sources plus Person 2's package and routers to both Docker and GHCR source allowlists. Preserve the exact B0 inference and FastAPI pins and layer Person 2's `requirements-phase3-monitoring.txt` and the selected candidate's `requirements-inference.txt`. Use CPU Torch for the target image architecture and mount verified release assets read-only. Verify resolution, offline loading, localhost bindings, probe readiness, writable private SQLite directories and authenticated `/metrics` scraping in the final image before team deployment. The dashboard should show the actual serving version, distinguish historical test from validation evidence, and display the separate persisted target and Registry sync state.

## Linux integration acceptance

1. Combine the reviewed heads of [PR #2](https://github.com/likith1109/MLOps/pull/2) and [PR #3](https://github.com/likith1109/MLOps/pull/3) in Person 3's integration environment. Build the image from the reviewed source allowlists and run `python -m pip check` inside the image. Record the image digest and both source commits.
2. Mount the scope-specific SQLite directories, verified local bundles and drift references. Keep the candidate mounts read-only and use a disposable demo database. Start the demo server with `MLOPS_DEMO_MONITORING_PARAMS` set. Confirm B0 is ready and unauthenticated management and monitoring requests are rejected. Scrape authenticated `/metrics` over the trusted monitoring network.
3. On the isolated demo, send `POST /monitoring/run-normal` with `{"batch_size":100,"seed":42}`. Record the returned run ID and B0 version. While the run is queued or running, promote C1 using expected active version `1.0.0`. Send a new public prediction and verify C1 is serving. Poll `GET /monitoring/runs/{run_id}` to completion, and check that the simulation rows and observations remain attributed to B0. Confirm the logged row count matches completed predictions, with the configured retention and pagination applied.
4. Run one controlled drift scenario through `POST /monitoring/induce-drift` with `{"batch_size":100,"seed":42,"scenario":"short_answers"}`. Confirm the job, reference binding, assessor status and dashboard match the actual recorded measurements. Restart the demo and verify persistence, reject C2, roll back to B0, and verify the audit order.
5. Confirm the production service remains on B0 and the demo used separate SQLite and reference paths. Verify the Streamlit dashboard and Grafana from a browser with their own credentials. Record actual results before claiming end-to-end readiness.

## Retrieve the three models on Linux

Run from the repository root with Python 3.11+ and a fresh private destination. Install the pinned downloader with `python -m pip install -r requirements-model-retrieval.txt`. Authenticate interactively with `wandb login --host https://api.forge.coreweave.com` or inject `WANDB_API_KEY` through the deployment secret store for the retrieval job. The account needs read and download access to the private Registry collection and its backing project. Serving and demo processes need no W&B credential. Never include the retrieval credential in an image, Compose file, or transcript.

```bash
umask 077
export MODEL_ROOT="$(mktemp -d)"
python src/models/retrieve_model.py --destination "$MODEL_ROOT/b0"
python - <<'PY'
import os
from pathlib import Path
from zipfile import ZipFile

import wandb
from src.models.retrieve_model import digest, safe_relative, verify_bundle
from src.utils.phase2_common import load_params

root = Path(os.environ['MODEL_ROOT'])
cfg = load_params()['phase2_retrieval']
api = wandb.Api(overrides={'base_url': cfg['base_url']})
collection = cfg['registry_reference'].rsplit(':', 1)[0]
releases = (
    ('v1', '2.0.0', 'P3-C1', 'aaeb9718ccdfedb972e9b821a011fe26',
     '27792900a24d56442790e84715f377fffd1fcda459dd80dccf2374a68b376195',
     '9e55dcb49e495765046882f6d621fd31befa65ca36978e2bcc3ad5b8c3622577'),
    ('v2', '3.0.0', 'P3-C2', '0ae7553512b30ffba5ec08d9311d5f5a',
     'cd3ec7de37479fde9e3dd534a8043990c362614fa163da0dc49cd0c6dfbef5d8',
     'e0904923b0d705b4cd02619185b819be2e0d0588eae712b36b009724a6c35d7b'),
)
for registry_version, app_version, config, artifact_hash, zip_hash, manifest_hash in releases:
    artifact = api.artifact(f'{collection}:{registry_version}', type='model')
    name = f'{config.lower()}-bundle.zip'
    if artifact.digest != artifact_hash or set(artifact.manifest.entries) != {name}:
        raise SystemExit(f'{config}: Registry identity mismatch')
    staging = root / f'{config.lower()}-download'
    staging.mkdir()
    artifact.download(root=str(staging), skip_cache=True)
    archive = staging / name
    if digest(archive) != zip_hash:
        raise SystemExit(f'{config}: archive hash mismatch')
    unpacked = staging / 'unverified'
    unpacked.mkdir()
    with ZipFile(archive) as bundle:
        names = bundle.namelist()
        if len(names) != 20 or len(set(names)) != 20:
            raise SystemExit(f'{config}: archive file count mismatch')
        for member in names:
            destination = unpacked / safe_relative(member)
            destination.parent.mkdir(parents=True, exist_ok=True)
            with destination.open('xb') as handle:
                handle.write(bundle.read(member))
    verify_bundle(unpacked, {**cfg, 'expected_version': app_version,
                             'expected_configuration': config,
                             'expected_manifest_sha256': manifest_hash,
                             'expected_file_count': 20})
    unpacked.rename(root / config.lower())
PY
```

B0 retrieval checks the exact Registry digest, its 16-file manifest contract and every file hash using `params.yaml`. The candidates use the ZIP SHA-256, the frozen manifest SHA-256 and the exact 20-file inventory. [Immutable references and release receipts](WANDB_PUBLICATION_REVIEW.md)

The models need no manual transfer. Exchange the reviewed catalog JSONs and monitoring YAML through the team’s private channel, and translate their paths to the deployed mounts. For upstream drift inputs, either mount the restricted, prepared reference files and the reviewed bindings or provision them from the team’s verified private training cohort as above. Supply Person 2's configured private simulation inputs separately. Registry model archives do not include those inputs or the governance databases. Use separate writable POSIX volumes for production governance, production monitoring and isolated demo state. Keep the release bundles, drift references and configuration mounts read-only once provisioned. Keep both catalogs' `registry_sync_targets` empty for rehearsal, and omit alias-write credentials from the demo.

Against Person 3's combined Compose configuration, run `docker compose config --quiet`, `docker compose build`, and `docker compose up -d`. Run `docker compose ps` and `docker compose exec <api-service> python -m pip check` with the API service name reported by `docker compose config --services`. Confirm readiness with `curl --fail "$API_URL/health"` and inspect `curl --fail -H "Authorization: Bearer $MLOPS_ADMIN_TOKEN" "$API_URL/models/active"` from a trusted shell with the token already injected. Keep offline encoder variables enabled for serving, then run the isolated Linux integration acceptance sequence above. Record the actual Compose file, image digest, source commits and results.
