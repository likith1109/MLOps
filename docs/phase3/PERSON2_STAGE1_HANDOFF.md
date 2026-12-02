# Person 2 Stage 1: controlled simulations and secure monitoring components

## Scope and integration state

Implemented on `phase-3-monitoring`, starting from clean commit `1b8f9e1` (Milestone 2), following `INTEGRATION_SPEC.md`. The preceding local commits are `4625d8a` (Milestone 1), `d278356` (Interview Studio), and `0130f1d` (integration contract).

This is a component implementation, not a deployed monitoring service. Person 1's `capture_runtime`, `execute_prediction`, concrete `RuntimeSnapshot`/`PredictionContext`, trusted historical-version lookup, and shared lifespan integration are not present in this checkout. There is deliberately no production predictor or alternate prediction logger in this change. The separate local API exposes real authenticated read/reset routes and returns **503** for simulation acceptance without the adapter. The existing `/predict`, frontend, model/runtime files, shared params, Compose, Dockerfiles, CI/CD and artifacts are unchanged. No commit, push, merge, deployment or container restart was performed.

Prometheus, simulation-independent model management, Grafana, voice/transcription and the separate administrative dashboard are outside this stage.

## Implementation

### Simulation inputs and provenance

`src/monitoring/simulation.py` plans bounded inputs in memory using a request seed. The normal baseline bootstraps unchanged rows with replacement from the checksum-verified, question-grouped **training** cohort. Selection uses its own seeded RNG; transformations use a separate seeded RNG, so text changes do not change which question/reference pairs are sampled. Quality-selection changes the eligible pool explicitly.

- `short_answers`: take the configured number of schema-1.0.0 Unicode tokens.
- `long_answers`: repeat the unchanged candidate, then cap its character length.
- `unrelated_answers`: draw a configured number of words from the configured unrelated-word list.
- `vocabulary_shift`: generate seeded tokens outside the fixed training vocabulary; collisions are resolved deterministically.
- `quality_distribution_shift`: sample **unchanged** examples with the configured existing human class (`Poor` in the demo). This does not assign synthetic labels or guarantee a classifier will predict that class.

Normal and quality-selected examples inherit only their dataset `quality_label`. All modified answers have `ground_truth=null`. These are training-data simulations, not independent evaluation or production accuracy evidence. Feature calculations and any labeled performance use the existing Milestone 1/2 implementation.

`load_training_cohort(settings, include_human_labels=True)` optionally loads the existing human labels from the same hash-verified Parquet read. The ordinary reference-loading behavior, four-input cohort digest, question grouping and vocabulary identity are preserved. The label vector and raw inputs remain ephemeral and excluded from object representations; neither is exported to monitoring artifacts. Prediction events retain only the explicitly permitted canonical ground-truth class.

Demo source: `data/processed/train.parquet`, SHA-256 `f8918ad16e914f231c979144282e02e3326b83207b75b038d1ec9a7d6db6a894`, 1,561 rows. No validation/test split is substituted or edited.

### Execution, windows and durability

`JobManager` is explicitly started/stopped by the lifespan owner. A POSIX file lease derived from the monitoring DB path rejects a second controller before restart recovery. Use **one Uvicorn process/controller for this DB**. Each process operation uses an independent SQLite connection; WAL/busy timeout and existing private-storage checks remain in effect.

Acceptance captures one actual opaque runtime snapshot, obtains immutable serving identity through the adapter, persists `queued` under `BEGIN IMMEDIATE`, and submits bounded work. The DB capacity is `workers + queued_jobs`; SQLite serializes admission with reset. Each worker claims `queued -> running` using the existing compare-and-update operation, which prevents duplicate execution of an internal run ID. Each successful authoritative response must have exactly one matching newly logged event in that batch before progress advances. Missing logging or mismatched version/source/schema/class/context fails explicitly; there is no replacement event or prediction.

Progress counts verified, logged successful executions. The worker evaluates actual rolling metadata windows partitioned by model version, source and schema. The configured window caps the assessment sample size independently of the job's `processed/total`. Repeated small runs accumulate support. Simulations are excluded from user windows. Different scenarios within the same simulation-drift window can yield a null aggregate scenario; this correctly describes a mixed window. Reset before an isolated scenario comparison.

Assessment results and existing private statistical evidence are persisted through `DriftAssessor.assess_and_persist`. Jobs point to the real assessment ID. Missing Evidently/reference compatibility produces an actual `unavailable` assessment and a failed job (`assessment_unavailable`); small windows complete with `insufficient_data`. A data-only bound reference can produce data drift while prediction drift remains unavailable. Human labels are never used as reference predictions.

The scheduler assesses current-version **user** metadata at the configured interval when enabled. Retention runs independently at that interval, including when no runtime is available, and once at startup. Existing prediction/error/history/job retention policy remains authoritative; active jobs and referenced assessments are protected. Null historical retention preserves jobs/assessments. Retention does not manage external backups or remove Milestone 2 numeric evidence sidecars.

Startup, under the exclusive lease, marks old queued/running jobs `failed` with `interrupted`, retaining progress. Interrupted jobs are not retried and snapshots/raw inputs are never serialized. Graceful stop rejects new work, drains accepted jobs and releases the lease before Person 1 destroys the runtime. A permanently hung authoritative executor can delay graceful shutdown; execution cancellation/timeouts are not invented by this component. The inference owner must provide a bounded, thread-safe synchronous execution callback.

An optional, explicitly validated Stage 1 SQLite extension `monitoring_control(singleton, schema_version, reset_at)` stores reset boundaries; its extension schema is version 1. The existing core application ID/user_version 1, event schema and job/assessment columns are preserved. Old five-table Milestone 1/2 DBs are accepted and extended only by `JobManager.start()`. Unknown core versions/tables or malformed control extensions fail closed. Older code that does not know this extension will reject it rather than silently modify it.

Reset uses a writer transaction, returns 409 `simulation_busy` if any job is queued/running, and otherwise advances one durable boundary for **both** simulation sources. It deletes no events, jobs or history and never alters user windows. Status after reset is empty/insufficient until new evidence is assessed; historical pages still contain old assessments.

There is no public idempotency key in the approved request schema. Repeated identical POST bodies intentionally create different jobs; client retries after a lost 202 must not assume deduplication. Internal UUID uniqueness and compare-and-update claims prevent executing the same stored job twice. Adding a public retry/idempotency contract requires shared-spec agreement.

### Isolated secure router

`src/api/monitoring_routes.py:create_monitoring_router(manager)` returns these seven specified routes:

| Method/path | Success | Behavior |
| --- | --- | --- |
| GET `/monitoring/predictions` | 200 | Exact event page, count before pagination, newest timestamp/ID first; inclusive start/exclusive end UTC filters |
| POST `/monitoring/run-normal` | 202 | Required strict integer `batch_size`, `seed`; bounded unchanged bootstrap |
| POST `/monitoring/induce-drift` | 202 | Same workload plus required approved `scenario` |
| GET `/monitoring/runs/{run_id}` | 200 | Exact seven-field durable job response; unknown ID 404 |
| GET `/monitoring/status` | 200 | Exact status fields, default serving version/user; explicit unknown version 404 |
| GET `/monitoring/history` | 200 | Complete assessment page, newest recorded timestamp/ID first |
| POST `/monitoring/reset` | 200 | Empty object or absent body; durable non-destructive simulation reset |

All routes require server-side `MLOPS_ADMIN_TOKEN` via `Authorization: Bearer ...`. Authentication runs **before** body/query parsing; absent configuration, invalid credentials, duplicate Authorization headers and malformed bearer headers fail closed with 401 and `WWW-Authenticate: Bearer`. Tokens are compared with a constant-time comparison and read per request for rotation. No token is sent to or stored by Streamlit. There is no public role/ground-truth/source/runtime override.

Unknown fields and query keys, duplicate query parameters, invalid UTC windows/classes/sources, bool/float/string workload integers and invalid scenarios return the exact generic 422 envelope. Paginated endpoints use default limit 50, maximum 200, nonnegative offset; very large offsets safely return an empty page. Reset cannot force/cancel active work. Capacity returns 429; missing model/adapter/storage returns 503; unexpected errors return sanitized 500. Error handling is scoped to this router; mounting it does not replace Phase 2 validation handlers.

Typical error: `{"detail":{"code":"invalid_request","message":"Request validation failed."}}`.

## Person 1 integration handoff

Do the shared app/lifespan changes in Person 1's workstream. This change does **not** edit `src/api/app.py`.

1. Load the monitoring settings, simulation settings, verified labeled cohort and `DriftAssessor` from approved Phase 3 params. Initialize/use the same private SQLite store and fixed vocabulary as the authoritative prediction logger.
2. Supply `InferenceAdapter` from `src.monitoring.jobs`. Its explicit callback slots are:
   - `capture_runtime() -> object | None`: Person 1's actual capture function.
   - `describe_runtime(snapshot) -> RuntimeIdentity`: map actual immutable metadata to `model_version`, `runtime_manifest_sha256`, `vocabulary_digest`, `feature_schema_version`. Do not read a mutable global version after capture. This metadata view does not replace the opaque snapshot.
   - `execute_prediction(payload, *, runtime, context) -> PredictionResponse`: the actual shared authoritative execution function. This callback must finish its normal feature/event logging before returning. Preserve monotonic inference latency excluding telemetry.
   - `request_factory(mapping)`: construct the actual `PredictionRequest` from exactly `question`, `reference_answer`, `candidate_answer`.
   - `context_factory(SimulationContext)`: construct Person 1's `PredictionContext` from exactly `source`, `scenario`, `batch_id`, `ground_truth`. These server-generated values must reach the authoritative logged event.
   - `lookup_identity(model_version) -> RuntimeIdentity | None`: trusted current/historical catalog lookup for explicit status partitions; never construct identities from client strings.
3. Supply `reference_provider(identity) -> ReferenceDistribution | None`. Resolve the checksum-verified, immutable model-specific reference for that captured identity. A data-only reference may be produced with the existing `bind_model_reference(base_reference, model_version=..., runtime_manifest_sha256=...)`. To enable prediction drift, pass **actual authoritative cohort prediction events in exact cohort order** to `bind_model_reference`; human labels do not qualify. Cache reference preparation outside request execution. Do not use simulation/user windows as reference data.
4. Construct `JobManager(store, simulation_settings, cohort, assessor, adapter=adapter, reference_provider=provider)`. Call `manager.start()` once during lifespan after runtime/logger initialization. Mount `app.include_router(create_monitoring_router(manager))`. At shutdown call `manager.stop()` before retiring the runtime/logger. These are synchronous potentially blocking lifecycle operations; Person 1 should use her app's appropriate thread/lifespan mechanism.
5. Keep captured snapshots valid for queued and running jobs across promotion/rollback; adapter calls always receive the original object. Person 1 owns notifications and historical catalog/reference availability. Current-user windows select the current captured serving identity; explicit old-version status uses the trusted catalog.
6. Test a real job across a model switch, real event IDs/logging, same-cohort reference prediction generation, no-model 503, restart recovery and the full unchanged `/predict` contract in the integrated runtime. These real-inference checks remain blocked locally, rather than being replaced with synthetic production outcomes.

The concrete adapter functions above are explicit integration requirements; their field mapping cannot be finalized until Person 1 provides her actual immutable runtime structures. The only synthetic executor in this change lives in `tests/monitoring/stage1_fixtures.py`, is labeled test-only, and does not represent model quality.

## Person 3 integration handoff

No Compose, CI/CD, image, dashboard, ports of existing services or running containers changed.

- Reconcile the demonstrated `phase3_monitoring` settings from `src/monitoring/demo_params/params.yaml` into the shared Phase 3 config with its owners. Relative paths resolve against the chosen params file; copy values deliberately, rather than copying the demo's relative paths unchanged.
- The separate monitoring requirements add `fastapi==0.162.2`, matching the existing API requirement; Evidently remains `0.7.23`. Do not install this stack into the frozen Phase 2 environment. The new API dependency and isolated monitoring environment passed `pip check`.
- Run exactly one lifespan/controller process for a DB, with configured bounded thread workers/queue. Do not add multiple Uvicorn replicas pointing at that same DB. No Celery/Redis/external worker service is required or implemented.
- Mount a persistent, private, locally locked POSIX directory containing the DB, WAL/SHM, derived `.worker.lock` and reference/evidence directory. A lock file is not removed on shutdown; its OS lease is released. Do not delete it to bypass a live owner. NFS/multi-host SQLite coordination is not supported.
- Configure `MLOPS_MONITORING_DB`, `MLOPS_REFERENCE_DIR` and server-only `MLOPS_ADMIN_TOKEN`. Never place the token in the public frontend or commits. The demo uses `/tmp` solely for local review; production storage must survive service recreation.
- The admin dashboard should retain source/version filters, display `unavailable`/`insufficient_data` and null statistics honestly, poll run IDs, handle 409/429/503 and avoid blindly retrying a timed-out simulation POST.
- No Prometheus exporter, Grafana dashboard or shared routing/deployment changes are included. Coordinate those in the subsequent stage.

## Reproduce actual offline feature evidence

Use a separate Python 3.11 environment. These commands do not start or change containers:

```bash
cd /home/likithshashidhar/MLOps
python3.11 -m venv /tmp/person2-stage1-venv
/tmp/person2-stage1-venv/bin/python -m pip install -r requirements-phase3-monitoring.txt
/tmp/person2-stage1-venv/bin/python src/monitoring/demo.py \
  --params src/monitoring/demo_params/params.yaml --feature-demo
```

This reads the approved train file and writes the configured aggregate report `docs/phase3/STAGE1_OFFLINE_FEATURE_RESULTS.json`. It runs the **actual Evidently 0.7.23** numeric tests, no inference, and creates no prediction rows, model version, model-performance measurements or deployed drift history. It is not an independent statistical calibration study: it is one seed/batch demonstration with the documented starting thresholds.

Methods: two-sample KS for all six numeric features, per-feature p-value threshold 0.05; overall drift requires at least 50% of six features. The unchanged prediction-drift policy is Jensen–Shannon distance threshold 0.1 when actual same-model reference predictions exist; prediction drift is unavailable in this offline report. Minimum support 30, rolling window 100, batch size 100, seed 42. Invalid/insufficient supports cannot produce a healthy drift claim in the actual assessor.

Actual measured values (reference mean candidate words 21.445227; mean lexical similarity 0.267009; OOV mean 0):

| Batch | Mean candidate words | Mean lexical similarity | Mean OOV | Drifted features / 6 | Overall feature drift |
| --- | ---: | ---: | ---: | ---: | --- |
| normal | 23.73 | 0.283164 | 0 | 0 | no_drift |
| short_answers | 1.00 | 0.052585 | 0 | 3 | drift_detected |
| long_answers | 474.60 | 0.283164 | 0 | 2 | no_drift |
| unrelated_answers | 60.00 | 0 | 1 | 4 | drift_detected |
| vocabulary_shift | 60.00 | 0 | 1 | 4 | drift_detected |
| quality_distribution_shift | 10.65 | 0.136337 | 0 | 5 | drift_detected |

The long-answer case is correctly **not** an overall alarm at this configured share: repetition changes two length features but preserves set-based lexical similarity and vocabulary coverage. Its two real KS results remain visible; the threshold is not changed to force a demonstration. Unrelated/vocabulary/short scenarios give clear aggregate shifts. Full precision means, supports, p-values, decisions and provenance are in the generated JSON.

## Local API review and authenticated examples

The supported standalone path intentionally has **no production inference adapter**. It listens on local port **8001** from the component params, leaving existing services/containers alone. Set a local secret without entering its value in a command or source file:

```bash
read -r -s -p 'Local monitoring admin token: ' MLOPS_ADMIN_TOKEN
export MLOPS_ADMIN_TOKEN
/tmp/person2-stage1-venv/bin/python src/monitoring/demo.py \
  --params src/monitoring/demo_params/params.yaml
```

In another terminal, enter/export the same token and run:

```bash
read -r -s -p 'Local monitoring admin token: ' MLOPS_ADMIN_TOKEN
export MLOPS_ADMIN_TOKEN
curl -i http://127.0.0.1:8001/monitoring/status
curl -i -H "Authorization: Bearer ${MLOPS_ADMIN_TOKEN}" \
  http://127.0.0.1:8001/monitoring/status
curl -i -H "Authorization: Bearer ${MLOPS_ADMIN_TOKEN}" \
  'http://127.0.0.1:8001/monitoring/predictions?source=user&limit=50&offset=0'
curl -i -X POST -H "Authorization: Bearer ${MLOPS_ADMIN_TOKEN}" \
  -H 'Content-Type: application/json' -d '{"batch_size":100,"seed":42}' \
  http://127.0.0.1:8001/monitoring/run-normal
curl -i -X POST -H "Authorization: Bearer ${MLOPS_ADMIN_TOKEN}" \
  -H 'Content-Type: application/json' -d '{}' \
  http://127.0.0.1:8001/monitoring/reset
```

Expected: unauthenticated 401 with Bearer challenge; authenticated status 200 with `model_version:null`, `data_drift_status:"unavailable"`, null scores and no invented history; page 200 with `{items,total,limit,offset}`; simulation **503** until Person 1 wires her adapter; reset 200 `{status:"reset",reset_at:"<actual UTC time>"}`. Stop the standalone process with Ctrl-C; do not run it as a second controller against Person 1's active DB.

After Person 1 mounts the router with the real adapter in her app, use that app's actual configured address. For example, if it is the existing local port 8000:

```bash
curl -i -X POST -H "Authorization: Bearer ${MLOPS_ADMIN_TOKEN}" \
  -H 'Content-Type: application/json' -d '{"batch_size":100,"seed":42}' \
  http://127.0.0.1:8000/monitoring/run-normal
curl -i -X POST -H "Authorization: Bearer ${MLOPS_ADMIN_TOKEN}" \
  -H 'Content-Type: application/json' \
  -d '{"scenario":"unrelated_answers","batch_size":100,"seed":42}' \
  http://127.0.0.1:8000/monitoring/induce-drift
curl -H "Authorization: Bearer ${MLOPS_ADMIN_TOKEN}" \
  http://127.0.0.1:8000/monitoring/runs/REPLACE_WITH_RETURNED_RUN_ID
curl -H "Authorization: Bearer ${MLOPS_ADMIN_TOKEN}" \
  'http://127.0.0.1:8000/monitoring/status?source=simulation_drift'
curl -H "Authorization: Bearer ${MLOPS_ADMIN_TOKEN}" \
  'http://127.0.0.1:8000/monitoring/history?source=simulation_drift&limit=50&offset=0'
```

Acceptance is 202 `{run_id:"<generated UUID>",status:"queued",model_version:"<captured actual version>"}`. Poll the returned ID for `{run_id,status,processed,total,model_version,result_id,error_code}`. Completed jobs reference real history; failed jobs carry a sanitized error code. These integrated curls are a **handoff procedure**, not a claim that port 8000 already has these routes. Reset while work is active returns 409; perform reset after runs finish, submit normal traffic again and inspect the simulation-normal source for recovery.

## Validation and troubleshooting

Tests use temporary private databases and explicit executor transport fixtures only in tests; their fixed category is never reported as a real classifier result. Numeric monitoring features, SQLite concurrency and Evidently calculations are real. The suite covers every route, auth-before-validation/rotation/missing secrets, malicious metadata and pagination, strict schemas, all scenarios, snapshot pinning, failures, unavailable dependencies, insufficient support, source/version isolation, paging/ties, reset/admission races, bounded capacity, duplicate internal claims, queued/running restart recovery, lock ownership, privacy, retention, standalone degraded routes and mounting alongside the actual Phase 2 app.

Validation: **256 monitoring tests passed** (all 121 existing tests plus 135 new cases), **53 frontend tests passed**; Ruff, Python compilation, isolated-environment `pip check` and `git diff --check` passed. No tests were skipped. Commands used:

```bash
/tmp/person2-m2-venv/bin/python -m pytest tests/monitoring -o addopts='' -q
.venv/bin/python -m pytest -c frontend/pytest.ini \
  frontend/tests/test_frontend.py frontend/tests/test_redesign.py -o addopts='' -q
.venv/bin/ruff check src/monitoring src/api/monitoring_routes.py tests/monitoring
/tmp/person2-m2-venv/bin/python -m compileall -q \
  src/monitoring src/api/monitoring_routes.py tests/monitoring
/tmp/person2-m2-venv/bin/python -m pip check
git diff --check
```

The isolated `/tmp/person2-m2-venv` already contained Milestone 2's pinned dependencies. Only the pinned FastAPI addition and its dependencies were installed there. Main/frozen environments were not modified. Starlette TestClient stalled in its thread/asyncio portal inside the restricted sandbox before executing any route; the full monitoring suite was therefore run successfully outside that sandbox, using only test-local resources. No tests were skipped or assertions weakened to bypass it.

An initial new test incorrectly expected repetition alone to trigger the overall alarm. Actual Evidently results showed only two changed features; the test was corrected to use the explicitly unrelated scenario for the overall-drift assertion, leaving the configured threshold unchanged. Refactoring resolved Ruff complexity/import findings. Extremely large SQLite offsets were also handled explicitly so valid nonnegative pagination cannot produce a bind overflow. Rolling source windows and independent retention during missing-runtime periods were corrected during contract review and covered by regression tests.

## Files in this change

New:

- `src/monitoring/simulation.py`
- `src/monitoring/jobs.py`
- `src/monitoring/demo.py`
- `src/monitoring/demo_params/params.yaml`
- `src/api/monitoring_routes.py`
- `tests/monitoring/stage1_fixtures.py`
- `tests/monitoring/stage1_params.yaml`
- `tests/monitoring/test_simulation.py`
- `tests/monitoring/test_jobs.py`
- `tests/monitoring/test_monitoring_routes.py`
- `tests/monitoring/test_stage1_demo.py`
- `docs/phase3/STAGE1_OFFLINE_FEATURE_RESULTS.json`
- `docs/phase3/PERSON2_STAGE1_HANDOFF.md`

Modified:

- `src/monitoring/features.py`: expose the same existing Unicode tokenizer for controlled shortening.
- `src/monitoring/references.py`: optional verified human-label vector; unchanged default reference identity.
- `src/monitoring/storage.py`: compatible control extension, atomic admission/reset, batch event verification and consistent paginated/history reads.
- `tests/monitoring/conftest.py`: register new component fixtures; existing tests/assertions preserved.
- `requirements-phase3-monitoring.txt`: add the already-agreed API FastAPI pin to the separate monitoring stack.

Remaining integration blockers: Person 1's actual callbacks/concrete type mapping, snapshot lifetime and catalog/reference management, shared app/lifespan wiring, and real-runtime integration verification; Person 3/shared config and persistent deployment packaging. No missing dataset or credential prevented offline feature assessment; the admin secret is intentionally supplied at runtime rather than stored.
