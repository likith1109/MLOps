# Person 2 Stage 2 — Prometheus and Grafana

## Verified starting state and scope

Started on clean `phase-3-monitoring` at `ae2c48e` (Stage 1), after reading `AGENTS.md`, the complete integration specification, and the Milestone 1, Milestone 2 and Stage 1 handoffs. The latest preceding commits were `1b8f9e1`, `4625d8a`, `d278356` and `0130f1d`.

This change implements the approved 17-family metrics contract, protected root `/metrics` router, persisted drift-gauge recovery, Prometheus scrape/alert files, and a native Grafana dashboard/provisioning set. No shared app, inference/model code, frontend, Compose, Dockerfile, CI/CD, private data or artifact was edited. No commit, push, merge or deployment was performed. Existing containers were not changed or restarted.

The model execution/snapshot/lifecycle hooks are still Person 1's workstream. The separate administrative Streamlit dashboard and deployment are Person 3's workstream. The new observation interface is ready for that wiring; it does not instrument an unmodified `/predict` implicitly or create another inference implementation.

## Exact metrics contract

`src/monitoring/metrics.py` uses **prometheus-client 0.26.0**, matching the existing repository dependency pin, in the separate monitoring environment. It creates a private registry; importing `src.monitoring` still imports no monitoring vendor, opens no DB and loads no model. No Python/process/GC default collectors, request middleware, new metric labels or unapproved metric families are installed.

| Metric | Type | Exact exported labels |
| --- | --- | --- |
| `interview_predictions_total` | Counter | model_version, predicted_quality, source |
| `interview_prediction_errors_total` | Counter | model_version, source |
| `interview_inference_duration_seconds` | Histogram | model_version, source (plus standard bucket `le`) |
| `interview_data_drift_detected` | Gauge | model_version, source |
| `interview_prediction_drift_detected` | Gauge | model_version, source |
| `interview_drifted_feature_share` | Gauge | model_version, source |
| `interview_drifted_features` | Gauge | model_version, source |
| `interview_monitoring_sample_size` | Gauge | model_version, source |
| `interview_feature_drift_detected` | Gauge | model_version, source, feature |
| `interview_feature_drift_score` | Gauge | model_version, source, feature |
| `interview_model_accuracy` | Gauge | model_version, source |
| `interview_model_macro_f1` | Gauge | model_version, source |
| `interview_model_class_recall` | Gauge | model_version, source, quality_class |
| `interview_monitoring_last_run_timestamp_seconds` | Gauge | model_version, source |
| `interview_active_model` | Gauge | model_version |
| `interview_prediction_logging_errors_total` | Counter | model_version, source |
| `interview_monitoring_ready` | Gauge | none |

Prometheus adds its standard scrape `job` and `instance` labels downstream. Those are not extra application labels. `_bucket`, `_sum` and `_count` are the histogram's standard series, not new metric families. Client `_created` auxiliary samples are omitted without changing the global client configuration.

Versions are restricted to the explicit finite `phase3_monitoring.metrics.model_versions` allowlist; the demo allows the three proposed application versions but does not claim they exist or serve. Invalid strings are rejected without exposing them. Sources, classes and feature names use the existing closed vocabularies. `unavailable` is reserved for errors with no captured runtime. There are no request IDs, raw text, user IDs, timestamps, scenarios, arbitrary error strings or artifact paths as labels. Epoch time appears only as a metric **value**.

## Observation interfaces and Person 1 wiring

Construction performs no I/O. Inside Person 1's existing nonfatal telemetry-initialization guard:

```python
from src.monitoring.metrics import MonitoringMetrics, load_metrics_settings
from src.monitoring.metrics_routes import create_metrics_router

metrics = MonitoringMetrics(
    load_metrics_settings(params_path),
    monitoring.store,
    diagnostics=lambda: (monitoring.state(),),
    dependencies_ready=monitoring_dependencies_ready,
)
app.include_router(create_metrics_router(metrics))
```

`monitoring_dependencies_ready() -> bool` must report **actual** reference/Evidently/scheduler initialization/readiness, not a hardcoded healthy value. Supply one diagnostic snapshot for each distinct live logger if multiple immutable vocabularies/loggers are used; do not return the same logger twice. Providers must be lightweight. Observation locks are not held while calling them or reading SQLite; a slow scrape cannot hold the inference observation lock or deadlock a runtime-publication notification.

Person 1 retains one authoritative request/execution path for public and simulation traffic. Use the following mutually exclusive completion operations once for each attempt:

```python
attempt = metrics.begin_attempt(
    model_version=captured_version_or_none,
    source=server_controlled_source,
)

# On actual executed success or captured inference failure:
attempt.complete(actual_prediction_event)

# OR on invalid body, preprocessing rejection or no runtime (no inference):
attempt.reject()
```

Create the token with the metadata actually available at that attempt's validation/capture stage. An invalid public body has no trusted simulation source or runtime override. Captured execution must finish with its actual event/version/source. An inference-error event counts once as an error and records its measured inference duration; a pre-inference rejection counts an error without creating a histogram observation. An actual success increments its returned canonical class. Duration is the authoritative event's `latency_ms / 1000`, not wall time around extraction, logging or an HTTP request.

Reuse the **same** token across error/finally/completion paths. The logger, simulation worker, HTTP middleware, drift assessor and scrape route do **not** increment prediction counters. Continue calling the existing `MonitoringService` callbacks for storage/diagnostics. Its cumulative prediction-error diagnostics are deliberately not added to Prometheus error counters; doing so would double-count the same failure.

Counters observe completed inference even if SQLite logging subsequently fails. Logger write failures come from actual `MonitoringService.state().logging_errors` counts; repeated scrapes never increment them. Feature/storage/readiness failures surface through the operational-readiness gauge. No new generic failure-counter family is invented.

Deduplication has two layers under one lock: a token can finish only once, and the same executed `prediction_id` is counted once across duplicate callback tokens. Event IDs live only in a bounded, process-local set, never in labels, files or dashboard data. The explicit demo budget is **100,000 executed events per process** (`max_observed_events`). The set is not evicted: reaching capacity omits further executed-event observations and latches readiness to 0 rather than silently recounting old IDs or exhausting memory. Inference continues. Choose the budget with the owner before long-running deployment; restart/reconfigure after capacity exhaustion. Rejections use their once-only token and no ID set. Metrics-update failures also latch readiness to 0, suppress exceptions and never retry a partially applied observation. A shared token prevents a later error path from incrementing a failed update again.

All hook construction/calls, including typed-event creation by Person 1, remain inside her nonfatal telemetry guard. No metric failure may change an otherwise successful `/predict` response. Inference timers must stop before calling metrics or SQLite. Tests exercise failed counters and failed writes without inventing replacement results.

Runtime notification:

```python
metrics.set_runtime(actual_serving_version)  # startup after verified load/publication
metrics.set_runtime(None)                    # actual degraded/no-serving state
metrics.set_feature_schema(version, actual_active_feature_schema)
```

Person 1 calls notification in coordination with her runtime publication/snapshot interface, not from client-supplied version fields. Active-model collection emits exactly the serving version with value 1 and removes its predecessor; degraded mode emits no active-model series. Do not restore it from old monitoring history or a configured/persisted target that failed to load. Queued/running simulations retain their captured inference attribution even after a swap.

The current implementation exports schema-1.0.0 KS feature scores as KS p-values. Schema changes select a new partition and remove old statistics, including if a change races with collection. No schema label is added to the fixed contract. New feature schemas/methods require coordinated extractor/baseline/dashboard updates.

At shutdown Person 1 stops the simulation controller before destroying the runtime/logger, and notifies no serving version as appropriate. Metrics starts no background worker of its own.

## Persistence, reset, unknown values and restart

`SQLiteStore.read_metrics_assessments(active_schemas)` reads the latest persisted assessment for every allowed version/source/schema using a single SQLite read transaction. That same snapshot reads the durable simulation reset boundary. The result is bounded by the finite catalog times the three sources; retained prediction rows are never scanned or replayed into counters. There are no new DB tables, migrations or persistent metric caches in this stage.

- Input/prediction flags are emitted as 0/1 only for measured `no_drift`/`drift_detected` outcomes. Insufficient/unavailable flags are omitted.
- Unknown shares, feature counts, timestamps, performance and unsupported class recalls are omitted. An actual assessed empty window may have sample size 0; an unassessed partition has no sample-size series.
- Feature flags/scores preserve independently valid per-feature results. Scores are method-specific, not fabricated severities or model similarity scores.
- Accuracy/F1/recall come only from the existing assessment's human-labeled subset. Missing ground truth never becomes zero-valued performance.
- Collection failure omits uncertain gauges and emits readiness 0. A later successful collection can recover from a transient read failure. Actual logger/feature readiness is reported independently of sample sufficiency. An instrumentation-loss latch remains degraded until restart.
- Restart restores drift/performance/window/timestamp gauges from persisted assessments and current schema configuration. Runtime readiness/version comes from Person 1's actual loaded runtime notification.
- Prediction/error/duration and logger-error counters cover this process lifetime. They reset after process restart and are **not** reconstructed from retained logs, which omit rejected/unlogged attempts and are subject to retention. Prometheus persistent storage and `rate()` preserve usable history across resets.
- Simulation reset omits old gauges for **both** simulation sources on the next collection, preserves user gauges and all prediction counters, and retains existing assessment history. There is no numerical fake "recovery" or history deletion.

## Contract gaps — intentionally not silently extended

The user was asked about both gaps during implementation. The existing contract was preserved while no extension was approved:

1. Section 14 has **no simulation-job metric**. This stage does not invent `interview_simulation_jobs` or reinterpret another metric as job state. The Grafana simulation panel documents queued/running/completed/failed states and links the protected administrative workflow, whose real run/status API is already implemented in Stage 1. A numerical jobs panel needs an agreed new gauge (proposed labels: model_version, source, status) and shared-spec approval.
2. The approved metrics do not encode per-partition `insufficient_data` versus `unavailable`. Both omit unknown drift flags; the global readiness gauge is not a substitute for a per-partition reason. The dashboard distinguishes **measured normal/detected** from **unknown**, displays actual support, telemetry readiness, target availability and assessment age, and explains no-data/insufficient/unavailable states. It does not falsely assign an exact status using a total sample-size heuristic. The exact reason remains in authenticated `GET /monitoring/status`. A fully separate numerical status panel needs an approved per-partition status gauge or an agreed authenticated server-side datasource integration. No extra plugin/credential exposure is introduced.

These are integration-contract limitations, not fabricated zero-filled panels. Model readiness is represented by the approved actual active-version gauge, with separate scrape/telemetry health panels; no unapproved `interview_model_ready` family is added.

## Prometheus files, alerts and validation

Scraping follows the official [Prometheus authorization/file configuration](https://prometheus.io/docs/prometheus/latest/configuration/configuration/) and Grafana uses its documented [datasource/dashboard provisioning](https://grafana.com/docs/grafana/latest/administration/provisioning/).

Canonical component configuration: `monitoring/prometheus/params.yaml`. Shared root `params.yaml` remains untouched. All addresses, intervals, paths, policy thresholds and generation outputs come from this file; runtime metrics settings are in the existing component demo params. Person 3 must coordinate their addition to shared Phase 3 configuration, adjusting relative paths against the selected params file.

Generate/check without deployment:

```bash
python src/monitoring/provisioning.py --params monitoring/prometheus/params.yaml
python src/monitoring/provisioning.py --params monitoring/prometheus/params.yaml --check
```

Generated artifacts:

- `monitoring/prometheus/prometheus.yml`: scrape/evaluation 5s, timeout 4s, protected `/metrics`, finite sample/label limits, external file discovery.
- `monitoring/prometheus/targets/backend.yml`: actual agreed Docker target `backend:8000` (configurable).
- `monitoring/prometheus/alerts.yml`: five sustained alerts.
- `monitoring/prometheus/alerts.test.yml`: **synthetic rule-unit inputs only**, not observed monitoring results.
- `monitoring/grafana/dashboards/interview-monitoring.json`: 20 native panels, including an honest text/status-workflow panel; default source `user`, optional simulation sources and model filter.
- `monitoring/grafana/provisioning/datasources/prometheus.yml`: proxy access, stable UID, URL from `INTERVIEW_PROMETHEUS_URL`.
- `monitoring/grafana/provisioning/dashboards/interview.yml`: read-only file provisioning, matching UID/folder/path, 5s polling.
- `monitoring/grafana/grafana.ini`: anonymous access/sign-up disabled; admin password read from a mounted secret file; analytics/update checks disabled.

Dashboard refresh is 5s. Panels cover actual throughput, rejected/failed attempts, histogram p95 (seconds), active version/model readiness, telemetry readiness, scrape health, input/prediction drift, feature count/share, window support, assessment age, failed writes, per-feature flags/KS p-values, predicted categories and available human-labeled accuracy/F1/recall. Query legends distinguish model/source/feature/class. Native missing values say "No measurement" or "Unknown · inspect support/status"; no `or vector(0)` or line spanning makes missing drift healthy. Model/performance results are not generated by a frontend.

Alert assumptions (demonstration policies, not a validated production SLO):

| Alert | Condition / hold |
| --- | --- |
| InterviewTelemetryDegraded | actual readiness 0 for 2 minutes |
| InterviewMetricsTargetDown | scrape `up=0` or expected job absent for 1 minute |
| InterviewUserDataDrift | actual user input drift 1 for 1 minute, operational telemetry and assessment younger than 120 seconds |
| InterviewUserPredictionDrift | same gates for actual user prediction drift |
| InterviewUserAssessmentStale | active serving version without a recent user assessment, held 2 minutes |

Simulation traffic does not trigger user-drift alerts. Missing flags never count as confirmed no drift. Alerting does not automate retraining/promotion/rollback. No Alertmanager/notification credentials or external notification channel is configured; these rules create Prometheus alert states only.

Docker is installed but the current user cannot access `/var/run/docker.sock`, including on retry outside the sandbox. No container build/start/restart was attempted. For real syntax and rule execution, the official **Prometheus/promtool 3.5.0** release was downloaded under `/tmp/person2-stage2-tools`, checksum verified against the release's `sha256sums.txt`:

```text
e811827af26d822afb09a4f28314f61b618b12cff5369835a67f674d8b46f39a
```

This is the validation-tool version, not a change to Person 3's image pins. `check_provisioning.py` verifies the unmodified deployment syntax, all rule expressions, all alert-unit cases, a temporary configuration resolving actual target/rule/credential file paths, and every dashboard query after substituting Grafana variables with explicit test values.

```bash
/tmp/person2-m2-venv/bin/python src/monitoring/check_provisioning.py \
  --params monitoring/prometheus/params.yaml
```

Observed native result: **5 alert rules, 11 alert cases and 20 dashboard/variable PromQL expressions validated successfully**. Credential-file validation uses a randomly generated test-only secret in a private temporary directory; it is deleted and never emitted. Grafana JSON/YAML parsing and datasource/provider/dashboard consistency are tested, but a live Grafana server was not accessible and actual provisioning/browser rendering remains a Person 3 integration check.

## Person 3 infrastructure handoff

Do not blindly add a second inference worker or duplicate the backend. Person 1 mounts the isolated router at **GET `http://backend:8000/metrics`** in the existing single-worker backend. It is not `/monitoring/metrics` and is not served by either Streamlit application.

Required deployment wiring, owned by Person 3:

| Service | Address / binding | Persistent writable path | Read-only configuration/secrets |
| --- | --- | --- | --- |
| backend | existing 8000; preserve localhost host binding | `/runtime/monitoring` including DB/WAL/SHM, worker lease and references | existing trusted bundles; `MLOPS_ADMIN_TOKEN` server-side secret |
| prometheus | `127.0.0.1:9090:9090`; backend reachable on trusted Docker network | `/prometheus` | config to `/etc/prometheus/prometheus.yml`, alerts to `/etc/prometheus/alerts.yml`, target file to `/etc/prometheus/targets/backend.yml`, matching admin secret to `/run/secrets/mlops_admin_token` |
| grafana | `127.0.0.1:3000:3000`; Prometheus reachable internally | `/var/lib/grafana` | generated `.ini`, provisioning dirs and dashboard dir; nonempty strong admin-password file at `/run/secrets/grafana_admin_password` |

Prometheus process flags: `--config.file=/etc/prometheus/prometheus.yml --storage.tsdb.path=/prometheus --storage.tsdb.retention.time=30d`. The 30-day TSDB setting is an explicit initial storage assumption, separate from SQLite prediction/history retention; it is in component params and requires owner agreement. Do not enable public admin/lifecycle endpoints. Set Grafana `INTERVIEW_PROMETHEUS_URL=http://prometheus:9090` (component default URL in params). Mount its generated provisioning children below `/etc/grafana/provisioning`, the dashboard file directory at `/var/lib/grafana/dashboards`, and `.ini` at the configured Grafana config path.

Grafana initial bootstrap uses its supported [file provider](https://grafana.com/docs/grafana/latest/setup-grafana/configure-grafana/#file-provider), not a committed password or the backend API token. Person 3 may provision the value from the agreed `GF_SECURITY_ADMIN_PASSWORD` environment secret into that protected file or coordinate equivalent secret-file wiring. Require a **nonempty**, non-default strong value before first startup; missing/unreadable file fails configuration expansion. Retain Grafana's persistent DB so credentials/settings survive recreation. Bootstrap config alone does not rotate the password of an already initialized Grafana DB; use Grafana's supported admin procedure for rotation. Do not enable anonymous access or put either service secret in dashboard JSON, datasource query strings or browser JavaScript.

Use the actual non-root UID/GID of each pinned image, verified by Person 3; do not assume this host user's IDs match those images. Provision writable volume directories owned by that service. Backend monitoring leaf directory mode must be **0700**, SQLite DB **0600**, no symlink or permissive existing directory. Prometheus/Grafana data volumes must be writable by their respective non-root users, not world-writable. Secret files must be read-only and readable only by the intended process (0400 owned by its runtime UID, or equivalent restricted group read where secret infrastructure requires it). Nonsecret configuration/dashboard files may be read-only 0644. On Fedora apply an appropriate private/shared SELinux volume label to each actual mount through Person 3's Compose configuration; do not change host-wide SELinux policy or chmod existing running-service data as a workaround.

Use separate persistent volumes for monitoring SQLite/references, Prometheus TSDB and Grafana DB. Do not share a mutable SQLite volume across multiple worker/controller replicas or hosts. Prediction-row retention/backup cleanup and historical/reference sidecar retention remain as documented in earlier handoffs. Configure the same backend/admin secret for Prometheus file scraping; do not pass it to the interview frontend. The separate dashboard access token remains Person 3's existing server-side gate.

Person 3 must preserve root-only `/metrics` routing/protection in any reverse proxy, add the pinned Python dependency to the agreed combined backend environment, coordinate Docker COPY/build-context allowlists for these public source/config files, and verify complete-stack persistence/scraping/Grafana provisioning with actual inference. No shared infrastructure file was edited here.

## Local demonstration commands

Create a separate environment, leaving Phase 2 environments untouched:

```bash
cd /home/likithshashidhar/MLOps
python3.11 -m venv /tmp/person2-stage2-venv
/tmp/person2-stage2-venv/bin/python -m pip install \
  -r requirements-phase3-monitoring.txt pytest==8.2.2
/tmp/person2-stage2-venv/bin/python -m pip check
```

Run the protected metrics-only review on configured **localhost:8002**:

```bash
read -r -s -p 'Local monitoring admin token: ' MLOPS_ADMIN_TOKEN
export MLOPS_ADMIN_TOKEN
/tmp/person2-stage2-venv/bin/python src/monitoring/metrics_demo.py \
  --params src/monitoring/demo_params/params.yaml
```

In a second terminal enter/export the same secret, then:

```bash
curl -i http://127.0.0.1:8002/metrics
curl -i -H "Authorization: Bearer ${MLOPS_ADMIN_TOKEN}" \
  http://127.0.0.1:8002/metrics
```

Expected: **401** with Bearer challenge without credentials, **200** Prometheus plaintext with credentials. The review has no inference adapter, so `interview_monitoring_ready` is **0**, active-model and prediction-count samples are absent, and only actual compatible preexisting assessment gauges can appear. No job recovery, reset or fake request traffic occurs. Counter families may have HELP/TYPE metadata without samples. Stop with Ctrl-C. This is a local component review, not a newly deployed backend or demonstration model result.

For the short-lived native scrape check (native tool paths are explicit under `phase3_observability.validation`; no Docker required):

```bash
/tmp/person2-m2-venv/bin/python src/monitoring/smoke_metrics.py \
  --params monitoring/prometheus/params.yaml
```

It starts only a temporary metrics-review process and temporary Prometheus on OS-selected loopback ports, private temporary storage and a random secret, queries actual scrape/metric values and stops both processes. Observed result: `scrape_up=1`, unauthenticated 401, authenticated 200, readiness `[0.0]`, active-model samples `[]`, prediction samples `[]`. This verifies live **isolated component scraping/authentication/protocol**, not Person 1's deployed inference or Grafana. It generated no prediction observations and touched no existing container.

After Person 1 wires the real hooks/router into the shared backend, the corresponding authenticated endpoint is `http://127.0.0.1:8000/metrics`; use actual website/user/simulation traffic to populate prediction histograms/counters. Grafana is then `http://localhost:3000/d/interview-phase3`, provisioned and access-controlled by Person 3. No existing port-8000 metrics integration is claimed by this change.

## Validation, corrected failures and remaining blockers

Tests exercise actual prometheus-client values and text parsing, exact family types/labels, finite label catalogs, concurrent same-token and same-event duplicates, capacity handling, rejection versus execution duration, instrumentation failure isolation, real SQLite/Evidently restoration and nullable performance, reset/source/schema separation, collection races, protected route behavior, malformed requests, private-secret handling, actual Phase 2 validation compatibility, Grafana JSON/YAML/config consistency and generator reproducibility. Test executor/series/category fixtures remain explicitly synthetic and are not real model results.

The first new score test assumed a dictionary's label order; the real exposition sorts labels. The test now indexes the explicit label keys while retaining exact numerical assertions. A metric-name validation regex initially omitted digits and truncated `macro_f1`; it now validates the complete exact name. Native alert execution was rerun from its required configuration directory after an initial wrong relative invocation. No production schema, threshold or existing test assertion was weakened.

Final validation: **317 monitoring tests passed** (all 256 existing cases plus 61 new cases); **53 frontend tests passed**. Ruff, compilation, isolated `pip check`, generated-artifact checks and `git diff --check` passed. No tests were skipped. Native validation passed all 5 alert rules, 11 alert cases and 20 dashboard/variable queries; the authenticated isolated scrape also passed.

Validation commands:

```bash
/tmp/person2-m2-venv/bin/python -m pytest tests/monitoring -o addopts='' -q
.venv/bin/python -m pytest -c frontend/pytest.ini \
  frontend/tests/test_frontend.py frontend/tests/test_redesign.py -o addopts='' -q
.venv/bin/ruff check src/monitoring src/api/monitoring_routes.py tests/monitoring
/tmp/person2-m2-venv/bin/python -m compileall -q src/monitoring tests/monitoring
/tmp/person2-m2-venv/bin/python -m pip check
/tmp/person2-m2-venv/bin/python src/monitoring/check_provisioning.py \
  --params monitoring/prometheus/params.yaml
git diff --check
```

API/TestClient and isolated native socket checks ran outside the restricted sandbox because the sandbox stalls Starlette's local thread/event-loop portal or restricts local sockets. Existing environments were not modified. The pinned `prometheus-client` was installed only into `/tmp/person2-m2-venv`; package versions are recorded in `PERSON2_STAGE2_ENVIRONMENT.txt`.

Remaining blockers:

- Person 1: final concrete runtime/attempt/error/lifecycle notifications and protected router mounting, truthful dependency readiness, real model execution across version switches and scrape verification in the shared backend.
- Persons 1/3: agreed shared configuration/catalog, Python packaging and private persistent storage/secret permissions.
- Person 3: complete-stack Prometheus target, live Grafana provisioning/rendering/login and persistent-volume restart verification; no Docker daemon access was available here.
- Shared contract: job-state numeric metric and exact per-partition insufficient/unavailable status metric require an explicit extension or agreed datasource solution. Those gaps are shown honestly, not represented by fake counts or healthy zeros.
- No native-alert notification delivery is configured; Alertmanager/external delivery would be separate agreed infrastructure work.

Exact files changed are listed in the final implementation report and can also be obtained with `git status --short`. No production drift results, ground-truth labels, model scores or performance measurements were fabricated.

## Exact changed files

- `docs/phase3/PERSON2_STAGE2_ENVIRONMENT.txt`
- `docs/phase3/PERSON2_STAGE2_HANDOFF.md`
- `monitoring/grafana/dashboards/interview-monitoring.json`
- `monitoring/grafana/grafana.ini`
- `monitoring/grafana/provisioning/dashboards/interview.yml`
- `monitoring/grafana/provisioning/datasources/prometheus.yml`
- `monitoring/prometheus/alerts.test.yml`
- `monitoring/prometheus/alerts.yml`
- `monitoring/prometheus/params.yaml`
- `monitoring/prometheus/prometheus.yml`
- `monitoring/prometheus/targets/backend.yml`
- `requirements-phase3-monitoring.txt`
- `src/monitoring/check_provisioning.py`
- `src/monitoring/demo_params/params.yaml`
- `src/monitoring/metrics.py`
- `src/monitoring/metrics_demo.py`
- `src/monitoring/metrics_routes.py`
- `src/monitoring/provisioning.py`
- `src/monitoring/smoke_metrics.py`
- `src/monitoring/storage.py`
- `tests/monitoring/metrics_params.yaml`
- `tests/monitoring/test_metrics.py`
- `tests/monitoring/test_metrics_routes.py`
- `tests/monitoring/test_provisioning.py`
