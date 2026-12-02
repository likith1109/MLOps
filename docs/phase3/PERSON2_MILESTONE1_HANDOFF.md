# Person 2 Milestone 1: monitoring metadata and SQLite

Implementation contract: `docs/phase3/INTEGRATION_SPEC.md`, particularly sections
10–13, 17–21 and 23. This component does not change the prediction endpoint,
model runtime, frozen inference environment, frontend or infrastructure.

## Delivered scope

- Exact `PredictionEvent` and `MonitoringFeatures` field sets, with immutable,
  keyword-only dataclasses and strict validation. Nullable measurements stay
  null. Extra fields, nonfinite values and free-form error messages are rejected.
- Model-independent schema `1.0.0` extraction: NFKC → casefold → Unicode
  whitespace collapse/strip; `[^\W_]+` tokens; repeated-token word counts;
  normalized code-point character counts; token-set Jaccard; repeated-token OOV.
  HTML/punctuation remain in normalized text. Empty unions and unavailable
  vocabulary yield null derived values; partially missing inputs retain the
  independent features. `feature_support` counts nonnull support per feature.
- An immutable training-token union with dataset ID, dataset revision, training
  partition, schema version, token count and SHA-256 provenance. The token digest
  hashes UTF-8 JSON of the sorted unique tokens, `ensure_ascii=False` and compact
  separators. Row ordering/repetition does not change this digest. No incoming
  answer is added to the vocabulary.
- Private SQLite storage, WAL, full synchronization, foreign keys, parameterized
  values and a fresh connection per operation. Writer transactions protect
  vocabulary binding plus event insertion and compare/update job transitions.
- Separate prediction, operational-error, simulation-job and assessment storage.
  Typed aggregate assessment schemas prevent an arbitrary JSON metadata channel.
  Job persistence/restart recovery is provided; no simulation executes here.
- Nonfatal logging callbacks, immutable diagnostic snapshots, UTC retention and
  explicit lifecycle/maintenance methods. No Prometheus/Evidently dependency.

All identifiers must be machine identifiers, not paths, prose, email addresses,
credentials or user identifiers. Callers must supply trusted internal metadata;
syntax validation cannot determine whether an arbitrary identifier is a secret.
`ground_truth` can only contain a canonical human-derived class supplied by the
trusted internal simulation path. The library never creates labels.

## Person 1 callable handoff

```python
from src.monitoring import (
    MonitoringService,
    PredictionEvent,
    build_vocabulary,
    load_settings,
)

# params_path is the coordinated params.yaml location.
settings = load_settings(params_path)
# verified_training_rows come from the agreed, verified versioned train split.
vocabulary = build_vocabulary(
    verified_training_rows,
    dataset_id=verified_dataset_id,
    dataset_revision=verified_dataset_revision,
    partition="train",
)
monitoring = MonitoringService(settings, vocabulary)
monitoring.initialize()

feature_callback = monitoring.extract_monitoring_features
prediction_callback = monitoring.record_prediction  # monitoring itself is callable
```

The shared execution path remains Person 1's responsibility. It should:

Configuration loading and construction must also sit inside the nonfatal
telemetry initialization guard: a missing monitoring configuration must not
prevent the independently valid model runtime from serving predictions.

1. Validate/preprocess and capture the authoritative runtime snapshot.
2. Execute inference through its existing shared executor; measure only inference
   with a monotonic clock, excluding extraction, SQLite and other telemetry.
3. Pass **original request strings**, not model-cleaned text, to
   `feature_callback(candidate_answer, reference_answer)`. The same extractor
   must process reference training data. Do not reuse B0's preprocessing or
   internal cosine feature for monitoring.
4. Construct `PredictionEvent` with the server UUID, UTC RFC 3339 timestamp,
   actual captured version, actual class, measured `latency_ms`, feature fields
   and internally controlled context. Protect event construction as well as the
   callback in the inference path's nonfatal telemetry boundary.
5. Invoke `prediction_callback(event)` exactly once per executed prediction.
   The callback returns `None` and suppresses storage/extraction operational
   failures; it never supplies a fallback prediction or static model version.

Use the exact three event sources: `user`, `simulation_normal`,
`simulation_drift`. Public-user context has null scenario, batch and ground truth.
Simulation metadata must never come from arbitrary public `/predict` fields.

Failure attribution:

| Situation | Callable and storage behavior |
|---|---|
| Invalid body, rejected preprocessing, unavailable runtime | `record_prediction_error(model_version=..., source=..., code=...)`: counter only; no DB row. Pass `None` without a captured snapshot. |
| Inference fails after valid preprocessing/snapshot | One `PredictionEvent(status="error", predicted_quality=None, error_code=...)`; retains the captured version and increments the operational error counter. |
| Successful inference | One success event with the returned category/version and measured duration. |
| Unexpected feature extraction failure | All six features null, feature readiness false; sanitized operational error if storage works. |
| Event write failure | Logging-error count increments, storage readiness false; sanitized error row if possible, otherwise constant logger message and in-memory diagnostics. |

`PredictionEvent.model_version` remains nullable as specified. A null-version
error passed to `record_prediction` is counted but never inserted. `unavailable`
is used only in diagnostic counter keys for absent runtime metadata; the service
never substitutes it for a null database version. Duplicate event IDs are
rejected atomically and reported as logging failures, never overwritten. Hooks
must not double-count by calling both error interfaces for one inference failure.

`monitoring.state()` is a thread-safe **internal component diagnostic**, not a
new shared API response or Prometheus implementation. It exposes readiness,
feature/storage readiness, error counters by version/source, and feature/storage
failure counts. These counters cover this process lifetime. They are not model
performance metrics. Missing vocabulary degrades feature readiness while counts
and Jaccard remain usable and OOV remains null.

A vocabulary identity is bound to each `(model_version, feature_schema_version)`
when an event is first written with a vocabulary. A conflicting identity rejects
that write atomically, preserves prior rows and keeps the service degraded even
if unrelated maintenance succeeds. Resolve with the correct reference identity;
do not change a frozen vocabulary silently. Multiple services with distinct
vocabularies can share storage for distinct model versions. Person 1 must choose
the callback appropriate to the captured runtime/reference definition.

No runtime capture/execution stubs, second model loader, inference implementation,
API router or frontend logging integration have been added.

## Initialization, storage and retention

The constructor/import performs no I/O. One lifecycle coordinator initializes
storage before accepting callbacks. Concurrent prediction operations use separate
SQLite connections and bounded configured lock waits. This does not authorize
multiple inference workers or concurrent lifecycle owners.

On POSIX, the DB's immediate parent must be owned by the service user with mode
`0700`, and the DB must have mode `0600`. Newly created leaf directories/files
use those modes. Existing permissive paths, symlink DB paths, unrelated DBs and
unknown/damaged schema versions are rejected, not chmodded or migrated. Person 3
must provision the private writable volume and its SQLite sidecars accordingly.

Tables:

| Table | Purpose |
|---|---|
| `prediction_events` | Exact event fields, including captured inference-error events; no raw inputs |
| `operational_errors` | UUID, UTC timestamp, nullable version, source, kind and sanitized machine error category only |
| `vocabulary_provenance` | Version/schema training identity and digest; no vocabulary tokens or training rows |
| `simulation_jobs` | Agreed job fields plus internal seed/source/scenario/timestamps; no input payloads |
| `monitoring_assessments` | Typed section-13 aggregate history; no arbitrary JSON extras |

`SQLiteStore.insert_job`, `update_job`, `get_job`, `append_assessment` and
`get_assessment` are storage primitives only. They do not accept jobs through
HTTP, calculate progress, generate results or run drift detection.
`mark_interrupted_jobs(timestamp=...)` must be called **once by the startup
coordinator after a restart, before accepting any jobs**. It marks queued/running
jobs failed with `interrupted`, preserving processed counts and captured version.
It is explicit so another service instance cannot interrupt live work merely
by opening the DB.

`initialize()` prunes expired records. Person 1's later lifecycle scheduler must
also call `monitoring.apply_retention()` periodically; this milestone starts no
scheduler/thread. UTC timestamps are canonicalized before storage. Prediction
and operational-error rows older than their configured cutoff are deleted;
exact-cutoff rows remain. Job and assessment retention are configured separately.
Active jobs are retained; referenced assessments remain until the referencing
job is eligible for removal. No reset operation or historical-evidence deletion
is performed here.

Secure deletion is enabled and retention attempts a truncating WAL checkpoint.
A reader-pinned checkpoint is reported as a retention failure/degraded condition
until retried, even if logical deletion already committed. An unreadable or
unwritable DB cannot persist its own failure; diagnostics and sanitized logs
remain available. There are no raw exception traces or event reprs in logs.

This component creates no backups or exports. Person 3 must apply the same
prediction-row retention to external copies, snapshots and exports; pruning the
live DB does not purge an independently copied file. Authentication for future
administrative reads belongs in the later router/shared backend wiring.

## Configuration boundary and pending decisions

No shared `params.yaml` or infrastructure file was edited. `load_settings(path)`
expects a proposed `phase3_monitoring` mapping with these **required** settings:

| Key | Type / contract |
|---|---|
| `database_path` | Persistent path; relative paths resolve against the supplied params.yaml; overridden by `MLOPS_MONITORING_DB` |
| `sqlite_busy_timeout_ms` | Positive integer; operational timeout requires team selection |
| `prediction_retention_days` | Positive integer; specification's initial policy is 30 days |
| `error_retention_days` | Positive integer; initial row-retention policy also applies to operational row logs |
| `assessment_retention_days` | Positive integer or explicit null to retain historical assessments |
| `job_retention_days` | Positive integer or explicit null to retain job evidence |

Missing configuration fails explicitly; there is no hidden production DB path
or retention default. The test-only `tests/monitoring/params.yaml` is a unit
fixture, not a deployment configuration. Coordinate the namespace/values and
historical-retention policy before adding them to shared params.yaml. Person 3's
specified target is `/runtime/monitoring/predictions.sqlite3` with persistent
private storage. `MLOPS_REFERENCE_DIR` is not consumed yet: this milestone writes
no reference artifacts or vocabulary token files.

Other outstanding handoffs: verified training-data identity/access from Person 1,
backend callbacks and periodic retention scheduling, one-time job recovery on
restart, administrative access controls when routes are added, and persistence/
backup policies and packaging from Person 3. No new production reference cohort
or model compatibility claim has been generated in this milestone.

## Dependencies and validation

Core modules use only the Python standard library. The optional YAML loader uses
existing PyYAML; no dependency was installed or requirement file changed.
Validation environment: Python 3.11.18, SQLite 3.51.2, pytest 8.2.2, PyYAML 6.0.3,
Ruff 0.16.9. No API/model runtime is imported or executed by these tests.

```bash
.venv/bin/python -m pytest tests/monitoring -o addopts='' -q
.venv/bin/python -m ruff check src/monitoring tests/monitoring
.venv/bin/python -m compileall -q src/monitoring tests/monitoring
```

The tests use explicitly synthetic text/events and temporary private databases.
Their categories are schema fixtures, not actual model predictions, human labels
or evaluation results. Coverage includes Unicode/token semantics, immutable
vocabulary provenance, schema/privacy enforcement, concurrent writes, atomic
rollback, version attribution, nonfatal failures, WAL cleanup, persistence,
retention boundaries and explicit interrupted-job recovery.

Executed in this checkout: 81 component tests passed. Running those together
with the 53 existing frontend unit/UI tests completed with **134 passed in
24.42 seconds**. Ruff and Python compilation checks passed. The frontend/API
integration suite requiring the model runtime/private bundle was not run, and
no live inference or production reference-generation result is claimed.
