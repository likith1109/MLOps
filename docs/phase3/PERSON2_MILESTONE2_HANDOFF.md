# Person 2 Milestone 2: reference provenance and Evidently drift

Contract: `INTEGRATION_SPEC.md` sections 10–14, 18–21 and 23. This extends the
committed Milestone 1 component without changing `/predict`, shared API fields,
FastAPI lifecycle/model code, frontend, Docker, CI/CD or the separate dashboard.
There are no simulation endpoints, background jobs, metrics endpoints or services
started by this implementation.

## Approved source and reproducible reference

The approved source is the existing **training partition**, resolved from
`phase2_validation.train_path` in root `params.yaml`:
`data/processed/train.parquet`. Its expected SHA-256 is already pinned under
`phase2_experiments.train_sha256`:

```text
f8918ad16e914f231c979144282e02e3326b83207b75b038d1ec9a7d6db6a894
```

Read-only verification in this checkout matched that digest. Parquet metadata
reported **1,561 training rows** and the eight agreed dataset columns. No raw
records were printed. These are source-integrity observations, not prediction,
performance or drift results. No held-out file was read as reference data.

`load_reference_settings(params_path)` requires explicit
`phase3_monitoring.reference` settings. It cross-checks both the configured path
and digest against the existing approved Phase 2 train settings. Missing config,
missing data, non-training partition, checksum mismatch and incompatible feature
schema fail explicitly. There is no fallback to test/validation data, another
file, generated data or an unpinned reference. A direct `ReferenceSettings`
constructor is for trusted callers/tests; its source identity must be verified
just as strictly by the caller.

`load_training_cohort(settings)` reads the file bytes once, verifies the hash
before Parquet parsing, and reads only `question_id`, `question`,
`reference_answer`, `candidate_answer`. It never changes the dataset or splits.
It returns an **ephemeral backend-only** object, not an API/log record. Its
record mappings are immutable and excluded from repr. Person 1 must not expose
this object through the website, an endpoint or logs.

The fixed vocabulary uses the full training partition, not the selected cohort
or incoming traffic. The six reference features call the same existing
schema-1.0.0 extractor as Milestone 1. All original normalization/tokenization,
Jaccard, repeated-token OOV and null rules remain intact.

Selection keeps complete question groups. Groups rank deterministically by
SHA-256 of canonical `[selection_seed, question_id]`, with ID tie-breaking.
An explicit `max_questions` limits groups, not rows; null includes every group.
Rows within groups sort by canonical input digest. Group/row order in the source
does not change the selected cohort's content/order. A changed Parquet byte
revision still changes the tracked dataset identity.

A `ReferenceDistribution` stores only:

- Logical dataset ID, revision and verified file SHA-256; `partition=train`.
- Seed, group limit, selected group count and a cohort digest.
- Feature schema, vocabulary digest/token count, and six numeric/null features.
- Optional immutable runtime version/manifest SHA-256 and actual predicted classes.

It contains no questions, answers, transcripts, vocabulary tokens, training
labels, user IDs, filesystem source paths or credentials. Its `reference_id`
is a SHA-256 of its canonical declared content, with no changing build timestamp.
Identical inputs/configuration give identical identities and artifact bytes.

`save_reference` writes `<reference_id>.json` inside the configured private
reference directory, with atomic create-only semantics, file mode 0600 and an
owned directory mode 0700. It does not overwrite a conflicting artifact.
`load_reference(path, expected_reference_id=...)` validates the expected identity,
content digest, declared fields, nested feature schema and private permissions.
Existing permissive files/directories or symlink artifacts are rejected, not
silently chmodded. Reference JSON is private operational data, not a public report.

## Per-model prediction references: Person 1 handoff

Input features are prepared independently of the active model. Every bound model
reference retains the same cohort identity and features while identifying the
actual version and immutable runtime manifest.

```python
from src.monitoring.references import (
    load_reference_settings, load_training_cohort, prepare_reference,
    bind_model_reference, save_reference,
)

ref_settings = load_reference_settings(params_path)
vocabulary, input_reference = prepare_reference(ref_settings)
cohort = load_training_cohort(ref_settings)
```

Person 1 executes that exact ordered `cohort.records` through her authoritative
shared executor using **one captured runtime snapshot**. Build each prediction
payload from only `question`, `reference_answer`, `candidate_answer`; do not send
`question_id` to the strict prediction contract. Use the agreed existing
logging path/context; do not invent a new public source value. Keep these
reference-generation operations separate from actual-user windows. The returned
successful `PredictionEvent` objects are supplied in the cohort order:

```python
reference = bind_model_reference(
    input_reference,
    model_version=captured_version,
    runtime_manifest_sha256=captured_manifest_sha256,
    prediction_events=authoritative_cohort_events,
)
save_reference(reference, ref_settings.reference_dir)
```

This component does not define a `RuntimeSnapshot`, load a model, accept an
alternate predictor callback or duplicate inference. Person 1's adapter supplies
metadata from her finalized captured-runtime interface. She verifies that the
captured manifest/version generated the cohort events. The component checks
successful status, event count/order, actual event version and exact feature
agreement. It reads `predicted_quality`, **never `ground_truth` or training
`quality_label`**, to build the prediction distribution.

If `prediction_events=None`, the explicit model-bound reference supports data
checks only; prediction drift is `unavailable`. No training labels or guessed
classes are substituted. A new model gets its own bound prediction reference;
no version distributions are mixed. Reference preparation never auto-updates
from live traffic, and live changes never overwrite the fixed baseline.

## Actual statistical methods and results

`requirements-phase3-monitoring.txt` pins **Evidently 0.7.23** and includes the
unchanged frozen inference requirements. Monitoring-only dependencies are tested
in a separate Python 3.11 environment. Do not install this into the minimal
Phase 2 API environment, which deliberately excludes Parquet tooling.

The implementation uses the public `Dataset`, explicit `DataDefinition`,
`Report`, `ValueDrift` API with generated drift tests enabled. It verifies the
installed version and the returned metric/test schema, uses the numeric score
and Evidently's own SUCCESS/FAIL decision, and fails closed if the vendor
contract changes. There is no manual statistical substitute or generic score.
Only numeric features and canonical class strings are passed to Evidently.
`DO_NOT_TRACK=1` is forced before importing/running it; set it at process startup
as well. No Cloud service, text descriptor, LLM, report upload or remote model
is used. A test prohibits network connections during real calculations.

Explicit test policy in `tests/monitoring/reference_params.yaml`:

| Distribution | Method | Test threshold / meaning |
|---|---|---|
| Each of the six numerical features | `ks` | 0.05 two-sample KS p-value; pinned Evidently detects at `p <= threshold` |
| Same-version predicted classes | `jensenshannon` | 0.1 Jensen–Shannon **distance**; detects at `distance >= threshold` |
| Overall input drift | Fraction of drifted required features | Detect when share is at least configured 0.5 |

These are **unit/initial demonstration settings, not a calibrated production
policy**. KS is explicitly selected even for discrete/tied numerical counts;
its suitability/false-alarm behavior must be validated on authorized normal
traffic. Jensen–Shannon uses the pinned library's distance implementation
(natural-log default), not a p-value or confidence. Distances and p-values must
not be compared as though they share a scale.

Both distributions need the configured minimum valid support **per feature**.
Nulls drop independently; a partially missing row can still contribute to other
features. If any required feature lacks support, overall data drift is
`insufficient_data` with null count/share; calculated individual results remain
available. Dependency/statistical failures produce `unavailable`, not healthy
zeros. The private evidence records each feature's reference/current support.
Prediction drift has its own support and availability checks.

A single subthreshold drifting feature may coexist with overall `no_drift`.
Milestone 1's internal validator was corrected to allow this specification-defined
case while still requiring a measured count/share. No shared fields changed and
no existing test assertions were removed or weakened.

Performance uses only successful current events with internally supplied valid
human ground truth. Unlabeled windows retain null accuracy/F1/recall. Accuracy
and four-class macro-F1 are calculated from the labeled subset; undefined class
F1 contributes zero (standard `zero_division=0` convention), while recall for an
absent actual class remains null. Modified synthetic-answer test fixtures have
null ground truth. No real performance metric is claimed in this milestone.

## Window selection, assessment and persistence

`DriftAssessor.assess(...)` returns exactly the existing `MonitoringAssessment`
history schema from section 13. Runtime and vocabulary identities are explicit
arguments, not inferred from a static active-version setting. Version, manifest
or vocabulary mismatch produces unavailable drift states. An unimplemented
current feature schema is rejected explicitly rather than relabeled as 1.0.0.
Unsupported reference schemas are rejected during artifact validation.

Traffic is partitioned by model version, source and feature schema **before**
rolling selection. Only successful rows at or before the assessment clock and
at/after an optional start boundary are included. Actual-user traffic is the
default. Other versions, simulation sources, errors and future observations are
excluded. The latest configured window is ordered by timestamp/UUID. Mixed
simulation scenarios have null overall scenario rather than a false attribution.

`SQLiteStore.read_prediction_window(...)` reads the latest matching successful
rows with bound SQL, explicit limit and one query. Its start is inclusive and end
exclusive, following the shared query convention. It does not expose a route.

After shared configuration and captured runtime metadata are available:

```python
from datetime import datetime, timezone
from src.monitoring import load_settings
from src.monitoring.drift import DriftAssessor, load_drift_settings
from src.monitoring.schemas import clock_timestamp
from src.monitoring.storage import SQLiteStore

policy = load_drift_settings(params_path)
store = SQLiteStore(load_settings(params_path))
store.initialize()  # or reuse Person 1's already initialized component store
checked_at = datetime.now(timezone.utc)
events = store.read_prediction_window(
    model_version=captured_version, source="user", feature_schema_version="1.0.0",
    limit=policy.window_size, end_time=clock_timestamp(checked_at),
)
assessor = DriftAssessor(policy, ref_settings.reference_dir, clock=lambda: checked_at)
assessment = assessor.assess_and_persist(
    store, reference, events, model_version=captured_version,
    runtime_manifest_sha256=captured_manifest_sha256,
    vocabulary_digest=vocabulary.vocabulary_digest, source="user",
)
```

The caller may read this assessment's real status/ID but must not log raw cohort
payloads. Person 1 owns scheduling and the nonfatal telemetry boundary; run
assessment outside the inference timing/request path. Model changes require
selection of the matching immutable reference, not mutation of the old one.
No assumption is made about the finalized snapshot object's attribute layout.

`assess_and_persist` writes the immutable private reference and a private
`assessments/<result_id>.json` evidence sidecar before calling the existing
`SQLiteStore.append_assessment`. `reference_dataset_id` in the shared assessment
identifies that exact content-addressed reference artifact, whose manifest holds
source dataset/cohort provenance. The sidecar records policy, actual installed
and expected Evidently versions, support and prediction-test details without
extending the shared response schema or saving vendor report widgets/raw inputs.

An assessment DB write failure is explicit, never reported as successful history.
There is no cross-filesystem/SQLite transaction: a failed DB write can leave an
orphaned private artifact. Person 3 must apply historical-assessment retention to
these evidence files and clean unreferenced artifacts through coordinated
maintenance. Prediction-row retention must not delete fixed reference baselines.
Exports remain private/reviewed; no production artifact has been published.

## Configuration and remaining integration requirements

Shared `params.yaml` was not edited. Reference preparation requires these keys
under the coordinated `phase3_monitoring.reference` mapping:

- `dataset_path`, `expected_sha256`, `dataset_id`, `dataset_revision`, `partition`.
- `reference_dir` (overridden by `MLOPS_REFERENCE_DIR`).
- `selection_seed`, `max_questions` (positive group limit or explicit null).

The existing Phase 2 training path/hash remain the approval anchors. Drift policy
requires `phase3_monitoring.drift` keys: `minimum_sample_size`, `window_size`,
`numerical_method`, `feature_thresholds` (all six names), `drift_share`,
`prediction_method`, `prediction_threshold`. There are no hidden thresholds or
reference paths. The test config is synthetic and is not a production fallback.

Current blockers/requirements:

1. Shared reference/drift configuration and threshold calibration are not yet
   agreed/applied. The approved training file is available, but no production
   reference artifact or live drift history was generated with substitute config.
2. Person 1's finalized executor/snapshot/model-change adapter must supply the
   real ordered cohort predictions and immutable runtime metadata. No real
   model-specific prediction baseline exists from this milestone.
3. Person 3 must provision private persistent reference/evidence directories,
   consolidate dependencies/packaging, and coordinate historical cleanup. No
   Compose, image, CI/CD or dashboard change was made here.
4. No live credentials are needed for local file preparation or statistical
   assessment. W&B access/publication is not used. Frozen model compatibility
   still belongs to Person 1; numerical dependency agreement is not an actual
   private-bundle load or prediction test.

## Reproduction and evidence

From the repository root, create a separate environment (the /tmp environment
below was used for this validation), keeping the existing API/frontend envs:

```bash
python3.11 -m venv /tmp/person2-m2-venv
/tmp/person2-m2-venv/bin/python -m pip install -r requirements-phase3-monitoring.txt pytest==8.2.2
DO_NOT_TRACK=1 /tmp/person2-m2-venv/bin/python -m pytest tests/monitoring -o addopts='' -q
/tmp/person2-m2-venv/bin/python -m pip check
.venv/bin/python -m ruff check src/monitoring tests/monitoring
.venv/bin/python -m compileall -q src/monitoring tests/monitoring
```

Validation environment package versions are recorded in
`PERSON2_MILESTONE2_ENVIRONMENT.txt` without paths/URLs/credentials. The isolated
installation matches every `requirements-inference.txt` pin, including NumPy
2.4.6, Pandas 3.0.6, SciPy 1.17.1 and Scikit-learn 1.9.1; Pydantic is 2.14.3.
`pip check` reports no broken requirements. Existing environments were not changed.

Tests use explicitly synthetic training Parquet and transport fixtures, with
actual checksums, feature extraction and real Evidently calculations. They are
not production predictions, new ground-truth labels or real monitoring history.
They cover normal/shifted/insufficient batches, per-feature null support,
partitioning, immutable reference reproduction/privacy/integrity, runtime/schema
mismatch, vendor output/version checks and actual SQLite history roundtrips.

Primary references for the reviewed pinned adapter:

- [Evidently 0.7.23 release](https://pypi.org/project/evidently/0.7.23/).
- [Current data-drift concepts](https://docs.evidentlyai.com/metrics/explainer_drift).
- [Pinned public ValueDrift implementation](https://github.com/evidentlyai/evidently/blob/v0.7.23/src/evidently/metrics/column_statistics.py).
- [Pinned KS implementation](https://github.com/evidentlyai/evidently/blob/v0.7.23/src/evidently/legacy/calculations/stattests/ks_stattest.py).
- [Pinned Jensen–Shannon implementation](https://github.com/evidentlyai/evidently/blob/v0.7.23/src/evidently/legacy/calculations/stattests/jensenshannon.py).

Final executed validation in this checkout: **121 monitoring tests passed in
11.09 seconds**, including all 81 existing Milestone 1 tests; the **53 existing
frontend unit/UI tests passed in 24.82 seconds** in their unchanged environment.
Ruff, Python compilation and `git diff --check` passed. No tests were skipped in
these runs. These results do not claim live backend/private-bundle inference or
production threshold calibration.
