# Person 2 monitoring integration handoff

This handoff applies sections 7–8, 10–11, 13–14, 16, 19 and 23–25 of the [integration specification](INTEGRATION_SPEC.md). B0 remains the initial serving model. Model training is independent of this handoff.

Verification used a deterministic fixture predictor. The handoff tests cover public and simulation execution, one call per prediction, runtime version attribution, error rows and telemetry isolation. A standalone ASGI check also exercised degraded startup and verified the public 503 response. The private B0 bundle was unavailable in this checkout.

## Implemented shared Python surface

| Module | Name and signature |
|---|---|
| `src.api.model_runtime` | `RuntimeSnapshot(predictor: BundlePredictor, model_version: str, configuration_id: str, supported_classes: tuple[str, ...], question_used_as_feature: bool, limitations: tuple[str, ...])` |
| `src.api.app` | `PredictionRequest(question: str, reference_answer: str, candidate_answer: str)` |
| `src.api.app` | `PredictionResponse(predicted_quality: str, model_version: str)` |
| `src.api.app` | `PredictionContext(source: PredictionSource, scenario: str \| None = None, batch_id: str \| None = None, ground_truth: str \| None = None)` |
| `src.api.app` | `create_app(settings: APISettings \| None = None, *, extract_monitoring_features: Callable[[str, str], MonitoringFeatures] \| None = None, record_prediction: Callable[[PredictionEvent], None] \| None = None, on_model_changed: Callable[[ModelChangeEvent], None] \| None = None) -> FastAPI` |
| App instance | `app.state.capture_runtime() -> RuntimeSnapshot \| None` |
| App instance | `app.state.execute_prediction(payload: PredictionRequest, *, runtime: RuntimeSnapshot, context: PredictionContext) -> PredictionResponse` |

The snapshot is a frozen dataclass. Its predictor is a strong reference owned by Person 1. Consumers treat the predictor as read-only and pass the snapshot back to the executor. The verified bundle manifest supplies the model version and configuration. Snapshot capture and publication share a lock. The lock is released before inference and callbacks. B0 preprocessing and the frozen predictor stay intact. A valid attempt calls `predict_one` exactly once, and the public route and batch executor take the same path. Health and model info read the current snapshot. Prediction responses and telemetry read the captured snapshot, including during a future model transition.

`PredictionSource` is `Literal['user', 'simulation_normal', 'simulation_drift']`. Use only server-created simulation context. `ground_truth` is a canonical class from existing human-derived evidence or null. The public route always uses `user` with null scenario, batch and ground truth.

### Feature and event callbacks

Person 2 supplies synchronous, thread-safe callables to Person 1:

```python
def extract_monitoring_features(
    candidate_answer: str, reference_answer: str
) -> MonitoringFeatures: ...

def record_prediction(event: PredictionEvent) -> None: ...
```

Both record types are frozen dataclasses from `src.api.app`. `MonitoringFeatures` contains `feature_schema_version: str`, the four nullable integer fields `candidate_word_count`, `candidate_char_count`, `reference_word_count`, `reference_char_count`, and the nullable float fields `lexical_similarity` and `lexical_oov_ratio`. Use the same Section 11 feature extractor for incoming and reference data.

`PredictionEvent` contains those seven fields at the top level plus:

| Fields | Python type |
|---|---|
| `prediction_id`, `timestamp` | `str` (server UUID and UTC ISO 8601) |
| `model_version`, `predicted_quality` | `str \| None` |
| `latency_ms` | `float` (monotonic elapsed inference time) |
| `source` | `PredictionSource` |
| `scenario`, `batch_id`, `ground_truth` | `str \| None` |
| `status` | `Literal['success', 'error']` |
| `error_code` | `str \| None` |

Use `dataclasses.asdict(event)` to get the flat storage shape. The extractor receives the original candidate and reference strings to apply the independent monitoring normalization. Discard raw text after extraction. The event contains no raw text. Emitted rows currently always have a captured version. Null feature fallback uses the schema version in `params.yaml`.

### Error and telemetry boundaries

| Outcome | HTTP or executor behavior | Prediction row |
|---|---|---|
| Invalid request body | Existing sanitized public 422 | None |
| Invalid after frozen preprocessing | 422 `invalid_answer` | None |
| Runtime unavailable | Public 503 `model_unavailable`; scheduler rejects acceptance | None |
| Predictor exception or invalid class | 500 `prediction_failed` | Error row with captured version and null class |
| Valid model output | 200 / `PredictionResponse` | Success row |
| Feature extraction or write failure | Sanitized operational log. Keep inference outcome. | Null features on extraction failure. A failed write may leave the event unavailable. |

The recorder is called once per emitted event and should use `prediction_id` as its unique key. Person 2 owns storage and recovery, metrics and monitoring readiness. The typed operational counter hook below is pending approval. Existing prediction and validation response bodies are unchanged.

## Pinning at simulation acceptance

In the authorized enqueue path, check capacity and capture once while acceptance is serialized with reset. If no runtime is available, return the Section 17 503 envelope and enqueue nothing. Keep the snapshot in memory with the job. Store its version in the durable run metadata and the 202 response. A worker retains the snapshot for the full batch and final assessment. Release it at terminal job completion. Following restart, mark interrupted queued/running jobs failed as specified in Section 13.

```python
from fastapi import HTTPException

from src.api.app import PredictionContext, PredictionRequest

# Inside the authorized job-acceptance path
capture_runtime = request.app.state.capture_runtime
execute_prediction = request.app.state.execute_prediction
pinned = capture_runtime()
if pinned is None:
    raise HTTPException(
        status_code=503,
        detail={"code": "service_unavailable", "message": "No serving model is available."},
    )
# Save pinned in the in-memory job and pinned.model_version in its metadata.

# Inside a worker, repeat only this call for each already validated item.
result = execute_prediction(
    PredictionRequest(
        question="What is a stack?",
        reference_answer="A LIFO data structure.",
        candidate_answer="It returns the most recently added item first.",
    ),
    runtime=pinned,
    context=PredictionContext(source="simulation_normal", batch_id=run_id),
)
```

The worker should receive the executor and snapshot via its job dependencies, without retaining the HTTP request object. Run synchronous inference off the event loop. Keep SQLite access thread-safe and bounded. Use one FastAPI worker initially, with concurrent requests and background work in that process. Simulation reset returns 409 while a job is queued or running.

## Implemented model-change notification boundary

`src.api.model_runtime.ModelChangeEvent` is a frozen dataclass with `action: Literal['promotion', 'rollback']`, `previous_model_version: str | None`, `model_version: str`, `activated_at: str` (UTC ISO 8601), and `audit_id: str`. Inject `on_model_changed(event: ModelChangeEvent) -> None` into `create_app`. The app exposes `app.state.runtime_state` for Person 1's governance wiring.

Person 1 calls `RuntimeState.commit_and_publish(snapshot: RuntimeSnapshot, *, commit: Callable[[RuntimeSnapshot | None, RuntimeSnapshot], ModelChangeEvent]) -> ModelChangeEvent` after loading and checking the candidate. The commit function rechecks the expected version and eligibility against the supplied snapshots and returns only after committing active state and the audit event. A raised transaction error leaves the previous runtime published and emits no event. The helper publishes the new snapshot before calling the hook. It calls the hook outside the publication lock, with management operations still serialized. If the hook raises, the helper logs the audit ID, model version and exception type, then returns the successful transition. Startup and teardown emit no model-change events.

The helper is exercised with SQLite fixture transactions for promotion and rollback, including failure of both transactions and notifications. Production governance routes and their SQLite integration are later Person 1 work. Person 2's callback should enqueue bounded work and return promptly. It may capture the runtime and must avoid re-entering management operations. Use the audit ID for deduplication and reconcile with the current snapshot at startup. The hook does not replay predictions or write prediction rows.

### Import and concurrency review

Keep the dependency from the monitoring implementation to shared types one-way. Within Person 2's modules, use postponed annotations and `TYPE_CHECKING` for annotation-only imports. Person 1 must avoid importing the monitoring service or router at module top level in `src.api.app`. Supply them through composition after the shared module is initialized. If router models need runtime imports and composition alone becomes awkward, propose moving shared prediction types to `src.api.contracts`, re-export the existing names from `src.api.app`, and coordinate the move with Person 2 and the packaging owner. This handoff keeps the current import paths.

Prediction callbacks can run concurrently from HTTP worker threads and the simulation worker. Use independent SQLite connections or a bounded synchronized writer. Scope database transactions to one event, deduplicate by prediction ID, and avoid calling inference or the recorder again from feature, metrics or notification callbacks. The runtime transition lock does not cover feature computation or logging. The public request-validation path and monitoring job acceptance each own their distinct error boundary.

## Exact proposals for team approval

These seams are specified below for review. They are not required to begin implementing the monitoring service, feature extractor, recorder or batch worker.

- **Counters and readiness.** Define `OperationalPredictionEvent` in `src.api.app` with `model_version: str | None`, `source: PredictionSource` and `code: Literal['invalid_request', 'invalid_answer', 'model_unavailable', 'prediction_failed', 'feature_extraction_failed', 'prediction_logging_failed']`. Person 2 implements `record_operational_event(event: OperationalPredictionEvent) -> None`. Emit the first four codes into the prediction-error counter; use the last two for degraded monitoring status and count failed writes in the logging-error counter. Capture effective version when known, and use the spec's unavailable label otherwise. The scheduler handles no-model rejection; the executor handles inference and preprocessing outcomes. The operational callback itself is isolated from prediction and management outcomes.
- **Lifecycle.** Person 2 implements `create_monitoring_service(*, capture_runtime: Callable[[], RuntimeSnapshot | None], execute_prediction: PredictionExecutor) -> MonitoringService` in `src.monitoring.service`, where `PredictionExecutor` is a callable protocol with the executor signature above. The service provides `async startup() -> None`, `async shutdown() -> None` and the four synchronous feature, record, notification and operational methods above. Person 1 creates and starts it in the `create_app` lifespan after publishing the startup snapshot (possibly absent) and binds it to `application.state.monitoring_service`. Startup failure should leave inference available and monitoring unavailable. Stop accepting jobs and drain or terminally fail interrupted jobs on shutdown before releasing runtime ownership. Ensure a partial startup is cleaned up.
- **Router.** Person 2 exports `router: APIRouter` from `src.api.monitoring_routes` with the spec's route paths. Router handlers obtain the service from `request.app.state.monitoring_service`. Person 1 includes the router once in `src.api.app.create_app` before returning the app. Apply the agreed administrative auth to monitoring endpoints and separate monitoring-network access rules to `/metrics`. Person 3 coordinates any Docker and GHCR source allowlist updates when these modules land.

Person 1 owns runtime snapshots, inference, version attribution, the committed publication boundary and future governance wiring and shared `app.py` wiring. Person 2 owns the monitoring service, router, feature extraction, prediction database, metrics, simulation execution and assessment. No new public API fields are part of this handoff.
