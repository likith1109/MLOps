"""Local FastAPI adapter for the immutable Phase 2 B0 inference bundle."""
from __future__ import annotations

import logging
import os
import sys
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from importlib.util import find_spec
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Any, AsyncIterator, Callable, Literal
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, StrictStr, field_validator

from src.api.model_runtime import ModelChangeEvent, RuntimeSnapshot, RuntimeState, load_predictor
from src.inference.predict import clean_record
from src.utils.phase2_common import ROOT, load_params

LOGGER = logging.getLogger(__name__)

if TYPE_CHECKING:
    from src.api.model_management import CatalogEntry

PredictionSource = Literal['user', 'simulation_normal', 'simulation_drift']


@dataclass(frozen=True)
class PredictionContext:
    """Server-controlled metadata for one prediction."""

    source: PredictionSource
    scenario: str | None = None
    batch_id: str | None = None
    ground_truth: str | None = None


@dataclass(frozen=True)
class MonitoringFeatures:
    """Privacy-safe measurements computed independently of the serving model."""

    feature_schema_version: str
    candidate_word_count: int | None = None
    candidate_char_count: int | None = None
    reference_word_count: int | None = None
    reference_char_count: int | None = None
    lexical_similarity: float | None = None
    lexical_oov_ratio: float | None = None


@dataclass(frozen=True, kw_only=True)
class PredictionEvent(MonitoringFeatures):
    """Flat event using the integration specification's prediction-log schema."""

    prediction_id: str
    timestamp: str
    model_version: str | None
    predicted_quality: str | None
    latency_ms: float
    source: PredictionSource
    scenario: str | None
    batch_id: str | None
    ground_truth: str | None
    status: Literal['success', 'error']
    error_code: str | None


@dataclass(frozen=True)
class APISettings:
    """Non-secret application settings loaded from params with one path override."""
    bundle: Path
    manifest_filename: str
    expected_manifest_sha256: str
    expected_version: str
    expected_configuration: str
    limitations: tuple[str, ...]
    host: str
    port: int
    workers: int
    log_level: str


def read_settings() -> APISettings:
    """Resolve INTERVIEW_MODEL_BUNDLE relative to the worktree when not absolute."""
    cfg = load_params()['phase2_api']
    bundle = Path(os.environ.get(cfg['bundle_environment_variable'], cfg['bundle_path']))
    if not bundle.is_absolute():
        bundle = ROOT / bundle
    return APISettings(bundle.resolve(), cfg['manifest_filename'], cfg['expected_manifest_sha256'], cfg['expected_model_version'], cfg['expected_configuration'], tuple(cfg['public_limitations']), cfg['host'], cfg['port'], cfg['workers'], cfg['log_level'])


class PredictionRequest(BaseModel):
    """Strict three-string HTTP contract; wrapper owns actual training-time cleaning."""
    model_config = ConfigDict(extra='forbid', strict=True)
    question: StrictStr
    reference_answer: StrictStr
    candidate_answer: StrictStr

    @field_validator('question', 'reference_answer', 'candidate_answer')
    @classmethod
    def nonempty(cls, value: str) -> str:
        """Reject empty/whitespace inputs without altering accepted text."""
        if not value.strip():
            raise ValueError('must not be empty or whitespace-only')
        return value


class PredictionResponse(BaseModel):
    """Only information actually produced by the classifier is returned."""
    predicted_quality: str
    model_version: str


class HealthResponse(BaseModel):
    """Application liveness and startup model readiness are separate signals."""
    status: str
    model_ready: bool


class ModelInfoResponse(BaseModel):
    """Public model information deliberately excludes local/provenance metadata."""
    model_version: str
    supported_classes: list[str]
    question_used_as_feature: bool
    limitations: list[str]


def unavailable() -> HTTPException:
    """Return a clear operational failure without paths, exceptions or secrets."""
    return HTTPException(status_code=503, detail={'code': 'model_unavailable', 'message': 'Model bundle unavailable or invalid; check server setup.'})


def register_metrics_router(
    application: FastAPI, provider: Callable[[], Any],
) -> Callable[[], Any]:
    """Mount the existing protected endpoint independently of optional startup."""
    if (find_spec('src.monitoring') is not None
            and find_spec('src.monitoring.metrics_routes') is not None):
        from src.monitoring.metrics_routes import create_metrics_router

        application.include_router(create_metrics_router(metrics_provider=provider))
    return provider


def create_app(
    settings: APISettings | None = None,
    *,
    extract_monitoring_features: Callable[[str, str], MonitoringFeatures] | None = None,
    record_prediction: Callable[[PredictionEvent], None] | None = None,
    on_model_changed: Callable[[ModelChangeEvent], None] | None = None,
    _demo_catalog: Path | None = None,
) -> FastAPI:
    """Construct an app that attempts model loading exactly once per lifespan."""
    settings = settings or read_settings()
    params = load_params()
    monitoring = None
    monitoring_path = os.environ.get('MLOPS_MONITORING_PARAMS' if _demo_catalog is None else 'MLOPS_DEMO_MONITORING_PARAMS')

    def notify(event: ModelChangeEvent) -> None:
        """Notify monitoring only after publication and retain the explicit handoff hook."""
        try:
            if monitoring is not None:
                monitoring.set_runtime(event.model_version)
        finally:
            if on_model_changed is not None:
                on_model_changed(event)

    runtime_state = RuntimeState(notify)
    feature_schema_version = (
        load_params()['phase3_monitoring']['feature_schema_version']
        if record_prediction is not None or monitoring_path else None
    )

    capture_runtime = runtime_state.capture
    def load_b0() -> RuntimeSnapshot:
        """Load the unchanged frozen baseline through the existing trust anchor."""
        predictor = load_predictor(settings.bundle, settings.manifest_filename, settings.expected_manifest_sha256,
                                   settings.expected_version, settings.expected_configuration)
        return RuntimeSnapshot(
            predictor, predictor.manifest['bundle_version'], predictor.manifest['selected_configuration'],
            tuple(predictor.labels[key] for key in sorted(predictor.labels)),
            'question' in predictor.preprocessing['predictive_columns'], settings.limitations,
            settings.expected_manifest_sha256,
        )

    def load_release(entry: CatalogEntry) -> RuntimeSnapshot:
        """Use the frozen B0 path or a verified offline candidate adapter."""
        if entry.model_version == settings.expected_version:
            return load_b0()
        from src.models.phase3.candidate_bundle import CandidatePredictor

        predictor = CandidatePredictor(entry.path, settings.manifest_filename, entry.digest, entry.model_version, entry.configuration_id)
        if _demo_catalog is None and predictor.manifest['approval_status'] != 'approved':
            raise ValueError('Release manifest does not authorize production serving')
        if predictor.labels != params['data']['target_classes']:
            raise ValueError('Release has an incompatible class mapping')
        limitations = (
            'Experimental educational feedback, not validated for automated hiring.',
            'Trained on narrow-domain Mohler short answers. Candidate failed the production validation gates.',
        )
        return RuntimeSnapshot(predictor, entry.model_version, entry.configuration_id,
                               tuple(predictor.labels[key] for key in sorted(predictor.labels)),
                               predictor.features.recipe.question, limitations, entry.digest)

    # The existing source-only image excludes new Phase 3 modules until Person 3 updates its allowlist.
    management = None
    if find_spec('src.api.model_management') is not None:
        from src.api.model_management import CatalogEntry, ModelManagement

        fallback = CatalogEntry(
            settings.expected_version, settings.expected_configuration, 'RandomForestClassifier',
            params['phase2_retrieval']['registry_reference'], 'approved',
            settings.bundle, settings.expected_manifest_sha256, [],
        )
        management = ModelManagement(params, runtime_state, fallback, load_release, demo_catalog=_demo_catalog)
    elif _demo_catalog is not None or any(os.environ.get(key) for key in ('INTERVIEW_MODEL_CATALOG', 'MLOPS_GOVERNANCE_DB')):
        raise RuntimeError('Governance is configured but its runtime modules are missing')

    def reject(version: str | None, source: PredictionSource, code: str) -> None:
        """Record a pre-inference failure without changing the HTTP result."""
        if monitoring is not None:
            try:
                monitoring.reject(version, source, code)
            except Exception:
                LOGGER.error('Monitoring rejected-attempt observation failed')

    def emit_prediction(
        payload: PredictionRequest,
        snapshot: RuntimeSnapshot,
        context: PredictionContext,
        latency_ms: float,
        predicted_quality: str | None,
    ) -> None:
        """Send sanitized telemetry without affecting the inference outcome."""
        if (record_prediction is None and monitoring is None) or feature_schema_version is None:
            return
        timestamp = datetime.now(timezone.utc).isoformat()
        features = MonitoringFeatures(feature_schema_version)
        if monitoring is not None or extract_monitoring_features is not None:
            try:
                if monitoring is not None:
                    features = MonitoringFeatures(**monitoring.features(payload.candidate_answer, payload.reference_answer))
                elif extract_monitoring_features is not None:
                    features = extract_monitoring_features(payload.candidate_answer, payload.reference_answer)
            except Exception:
                LOGGER.error('Monitoring feature extraction failed')
        try:
            event = PredictionEvent(
                **asdict(features),
                prediction_id=str(uuid4()),
                timestamp=timestamp,
                model_version=snapshot.model_version,
                predicted_quality=predicted_quality,
                latency_ms=latency_ms,
                source=context.source,
                scenario=context.scenario,
                batch_id=context.batch_id,
                ground_truth=context.ground_truth,
                status='error' if predicted_quality is None else 'success',
                error_code='prediction_failed' if predicted_quality is None else None,
            )
            if monitoring is not None:
                monitoring.complete(asdict(event))
            elif record_prediction is not None:
                record_prediction(event)
        except Exception:
            LOGGER.error('Prediction event write failed')

    def execute_prediction(
        payload: PredictionRequest, *, runtime: RuntimeSnapshot, context: PredictionContext,
    ) -> PredictionResponse:
        """Execute inference once and attribute its outcome to the pinned runtime."""
        record = payload.model_dump()
        try:
            clean_record(record, runtime.predictor.preprocessing)
        except ValueError:
            reject(runtime.model_version, context.source, 'invalid_answer')
            LOGGER.info('Prediction rejected after preprocessing')
            raise HTTPException(status_code=422, detail={'code': 'invalid_answer', 'message': 'Answer is empty or invalid after preprocessing.'}) from None
        started = perf_counter()
        try:
            quality = runtime.predictor.predict_one(record)['quality_label']
            if quality not in runtime.supported_classes:
                raise RuntimeError('Unsupported classifier output')
        except Exception as error:
            latency_ms = (perf_counter() - started) * 1000
            LOGGER.error('Prediction failed (%s)', type(error).__name__)
            emit_prediction(payload, runtime, context, latency_ms, None)
            raise HTTPException(status_code=500, detail={'code': 'prediction_failed', 'message': 'Prediction could not be completed.'}) from None
        latency_ms = (perf_counter() - started) * 1000
        emit_prediction(payload, runtime, context, latency_ms, quality)
        return PredictionResponse(predicted_quality=quality, model_version=runtime.model_version)

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        """Verify and load once, entering degraded mode on any startup failure."""
        nonlocal monitoring
        application.state.predictor = None
        try:
            snapshot = management.initialize() if management is not None else load_b0()
            runtime_state.set_lifespan_snapshot(snapshot)
            application.state.predictor = snapshot.predictor
            if management is not None:
                management.start()
            LOGGER.info('Model ready; version=%s', snapshot.model_version)
        except Exception as error:
            LOGGER.error('Model startup rejected (%s); model endpoints unavailable', type(error).__name__)
        if monitoring_path and record_prediction is None and extract_monitoring_features is None:
            try:
                if monitoring is None:
                    from src.api.monitoring_binding import MonitoringBinding

                    def digest_for(version: str) -> str | None:
                        """Read historical manifest pins from the trusted runtime catalog."""
                        entry = management.entries.get(version) if management is not None else None
                        if entry is not None:
                            return entry.digest
                        return settings.expected_manifest_sha256 if version == settings.expected_version else None

                    isolation = {'isolated_root': management.store.path.parent} if _demo_catalog is not None and management is not None else {}
                    monitoring = MonitoringBinding(
                        ROOT / monitoring_path, capture_runtime, execute_prediction,
                        lambda values: PredictionRequest.model_validate(values),
                        lambda context: PredictionContext(**asdict(context)), digest_for, **isolation,
                    )
                    for router in monitoring.routers:
                        application.include_router(router)
                    application.openapi_schema = None
                monitoring.start()
                current = capture_runtime()
                monitoring.set_runtime(current.model_version if current else None)
            except Exception as error:
                LOGGER.error('Monitoring startup unavailable (%s); inference remains independent', type(error).__name__)
        try:
            yield
        finally:
            if monitoring is not None:
                try:
                    monitoring.stop()
                    monitoring.set_runtime(None)
                except Exception:
                    LOGGER.error('Monitoring shutdown could not finish cleanly')
            if management is not None:
                management.stop()
            runtime_state.set_lifespan_snapshot(None)
            application.state.predictor = None

    application = FastAPI(title='Interview Answer Quality API', version=settings.expected_version, lifespan=lifespan)
    application.state.predictor = None
    application.state.runtime_state = runtime_state
    application.state.capture_runtime = capture_runtime
    application.state.execute_prediction = execute_prediction
    if management is not None:
        application.include_router(management.router())

    application.state.metrics_provider = register_metrics_router(
        application, lambda: getattr(monitoring, 'metrics', None),
    )

    @application.exception_handler(RequestValidationError)
    async def validation_error(request: Request, error: RequestValidationError) -> JSONResponse:
        """Exclude submitted answer values/context from validation responses."""
        if request.url.path.startswith(('/models', '/governance/')):
            return JSONResponse(status_code=422, content={'detail': {
                'code': 'invalid_request', 'message': 'Request validation failed.',
            }})
        if request.url.path == '/predict':
            reject(None, 'user', 'invalid_request')
        errors = [{'loc': item['loc'], 'msg': item['msg'], 'type': item['type']} for item in error.errors()]
        return JSONResponse(status_code=422, content={'detail': errors})

    @application.get('/health', response_model=HealthResponse)
    def health() -> HealthResponse:
        """Report application liveness without claiming unavailable models are ready."""
        return HealthResponse(status='ok', model_ready=capture_runtime() is not None)

    @application.get('/model/info', response_model=ModelInfoResponse)
    def model_info() -> ModelInfoResponse:
        """Return only reviewed, public model identity/classes/limitations."""
        snapshot = capture_runtime()
        if snapshot is None:
            raise unavailable()
        return ModelInfoResponse(
            model_version=snapshot.model_version,
            supported_classes=list(snapshot.supported_classes),
            question_used_as_feature=snapshot.question_used_as_feature,
            limitations=list(snapshot.limitations),
        )

    @application.post('/predict', response_model=PredictionResponse)
    def predict(payload: PredictionRequest) -> PredictionResponse:
        """Use the frozen wrapper directly, without fitting, feedback or score invention."""
        snapshot = capture_runtime()
        if snapshot is None:
            LOGGER.info('Prediction rejected: model unavailable')
            reject(None, 'user', 'model_unavailable')
            raise unavailable()
        return execute_prediction(payload, runtime=snapshot, context=PredictionContext(source='user'))

    return application


app = create_app()


def main() -> None:
    """Run a local server using params.yaml host/port settings; no reloader or deploy."""
    import uvicorn
    settings = read_settings()
    if settings.workers != 1:
        raise ValueError('Local launcher supports one worker; use reviewed ASGI worker settings separately')
    uvicorn.run(app, host=settings.host, port=settings.port, log_level=settings.log_level, access_log=False)


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    main()
