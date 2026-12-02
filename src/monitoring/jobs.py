"""Single-owner bounded simulation jobs using an injected authoritative executor.

No model is loaded here. Captured runtime objects remain opaque and in memory;
only immutable serving identity and privacy-safe outcomes reach SQLite.
"""

from __future__ import annotations

import fcntl
import logging
import os
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from threading import Event, RLock, Thread
from typing import Any
from uuid import uuid4

from src.monitoring.drift import DriftAssessor
from src.monitoring.references import ReferenceDistribution, TrainingCohort, sha256_identifier
from src.monitoring.schemas import (
    FEATURE_NAMES,
    FEATURE_SCHEMA_VERSION,
    QUALITY_CLASSES,
    SCENARIOS,
    MonitoringAssessment,
    Performance,
    SimulationJob,
    clock_timestamp,
    identifier,
)
from src.monitoring.simulation import SimulationSettings, plan_inputs
from src.monitoring.storage import SQLiteStore, StorageConflict, StorageError

LOGGER = logging.getLogger(__name__)


class MonitoringError(RuntimeError):
    """Static HTTP category only; never include exception messages or input text."""

    def __init__(self, code: str, status: int) -> None:
        """Expose a machine code and required HTTP status to the isolated router."""
        super().__init__(code)
        self.code, self.status = code, status


@dataclass(frozen=True, slots=True, kw_only=True)
class RuntimeIdentity:
    """Adapter view of Person 1's immutable metadata, not another runtime snapshot."""

    model_version: str
    runtime_manifest_sha256: str
    vocabulary_digest: str
    feature_schema_version: str = FEATURE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        """Require trusted immutable identifiers and the supported feature partition."""
        identifier(self.model_version)
        sha256_identifier(self.runtime_manifest_sha256)
        sha256_identifier(self.vocabulary_digest)
        if self.feature_schema_version != FEATURE_SCHEMA_VERSION:
            raise ValueError("Unsupported runtime feature schema")

    def assessment_kwargs(self) -> dict:
        """Return only the trusted identifiers accepted by the existing assessor."""
        return {
            "model_version": self.model_version,
            "runtime_manifest_sha256": self.runtime_manifest_sha256,
            "vocabulary_digest": self.vocabulary_digest,
            "feature_schema_version": self.feature_schema_version,
        }


@dataclass(frozen=True, slots=True)
class SimulationContext:
    """Server-only values converted to Person 1's agreed PredictionContext."""

    source: str
    scenario: str | None
    batch_id: str
    ground_truth: str | None


@dataclass(frozen=True, slots=True)
class InferenceAdapter:
    """Supply actual Person 1 callbacks; factories bridge her final concrete types.

    execute_prediction must synchronously log exactly one success through the
    common path before returning. It receives the original pinned snapshot.
    No Streamlit callback, alternate predictor or fallback is accepted implicitly.
    lookup_identity must consult a trusted runtime catalog (including old versions).
    """

    capture_runtime: Callable[[], object | None] = field(repr=False)
    describe_runtime: Callable[[object], RuntimeIdentity] = field(repr=False)
    execute_prediction: Callable[..., Any] = field(repr=False)
    request_factory: Callable[[Mapping[str, str]], object] = field(repr=False)
    context_factory: Callable[[SimulationContext], object] = field(repr=False)
    lookup_identity: Callable[[str], RuntimeIdentity | None] = field(repr=False)


def utc_now() -> datetime:
    """Use aware UTC for durable metadata; inference latency belongs to Person 1."""
    return datetime.now(timezone.utc)


class JobManager:
    """Explicit lifecycle, one process owner per DB, bounded admitted workload."""

    def __init__(
        self,
        store: SQLiteStore,
        settings: SimulationSettings,
        cohort: TrainingCohort,
        assessor: DriftAssessor,
        *,
        adapter: InferenceAdapter | None,
        reference_provider: Callable[[RuntimeIdentity], ReferenceDistribution | None],
        clock: Callable[[], datetime] = utc_now,
    ) -> None:
        """Construct without filesystem, network, worker or runtime side effects."""
        self.store, self.settings, self.cohort, self.assessor = store, settings, cohort, assessor
        self.adapter, self.reference_provider, self.clock = adapter, reference_provider, clock
        self._lock = RLock()
        self._executor: ThreadPoolExecutor | None = None
        self._lease: int | None = None
        self._stop = Event()
        self._scheduler: Thread | None = None

    def _timestamp(self) -> str:
        """Serialize an injected aware clock for tests and deployment."""
        return clock_timestamp(self.clock())

    def start(self) -> None:
        """Acquire exclusive process ownership before recovering interrupted jobs.

        Mount the DB and lock on a local, persistent POSIX filesystem. Multiple
        Uvicorn workers/controllers for the same DB are deliberately rejected.
        """
        with self._lock:
            if self._executor is not None:
                return
            self.store.initialize()
            path = self.store.settings.database_path.with_suffix(".worker.lock")
            descriptor = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
            try:
                stat = os.fstat(descriptor)
                if stat.st_uid != os.getuid() or stat.st_mode & 0o077:
                    raise StorageError("unsafe_worker_lock")
                try:
                    fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    raise StorageConflict("worker_owner_conflict") from None
                self.store.initialize_simulation_storage()
                self.store.mark_interrupted_jobs(timestamp=self._timestamp())
                self.store.prune(now=self.clock())
                self._executor = ThreadPoolExecutor(
                    max_workers=self.settings.workers, thread_name_prefix="monitoring"
                )
                self._lease = descriptor
                self._stop.clear()
            except BaseException:
                os.close(descriptor)
                raise
            self._scheduler = Thread(
                target=self._schedule, name="monitoring-user-windows", daemon=True
            )
            self._scheduler.start()

    def stop(self) -> None:
        """Stop admission, drain jobs, then release ownership before runtime shutdown."""
        with self._lock:
            executor, self._executor = self._executor, None
            self._stop.set()
        if self._scheduler is not None:
            self._scheduler.join()
            self._scheduler = None
        if executor is not None:
            executor.shutdown(wait=True)
        with self._lock:
            if self._lease is not None:
                os.close(self._lease)
                self._lease = None

    def _capture(self) -> tuple[object, RuntimeIdentity]:
        """Capture exactly once per job; never substitute a version requested by a client."""
        if self.adapter is None:
            raise MonitoringError("service_unavailable", 503)
        runtime = self.adapter.capture_runtime()
        if runtime is None:
            raise MonitoringError("service_unavailable", 503)
        identity = self.adapter.describe_runtime(runtime)
        if identity.vocabulary_digest != self.cohort.vocabulary.vocabulary_digest:
            raise MonitoringError("service_unavailable", 503)
        return runtime, identity

    def submit(self, *, batch_size: int, seed: int, scenario: str | None = None) -> dict:
        """Persist queued work before execution; SQLite serializes admission with reset."""
        self._validate_submission(batch_size, seed, scenario)
        with self._lock:
            if self._executor is None:
                raise MonitoringError("service_unavailable", 503)
            runtime, identity = self._capture()
            reference = self.reference_provider(identity)
            source = "simulation_normal" if scenario is None else "simulation_drift"
            job = SimulationJob(
                run_id=str(uuid4()),
                status="queued",
                processed=0,
                total=batch_size,
                model_version=identity.model_version,
                result_id=None,
                error_code=None,
            )
            self.store.reserve_job(
                job,
                source=source,
                scenario=scenario,
                seed=seed,
                created_at=self._timestamp(),
                capacity=self.settings.workers + self.settings.queued_jobs,
            )
            try:
                self._executor.submit(
                    self._work, job, runtime, identity, reference, source, scenario, seed
                )
            except RuntimeError:
                self._fail(job, source, "worker_unavailable")
                raise MonitoringError("service_unavailable", 503) from None
        return {"run_id": job.run_id, "status": "queued", "model_version": identity.model_version}

    def _validate_submission(self, batch_size: int, seed: int, scenario: str | None) -> None:
        """Separate invalid client workloads from unavailable verified scenario data."""
        if (
            type(batch_size) is not int
            or not 1 <= batch_size <= self.settings.max_batch_size
            or type(seed) is not int
            or not 0 <= seed <= 4294967295
            or (scenario is not None and scenario not in SCENARIOS)
        ):
            raise MonitoringError("invalid_request", 422)
        try:
            next(
                plan_inputs(
                    self.cohort, self.settings, batch_size=batch_size, seed=seed, scenario=scenario
                )
            )
        except ValueError:
            raise MonitoringError("service_unavailable", 503) from None

    def reset(self) -> dict:
        """Expose the atomic reset operation without giving the router clock internals."""
        return {
            "status": "reset",
            "reset_at": self.store.reset_simulation_window(timestamp=self._timestamp()),
        }

    def _fail(self, job: SimulationJob, source: str, code: str) -> None:
        """Preserve progress and a sanitized durable error; never log exception text."""
        try:
            self.store.update_job(
                replace(job, status="failed", error_code=code),
                expected_status=job.status,
                updated_at=self._timestamp(),
            )
            self.store.append_error(
                timestamp=self._timestamp(),
                model_version=job.model_version,
                source=source,
                kind="prediction",
                code=code,
            )
        except StorageError:
            LOGGER.error("monitoring_job_failure_persistence_unavailable")

    def _work(
        self,
        job: SimulationJob,
        runtime: object,
        identity: RuntimeIdentity,
        reference: ReferenceDistribution | None,
        source: str,
        scenario: str | None,
        seed: int,
    ) -> None:
        """Execute each accepted row once through the authoritative shared inference path."""
        try:
            self.store.update_job(
                replace(job, status="running"),
                expected_status="queued",
                updated_at=self._timestamp(),
            )
        except StorageConflict:
            return  # Another claim/recovery won; never execute duplicate inference.
        except StorageError:
            LOGGER.error("monitoring_job_claim_unavailable")
            return
        job = replace(job, status="running")
        try:
            assert self.adapter is not None
            known_ids: set[str] = set()
            for planned in plan_inputs(
                self.cohort, self.settings, batch_size=job.total, seed=seed, scenario=scenario
            ):
                context = SimulationContext(source, scenario, job.run_id, planned.ground_truth)
                response = self.adapter.execute_prediction(
                    self.adapter.request_factory(planned.payload),
                    runtime=runtime,
                    context=self.adapter.context_factory(context),
                )
                response = (
                    response
                    if isinstance(response, Mapping)
                    else vars(response)
                    if hasattr(response, "__dict__")
                    else {
                        "model_version": response.model_version,
                        "predicted_quality": response.predicted_quality,
                    }
                )
                if (
                    response["model_version"] != identity.model_version
                    or response["predicted_quality"] not in QUALITY_CLASSES
                ):
                    raise MonitoringError("runtime_contract_mismatch", 503)
                events = self.store.read_batch_events(
                    batch_id=job.run_id, model_version=job.model_version, source=source
                )
                fresh = [event for event in events if event.prediction_id not in known_ids]
                if len(fresh) != 1:
                    raise MonitoringError("prediction_logging_unavailable", 503)
                event = fresh[0]
                if (
                    event.status != "success"
                    or event.feature_schema_version != identity.feature_schema_version
                    or event.predicted_quality != response["predicted_quality"]
                    or event.scenario != scenario
                    or event.ground_truth != planned.ground_truth
                ):
                    raise MonitoringError("runtime_contract_mismatch", 503)
                known_ids.add(event.prediction_id)
                previous = job
                job = replace(job, processed=job.processed + 1)
                self.store.update_job(
                    job, expected_status=previous.status, updated_at=self._timestamp()
                )
            boundary = self.store.simulation_reset_at()
            window = self.store.read_prediction_window(
                model_version=identity.model_version,
                source=source,
                feature_schema_version=identity.feature_schema_version,
                limit=self.assessor.settings.window_size,
                start_time=boundary,
            )
            assessment = self.assessor.assess_and_persist(
                self.store,
                reference,
                window,
                source=source,
                start_time=boundary,
                **identity.assessment_kwargs(),
            )
            job = replace(job, result_id=assessment.result_id)
            if assessment.data_drift_status == "unavailable":
                self._fail(job, source, "assessment_unavailable")
            else:
                self.store.update_job(
                    replace(job, status="completed"),
                    expected_status="running",
                    updated_at=self._timestamp(),
                )
        except MonitoringError as exc:
            self._fail(job, source, exc.code)
        except Exception:
            self._fail(job, source, "execution_failed")

    def _schedule(self) -> None:
        """Periodically assess actual user telemetry without producing predictions."""
        while not self._stop.wait(self.settings.monitoring_interval_seconds):
            try:
                if self.settings.periodic_user_assessments:
                    self.assess_user_window()
            except Exception:
                LOGGER.error("monitoring_user_assessment_unavailable")
            try:
                self.store.prune(now=self.clock())
            except StorageError:
                LOGGER.error("monitoring_retention_unavailable")

    def assess_user_window(self) -> MonitoringAssessment:
        """Callable owner hook for actual current-version user data only."""
        _, identity = self._capture()
        events = self.store.read_prediction_window(
            model_version=identity.model_version,
            source="user",
            feature_schema_version=identity.feature_schema_version,
            limit=self.assessor.settings.window_size,
        )
        return self.assessor.assess_and_persist(
            self.store,
            self.reference_provider(identity),
            events,
            source="user",
            **identity.assessment_kwargs(),
        )

    def status(self, *, model_version: str | None = None, source: str = "user") -> dict:
        """Read real compatible history or an explicit empty/degraded status, never infer."""
        identity = None
        try:
            if model_version is None:
                _, identity = self._capture()
            elif self.adapter is not None:
                identity = self.adapter.lookup_identity(model_version)
                if identity is None:
                    raise MonitoringError("not_found", 404)
            else:
                raise MonitoringError("service_unavailable", 503)
        except MonitoringError as exc:
            if model_version is not None or exc.status != 503:
                raise
        reference = None if identity is None else self.reference_provider(identity)
        if identity is not None:
            latest = self.store.latest_assessment(
                model_version=identity.model_version,
                source=source,
                feature_schema_version=identity.feature_schema_version,
                since=None if source == "user" else self.store.simulation_reset_at(),
            )
            if (
                latest is not None
                and reference is not None
                and latest.reference_dataset_id == reference.reference_id
            ):
                return self._status_fields(latest.to_dict())
        status = "unavailable" if identity is None or reference is None else "insufficient_data"
        return {
            "model_version": None if identity is None else identity.model_version,
            "data_drift_status": status,
            "prediction_drift_status": status,
            "drifted_feature_count": None,
            "total_monitored_features": len(FEATURE_NAMES),
            "drifted_feature_share": None,
            "sample_size": 0,
            "reference_dataset_id": None if reference is None else reference.reference_id,
            "feature_schema_version": FEATURE_SCHEMA_VERSION,
            "last_checked_at": None,
            "features": [],
            "performance": Performance(
                labeled_sample_count=0, accuracy=None, macro_f1=None, per_class_recall=None
            ).to_dict(),
        }

    @staticmethod
    def _status_fields(data: dict) -> dict:
        """History-only fields must not leak into the frozen status response."""
        return {
            key: value
            for key, value in data.items()
            if key not in ("result_id", "source", "scenario", "window")
        }
