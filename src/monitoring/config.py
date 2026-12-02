"""Explicit params.yaml configuration, without changes to shared configuration."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from src.monitoring.schemas import nonnegative_int


@dataclass(frozen=True, slots=True, kw_only=True)
class MonitoringSettings:
    """Required settings; no hidden database paths, timeouts or retention periods."""

    database_path: Path
    sqlite_busy_timeout_ms: int
    prediction_retention_days: int
    error_retention_days: int
    assessment_retention_days: int | None
    job_retention_days: int | None

    def __post_init__(self) -> None:
        """Validate configuration before opening storage; null means retain history."""
        if not isinstance(self.database_path, Path) or not self.database_path.is_absolute():
            raise ValueError("Monitoring database path must be an absolute Path")
        for value in (
            self.sqlite_busy_timeout_ms,
            self.prediction_retention_days,
            self.error_retention_days,
        ):
            nonnegative_int(value)
            if value == 0:
                raise ValueError("Timeout and row retention must be positive")
        for value in (self.assessment_retention_days, self.job_retention_days):
            if value is not None:
                nonnegative_int(value)
                if value == 0:
                    raise ValueError("Historical retention must be positive or null")


def load_settings(params_path: Path) -> MonitoringSettings:
    """Read an explicit phase3_monitoring section; honor the agreed DB override.

    The shared params.yaml addition requires coordination. Its absence is an
    explicit configuration error rather than a fallback to a surprise database.
    PyYAML is imported only here; the core schemas/features/store use stdlib.
    """
    import yaml

    try:
        section = yaml.safe_load(params_path.read_text(encoding="utf-8-sig"))["phase3_monitoring"]
        configured_path = os.environ.get("MLOPS_MONITORING_DB", section["database_path"])
        if (
            not isinstance(configured_path, str)
            or not configured_path.strip()
            or configured_path == ":memory:"
        ):
            raise ValueError("A persistent monitoring path is required")
        database_path = Path(configured_path)
        if not database_path.is_absolute():
            database_path = params_path.absolute().parent / database_path
        return MonitoringSettings(
            database_path=database_path,
            **{
                name: section[name]
                for name in (
                    "sqlite_busy_timeout_ms",
                    "prediction_retention_days",
                    "error_retention_days",
                    "assessment_retention_days",
                    "job_retention_days",
                )
            },
        )
    except (OSError, KeyError, TypeError, ValueError, yaml.YAMLError):
        raise ValueError("Invalid or missing phase3_monitoring configuration") from None
