"""Pinned public Evidently API tests; all statistical calculations are real and offline."""

import importlib.metadata
import socket
from unittest.mock import patch

import pytest

from src.monitoring.drift import (
    EVIDENTLY_VERSION,
    DriftUnavailable,
    decode_evidently_result,
    evidently_column_test,
)


def test_real_pinned_ks_and_js_without_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Version, numerical/categorical mapping and library drift flags are verified together."""

    def network_forbidden(*args: object, **kwargs: object) -> None:
        """Fail if local distribution assessment attempts any network connection."""
        raise AssertionError("Network access is not permitted during drift assessment")

    monkeypatch.setattr(socket.socket, "connect", network_forbidden)
    assert importlib.metadata.version("evidently") == EVIDENTLY_VERSION
    normal = evidently_column_test(
        list(range(40)), list(range(40)), method="ks", threshold=0.05, categorical=False
    )
    shifted = evidently_column_test(
        list(range(40)), list(range(100, 140)), method="ks", threshold=0.05, categorical=False
    )
    categorical = evidently_column_test(
        ["Good"] * 40, ["Poor"] * 40, method="jensenshannon", threshold=0.1, categorical=True
    )
    assert normal.score == 1.0 and normal.drift_detected is False
    assert shifted.score < shifted.threshold and shifted.drift_detected is True
    assert categorical.score > categorical.threshold and categorical.drift_detected is True
    assert __import__("os").environ["DO_NOT_TRACK"] == "1"


@pytest.mark.parametrize("version", ["0.6.7", "0.7.99"])
def test_unreviewed_library_version_is_not_silently_used(version: str) -> None:
    """A different release must pass compatibility review rather than guessing its schema."""
    with patch("src.monitoring.drift.importlib.metadata.version", return_value=version):
        with pytest.raises(DriftUnavailable, match="version_mismatch"):
            evidently_column_test(
                [1.0] * 40, [2.0] * 40, method="ks", threshold=0.05, categorical=False
            )


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"metrics": [], "tests": []},
        {"metrics": [{"config": {}, "value": float("nan")}], "tests": [{}]},
        {"metrics": [None], "tests": [None]},
    ],
)
def test_unknown_vendor_output_cannot_produce_a_drift_result(payload: dict[str, object]) -> None:
    """Missing, changed or malformed vendor output is unavailable, never a healthy zero."""
    with pytest.raises(DriftUnavailable, match="output_incompatible"):
        decode_evidently_result(payload, method="ks", threshold=0.05)


@pytest.mark.parametrize("score", ["0.5", float("nan"), True])
def test_non_numeric_or_nonfinite_vendor_score_is_rejected(score: object) -> None:
    """Do not coerce a changed upstream score type or replace unknown statistics with zero."""
    config = {
        "type": "evidently:metric_v2:ValueDrift",
        "column": "value",
        "method": "ks",
        "threshold": 0.05,
    }
    payload = {
        "metrics": [{"id": "metric-fixture", "config": config, "value": score}],
        "tests": [
            {
                "id": "drift",
                "status": "SUCCESS",
                "metric_config": {"metric_id": "metric-fixture", "params": config},
            }
        ],
    }
    with pytest.raises(DriftUnavailable, match="output_incompatible"):
        decode_evidently_result(payload, method="ks", threshold=0.05)
