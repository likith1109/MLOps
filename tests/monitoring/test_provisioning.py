"""Configuration/schema consistency; native PromQL checks run separately with promtool."""

import configparser
import json
import re
from pathlib import Path

import pytest
import yaml

from src.monitoring.metrics import METRIC_LABELS
from src.monitoring.provisioning import build_artifacts, generate

PARAMS = Path(__file__).resolve().parents[2] / "monitoring/prometheus/params.yaml"


@pytest.fixture
def config():
    return yaml.safe_load(PARAMS.read_text())["phase3_observability"]


def test_generated_artifacts_match_params_and_are_reproducible(config):
    generate(PARAMS, check=True)
    assert build_artifacts(config) == build_artifacts(config)
    for name, content in build_artifacts(config).items():
        assert (PARAMS.parent / config["outputs"][name]).resolve().read_text() == content


def test_prometheus_route_discovery_auth_and_intervals(config):
    artifacts = build_artifacts(config)
    prometheus = yaml.safe_load(artifacts["prometheus"])
    target = yaml.safe_load(artifacts["targets"])
    scrape = prometheus["scrape_configs"][0]
    assert prometheus["global"] == {"scrape_interval": "5s", "evaluation_interval": "5s"}
    assert scrape["metrics_path"] == "/metrics"
    assert target == [{"targets": ["backend:8000"]}]
    assert scrape["authorization"] == {
        "type": "Bearer",
        "credentials_file": config["scrape_credentials_file"],
    }
    assert "credentials" not in scrape["authorization"]
    assert not any("localhost" in item for item in target[0]["targets"])
    assert scrape["scrape_timeout"] == "4s"
    assert scrape["sample_limit"] > 0 and scrape["label_limit"] > 0
    assert scrape["file_sd_configs"][0]["files"] == [config["container_targets_path"]]


def test_grafana_dashboard_native_panels_and_datasource_match(config):
    artifacts = build_artifacts(config)
    dashboard = json.loads(artifacts["dashboard"])
    datasource = yaml.safe_load(artifacts["datasource"])["datasources"][0]
    provider = yaml.safe_load(artifacts["provider"])["providers"][0]
    assert dashboard["refresh"] == "5s"
    assert dashboard["editable"] is False
    assert datasource["access"] == "proxy"
    assert datasource["url"] == "$" + config["grafana_datasource_environment"]
    assert datasource["jsonData"]["timeInterval"] == "5s"
    assert (
        provider["type"] == "file"
        and provider["options"]["path"] == config["container_dashboard_path"]
    )
    assert provider["updateIntervalSeconds"] == 5
    ids = [panel["id"] for panel in dashboard["panels"]]
    assert len(ids) == len(set(ids))
    cells = set()
    for panel in dashboard["panels"]:
        rect = panel["gridPos"]
        assert 0 <= rect["x"] < 24 and rect["x"] + rect["w"] <= 24
        for x in range(rect["x"], rect["x"] + rect["w"]):
            for y in range(rect["y"], rect["y"] + rect["h"]):
                assert (x, y) not in cells
                cells.add((x, y))
        assert panel["type"] in ("stat", "timeseries", "text")
        if panel["type"] == "text":
            continue
        assert panel["datasource"]["uid"] == datasource["uid"]
        assert panel["fieldConfig"]["defaults"]["noValue"] != "0"
        for target in panel["targets"]:
            assert "or vector(0)" not in target["expr"]
            assert "__rate_interval" in target["expr"] or "rate(" not in target["expr"]
    source = next(item for item in dashboard["templating"]["list"] if item["name"] == "source")
    assert source["current"]["value"] == "user"
    assert "simulation_normal" in source["query"] and "simulation_drift" in source["query"]
    decisions = [panel for panel in dashboard["panels"] if panel["id"] in (7, 8)]
    for panel in decisions:
        assert panel["fieldConfig"]["defaults"]["mappings"][0]["options"]["0"]["text"] == "Normal"
        assert (
            panel["fieldConfig"]["defaults"]["mappings"][0]["options"]["1"]["text"]
            == "Drift detected"
        )
        assert "Unknown" in panel["fieldConfig"]["defaults"]["noValue"]
    notes = dashboard["panels"][-1]["options"]["content"]
    for state in ("No data", "Insufficient data", "Unavailable", "Normal / detected"):
        assert state in notes
    assert "no job-state metric" in notes


def test_metric_references_are_contract_only(config):
    artifacts = build_artifacts(config)
    text = artifacts["dashboard"] + artifacts["alerts"]
    names = set(re.findall(r"\binterview_[a-z0-9_]+", text))
    for name in names:
        base = name.removesuffix("_bucket")
        assert base in METRIC_LABELS
    assert "histogram_quantile(0.95" in text
    assert "interview_prediction_logging_errors_total" in text


def test_alerts_are_sustained_user_only_and_missing_safe(config):
    rules = yaml.safe_load(build_artifacts(config)["alerts"])["groups"][0]["rules"]
    by_name = {rule["alert"]: rule for rule in rules}
    assert by_name["InterviewTelemetryDegraded"]["for"] == "2m"
    assert by_name["InterviewMetricsTargetDown"]["for"] == "1m"
    assert "absent(up{" in by_name["InterviewMetricsTargetDown"]["expr"]
    for name in ("InterviewUserDataDrift", "InterviewUserPredictionDrift"):
        rule = by_name[name]
        assert 'source="user"' in rule["expr"]
        assert "== 1" in rule["expr"]
        assert "interview_monitoring_last_run_timestamp_seconds" in rule["expr"]
        assert "interview_monitoring_ready" in rule["expr"]
        assert rule["for"] == "1m"
        assert "or vector(0)" not in rule["expr"]
    assert "InterviewUserAssessmentStale" in by_name


def test_grafana_credentials_are_external_and_anonymous_is_disabled(config):
    artifacts = build_artifacts(config)
    ini = configparser.ConfigParser(interpolation=None)
    ini.read_string(artifacts["grafana_ini"])
    assert ini["auth.anonymous"]["enabled"] == "false"
    assert ini["users"]["allow_sign_up"] == "false"
    assert (
        ini["security"]["admin_password"]
        == "$__file{" + config["grafana_admin_password_file"] + "}"
    )
    for _name, content in artifacts.items():
        assert "Bearer <" not in content
        assert "secureJsonData" not in content
        assert "WANDB_API_KEY" not in content
        assert "MLOPS_ADMIN_TOKEN=" not in content


def test_config_check_detects_stale_artifacts(config, tmp_path):
    paths = {name: str(tmp_path / (name + ".txt")) for name in config["outputs"]}
    data = {"phase3_observability": {**config, "outputs": paths}}
    params = tmp_path / "params.yaml"
    params.write_text(yaml.safe_dump(data))
    generate(params)
    generate(params, check=True)
    Path(paths["dashboard"]).write_text("{}")
    with pytest.raises(ValueError, match="differ"):
        generate(params, check=True)
