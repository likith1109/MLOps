"""Generate reviewed Prometheus/Grafana artifacts exclusively from component params.

No containers, shared Compose, secrets, backend routes or deployment are changed.
Generated dashboards use only the exact metrics contract and honest empty states.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import yaml

LOGGER = logging.getLogger(__name__)


def prometheus_config(cfg: dict) -> dict:
    """Use protected file credentials and configurable Docker-network discovery."""
    return {
        "global": {
            "scrape_interval": cfg["scrape_interval"],
            "evaluation_interval": cfg["evaluation_interval"],
        },
        "rule_files": [cfg["container_rules_path"]],
        "scrape_configs": [
            {
                "job_name": cfg["job_name"],
                "metrics_path": cfg["metrics_path"],
                "scheme": "http",
                "scrape_interval": cfg["scrape_interval"],
                "scrape_timeout": cfg["scrape_timeout"],
                "sample_limit": cfg["sample_limit"],
                "label_limit": cfg["label_limit"],
                "authorization": {
                    "type": "Bearer",
                    "credentials_file": cfg["scrape_credentials_file"],
                },
                "file_sd_configs": [
                    {
                        "files": [cfg["container_targets_path"]],
                        "refresh_interval": cfg["scrape_interval"],
                    }
                ],
            }
        ],
    }


def alert_rules(cfg: dict) -> dict:
    """Alert on actual user drift/degraded telemetry; never interpret missing flags as zero."""
    job = "{job=" + json.dumps(cfg["job_name"]) + "}"
    user = "{job=" + json.dumps(cfg["job_name"]) + ',source="user"}'
    ready = "interview_monitoring_ready" + job
    active = "interview_active_model" + job
    age = f"(time() - interview_monitoring_last_run_timestamp_seconds{user}) < {cfg['assessment_max_age_seconds']}"
    healthy = f"({ready} == 1)"
    rules = [
        (
            "InterviewTelemetryDegraded",
            f"{ready} == 0",
            cfg["telemetry_degraded_for"],
            "warning",
            "Interview telemetry is degraded",
            "Inspect backend telemetry readiness, logging failures and reference/dependency setup.",
        ),
        (
            "InterviewMetricsTargetDown",
            f"up{job} == 0 or absent(up{job})",
            cfg["target_down_for"],
            "critical",
            "Interview metrics cannot be scraped",
            "Check the backend /metrics route, network and mounted Bearer credential; do not disable authentication.",
        ),
        (
            "InterviewUserDataDrift",
            f"(interview_data_drift_detected{user} == 1) and on(job,instance) {healthy} and on(job,instance,model_version,source) ({age})",
            cfg["drift_detected_for"],
            "warning",
            "Sustained user input drift detected",
            "Review actual reference/window evidence in the authenticated monitoring API. No automatic model promotion is authorized.",
        ),
        (
            "InterviewUserPredictionDrift",
            f"(interview_prediction_drift_detected{user} == 1) and on(job,instance) {healthy} and on(job,instance,model_version,source) ({age})",
            cfg["drift_detected_for"],
            "warning",
            "Sustained user prediction drift detected",
            "Review the same-model reference predictions and current window; drift does not establish model performance loss.",
        ),
        (
            "InterviewUserAssessmentStale",
            f"({active} == 1) and on(job,instance) {healthy} unless on(job,instance,model_version) (interview_monitoring_last_run_timestamp_seconds{user} > time() - {cfg['assessment_max_age_seconds']})",
            cfg["assessment_stale_for"],
            "warning",
            "User monitoring assessment is stale or absent",
            "Check the assessment scheduler and persisted monitoring history for the active version.",
        ),
    ]
    return {
        "groups": [
            {
                "name": cfg["rule_group"],
                "interval": cfg["evaluation_interval"],
                "rules": [
                    {
                        "alert": name,
                        "expr": expr,
                        "for": duration,
                        "labels": {"severity": severity},
                        "annotations": {"summary": summary, "description": description},
                    }
                    for name, expr, duration, severity, summary, description in rules
                ],
            }
        ]
    }


def _seconds(duration: str) -> int:
    """Read the explicit demonstration duration units used in component params."""
    return int(duration[:-1]) * {"s": 1, "m": 60, "h": 3600}[duration[-1]]


def rule_tests(cfg: dict) -> dict:
    """Synthetic PromQL unit inputs only, never real monitoring measurements."""
    interval = _seconds(cfg["evaluation_interval"])
    count = (
        _seconds(cfg["assessment_stale_for"]) + cfg["assessment_max_age_seconds"]
    ) // interval + 3
    labels = 'job="' + cfg["job_name"] + '",instance="' + cfg["backend_target"] + '"'
    partition = labels + ',model_version="1.0.0",source="user"'
    by_name = {rule["alert"]: rule for rule in alert_rules(cfg)["groups"][0]["rules"]}

    def series(name: str, extra: str, values: str) -> dict:
        return {"series": name + "{" + extra + "}", "values": values}

    def case(
        name: str, inputs: list, duration: str, expected: bool, extra: dict | None = None
    ) -> dict:
        rule = by_name[name]
        expected_labels = {
            "job": cfg["job_name"],
            "instance": cfg["backend_target"],
            **rule["labels"],
            **(extra or {}),
        }
        return {
            "interval": cfg["evaluation_interval"],
            "input_series": inputs,
            "alert_rule_test": [
                {
                    "eval_time": duration,
                    "alertname": name,
                    "exp_alerts": [
                        {"exp_labels": expected_labels, "exp_annotations": rule["annotations"]}
                    ]
                    if expected
                    else [],
                }
            ],
        }

    ready = series("interview_monitoring_ready", labels, "1x" + str(count))
    degraded = series("interview_monitoring_ready", labels, "0x" + str(count))
    fresh = series(
        "interview_monitoring_last_run_timestamp_seconds", partition, f"0+{interval}x{count}"
    )
    cases = [
        case("InterviewTelemetryDegraded", [degraded], cfg["telemetry_degraded_for"], True),
        case(
            "InterviewTelemetryDegraded",
            [degraded],
            str(_seconds(cfg["telemetry_degraded_for"]) - interval) + "s",
            False,
        ),
        case("InterviewTelemetryDegraded", [ready], cfg["telemetry_degraded_for"], False),
        case(
            "InterviewMetricsTargetDown",
            [series("up", labels, "0x" + str(count))],
            cfg["target_down_for"],
            True,
        ),
    ]
    for name, metric in (
        ("InterviewUserDataDrift", "interview_data_drift_detected"),
        ("InterviewUserPredictionDrift", "interview_prediction_drift_detected"),
    ):
        cases.append(
            case(
                name,
                [ready, fresh, series(metric, partition, "1x" + str(count))],
                cfg["drift_detected_for"],
                True,
                {"model_version": "1.0.0", "source": "user"},
            )
        )
        cases.append(
            case(
                name,
                [
                    ready,
                    fresh,
                    series(
                        metric,
                        partition.replace('source="user"', 'source="simulation_drift"'),
                        "1x" + str(count),
                    ),
                ],
                cfg["drift_detected_for"],
                False,
            )
        )
        cases.append(case(name, [ready, fresh], cfg["drift_detected_for"], False))
    stale_at = cfg["assessment_max_age_seconds"] + _seconds(cfg["assessment_stale_for"])
    cases.append(
        case(
            "InterviewUserAssessmentStale",
            [
                ready,
                series(
                    "interview_active_model", labels + ',model_version="1.0.0"', "1x" + str(count)
                ),
                series(
                    "interview_monitoring_last_run_timestamp_seconds", partition, "0x" + str(count)
                ),
            ],
            str(stale_at) + "s",
            True,
            {"model_version": "1.0.0"},
        )
    )
    return {
        "rule_files": [cfg["outputs"]["alerts"]],
        "evaluation_interval": cfg["evaluation_interval"],
        "tests": cases,
    }


def _panel(
    cfg: dict,
    panel_id: int,
    title: str,
    expression: str,
    *,
    kind: str = "timeseries",
    unit: str = "short",
    description: str = "",
) -> dict:
    """Build supported native Grafana panels, with no data kept as no data."""
    return {
        "id": panel_id,
        "title": title,
        "type": kind,
        "description": description,
        "gridPos": {
            "x": ((panel_id - 1) % 2) * 12,
            "y": ((panel_id - 1) // 2) * 8,
            "w": 12,
            "h": 8,
        },
        "datasource": {"type": "prometheus", "uid": cfg["grafana_datasource_uid"]},
        "targets": [
            {
                "refId": "A",
                "expr": expression,
                "legendFormat": "{{model_version}} {{source}}",
                "range": kind == "timeseries",
                "instant": kind != "timeseries",
            }
        ],
        "fieldConfig": {
            "defaults": {
                "unit": unit,
                "noValue": "No measurement",
                "color": {"mode": "palette-classic"},
            },
            "overrides": [],
        },
        "options": {
            "reduceOptions": {"calcs": ["lastNotNull"], "fields": "", "values": False},
            "legend": {"displayMode": "list", "placement": "bottom"},
            "tooltip": {"mode": "multi"},
        }
        if kind == "timeseries"
        else {
            "reduceOptions": {"calcs": ["lastNotNull"], "fields": "", "values": False},
            "textMode": "auto",
            "colorMode": "value",
            "graphMode": "none",
        },
    }


def grafana_dashboard(cfg: dict) -> dict:
    """Use explicit source/model filters; absent flags are never rendered as healthy."""
    job = "job=" + json.dumps(cfg["job_name"])
    partition = "{" + job + ',model_version=~"$model_version",source=~"$source"}'
    all_job = "{" + job + "}"
    panels = [
        _panel(
            cfg,
            1,
            "Inference throughput",
            'sum by(model_version,source) (rate({__name__=~"interview_predictions_total|interview_prediction_errors_total",'
            + job
            + ',model_version=~"$model_version",source=~"$source"}[$__rate_interval]))',
            unit="reqps",
            description="Actual successful plus rejected/failed attempts. Scrapes and monitoring routes are excluded.",
        ),
        _panel(
            cfg,
            2,
            "Rejected / failed attempts",
            f"sum by(model_version,source) (rate(interview_prediction_errors_total{partition}[$__rate_interval]))",
            unit="reqps",
            description="Includes validation, preprocessing, unavailable runtime and captured inference failures. Error categories are not labels.",
        ),
        _panel(
            cfg,
            3,
            "Inference p95 latency",
            f"histogram_quantile(0.95, sum by(le,model_version,source) (rate(interview_inference_duration_seconds_bucket{partition}[$__rate_interval])))",
            unit="s",
            description="Histogram approximation of monotonic inference duration only; telemetry excluded. Rejections before inference have no duration.",
        ),
        _panel(
            cfg,
            4,
            "Actual serving version / model readiness",
            "interview_active_model" + all_job,
            kind="stat",
            description="Exactly one actual serving version has value 1. No series means no serving version reported; inspect target and telemetry status. Never a configured/fallback model guess.",
        ),
        _panel(
            cfg,
            5,
            "Telemetry operational",
            "interview_monitoring_ready" + all_job,
            kind="stat",
            description="0 = degraded, 1 = operational. This is not a claim of sufficient sample support.",
        ),
        _panel(
            cfg,
            6,
            "Scrape target available",
            "up" + all_job,
            kind="stat",
            description="Prometheus-generated scrape outcome. Authentication failures make this zero.",
        ),
        _panel(
            cfg,
            7,
            "Input drift decision",
            "interview_data_drift_detected" + partition,
            kind="stat",
            description="0 = assessed normal, 1 = detected. Unknown flags are omitted, never zero-filled. See support and status API for insufficient/unavailable reasons.",
        ),
        _panel(
            cfg,
            8,
            "Prediction drift decision",
            "interview_prediction_drift_detected" + partition,
            kind="stat",
            description="Requires actual reference predictions for this model. Human labels are not prediction references.",
        ),
        _panel(
            cfg,
            9,
            "Drifted features",
            "interview_drifted_features" + partition,
            description="Measured count among six required features; absent when overall result is unknown.",
        ),
        _panel(
            cfg,
            10,
            "Drifted feature share",
            "interview_drifted_feature_share" + partition,
            unit="percentunit",
        ),
        _panel(
            cfg,
            11,
            "Assessed window support",
            "interview_monitoring_sample_size" + partition,
            description=f"No series = no current assessment. Zero = an actual assessed empty window. Initial minimum is {cfg['minimum_sample_size']} per feature; total size alone does not establish valid feature support.",
        ),
        _panel(
            cfg,
            12,
            "Age of last assessment",
            "time() - interview_monitoring_last_run_timestamp_seconds" + partition,
            unit="s",
            description="Age is computed from a metric value, not a timestamp label. Old evidence must not be read as a fresh assessment.",
        ),
        _panel(
            cfg,
            13,
            "Failed prediction log writes",
            f"sum by(model_version,source) (rate(interview_prediction_logging_errors_total{partition}[$__rate_interval]))",
            unit="ops",
            description="Real logger failures in this process; counters are not rebuilt from retained rows.",
        ),
        _panel(
            cfg,
            14,
            "Feature drift decisions",
            "interview_feature_drift_detected" + partition,
            description="Only measured decisions for the active feature schema are exposed.",
        ),
        _panel(
            cfg,
            15,
            "Feature KS p-values · schema 1.0.0",
            "interview_feature_drift_score" + partition,
            description="These are KS p-values, not generic severity. Compare only with the documented per-feature KS policy; no arbitrary threshold overlay.",
        ),
        _panel(
            cfg,
            16,
            "Predicted quality distribution",
            f"sum by(predicted_quality) (rate(interview_predictions_total{partition}[$__rate_interval]))",
            unit="reqps",
            description="Actual model categories, never ground truth or generated grades.",
        ),
        _panel(
            cfg,
            17,
            "Human-labeled accuracy",
            "interview_model_accuracy" + partition,
            unit="percentunit",
            description="Available only for valid inherited human ground truth. Simulation/training evidence is not independent evaluation.",
        ),
        _panel(
            cfg,
            18,
            "Human-labeled macro F1",
            "interview_model_macro_f1" + partition,
            unit="percentunit",
        ),
        _panel(
            cfg,
            19,
            "Human-labeled class recall",
            "interview_model_class_recall" + partition,
            unit="percentunit",
            description="Absent actual classes have no recall measurement; unknowns are omitted.",
        ),
    ]
    for panel in panels:
        if panel["id"] == 4:
            panel["options"]["textMode"] = "value_and_name"
            panel["targets"][0]["legendFormat"] = "{{model_version}}"
        if panel["type"] == "timeseries":
            panel["fieldConfig"]["defaults"]["custom"] = {
                "drawStyle": "line",
                "lineWidth": 2,
                "fillOpacity": 10,
                "showPoints": "never",
                "spanNulls": False,
            }
        if panel["id"] in (7, 8):
            panel["fieldConfig"]["defaults"]["mappings"] = [
                {
                    "type": "value",
                    "options": {
                        "0": {"text": "Normal", "color": "green"},
                        "1": {"text": "Drift detected", "color": "red"},
                    },
                }
            ]
            panel["fieldConfig"]["defaults"]["noValue"] = "Unknown · inspect support/status"
        if panel["id"] in (5, 6):
            panel["fieldConfig"]["defaults"]["mappings"] = [
                {
                    "type": "value",
                    "options": {
                        "0": {"text": "Degraded / unavailable", "color": "red"},
                        "1": {"text": "Operational", "color": "green"},
                    },
                }
            ]
        if panel["id"] in (14, 15):
            panel["targets"][0]["legendFormat"] = "{{model_version}} {{source}} {{feature}}"
        if panel["id"] == 16:
            panel["targets"][0]["legendFormat"] = "{{predicted_quality}}"
        if panel["id"] == 19:
            panel["targets"][0]["legendFormat"] = "{{model_version}} {{source}} {{quality_class}}"
    panels.append(
        {
            "id": 20,
            "type": "text",
            "title": "Simulation jobs and unknown monitoring states",
            "gridPos": {"x": 12, "y": 72, "w": 12, "h": 10},
            "options": {
                "mode": "markdown",
                "content": "Simulation jobs are real persisted records (queued / running / completed / failed) in the authenticated administrative API. "
                "The approved metrics contract has no job-state metric; this panel intentionally invents no job counts. "
                f"[Open the protected MLOps dashboard]({cfg['grafana_admin_url']}) to inspect returned run IDs and progress.\n\n"
                "**No data:** no assessment/support series. **Insufficient data:** drift flags are omitted until per-feature support suffices. "
                "**Unavailable:** drift flags are omitted when dependencies/reference statistics are unavailable; telemetry readiness may be degraded. "
                "**Normal / detected:** only explicit measured flags 0 / 1. "
                "The contract has no per-partition status metric, so the exact distinction between insufficient_data and unavailable is authoritative in "
                "`GET /monitoring/status?model_version=<version>&source=<source>`. Do not infer a healthy status from a missing line. "
                "Never put the admin API token in a browser link or panel. Simulation sources are opt-in; user is the default.",
            },
        }
    )
    variables = [
        {
            "name": "model_version",
            "label": "Model version",
            "type": "query",
            "datasource": {"type": "prometheus", "uid": cfg["grafana_datasource_uid"]},
            "query": f'label_values({{__name__=~"interview_active_model|interview_monitoring_sample_size|interview_predictions_total",{job}}},model_version)',
            "refresh": 2,
            "multi": False,
            "includeAll": True,
            "allValue": ".*",
            "current": {"text": "All", "value": "$__all"},
        },
        {
            "name": "source",
            "label": "Traffic source",
            "type": "custom",
            "query": "user,simulation_normal,simulation_drift",
            "multi": False,
            "includeAll": False,
            "current": {"text": "user", "value": "user"},
        },
    ]
    return {
        "uid": cfg["grafana_dashboard_uid"],
        "title": cfg["grafana_dashboard_title"],
        "schemaVersion": 39,
        "version": 1,
        "editable": False,
        "tags": ["phase3", "interview", "monitoring"],
        "timezone": "utc",
        "refresh": cfg["grafana_refresh"],
        "time": {"from": "now-30m", "to": "now"},
        "panels": panels,
        "templating": {"list": variables},
        "annotations": {"list": []},
        "links": [
            {
                "title": "Protected MLOps dashboard",
                "type": "link",
                "url": cfg["grafana_admin_url"],
                "targetBlank": True,
            }
        ],
    }


def build_artifacts(cfg: dict) -> dict[str, str]:
    """Return deterministic file contents; no secret values are embedded or read."""
    datasource = {
        "apiVersion": 1,
        "datasources": [
            {
                "name": cfg["grafana_datasource_name"],
                "uid": cfg["grafana_datasource_uid"],
                "type": "prometheus",
                "access": "proxy",
                "url": "$" + cfg["grafana_datasource_environment"],
                "isDefault": True,
                "editable": False,
                "jsonData": {"httpMethod": "POST", "timeInterval": cfg["scrape_interval"]},
            }
        ],
    }
    provider = {
        "apiVersion": 1,
        "providers": [
            {
                "name": cfg["grafana_dashboard_uid"],
                "orgId": 1,
                "folder": cfg["grafana_folder"],
                "type": "file",
                "disableDeletion": True,
                "allowUiUpdates": False,
                "updateIntervalSeconds": cfg["dashboard_poll_seconds"],
                "options": {"path": cfg["container_dashboard_path"]},
            }
        ],
    }
    grafana_ini = f"""# Generated from monitoring/prometheus/params.yaml; no credential value.
[auth.anonymous]
enabled = false
[users]
allow_sign_up = false
[security]
admin_password = $__file{{{cfg["grafana_admin_password_file"]}}}
[analytics]
reporting_enabled = false
check_for_updates = false
[paths]
data = {cfg["grafana_data_path"]}
"""
    artifacts = {
        "prometheus": yaml.safe_dump(prometheus_config(cfg), sort_keys=False),
        "rule_tests": yaml.safe_dump(rule_tests(cfg), sort_keys=False),
        "targets": yaml.safe_dump([{"targets": [cfg["backend_target"]]}], sort_keys=False),
        "alerts": yaml.safe_dump(alert_rules(cfg), sort_keys=False),
        "datasource": yaml.safe_dump(datasource, sort_keys=False),
        "provider": yaml.safe_dump(provider, sort_keys=False),
        "dashboard": json.dumps(grafana_dashboard(cfg), indent=2, ensure_ascii=False) + "\n",
        "grafana_ini": grafana_ini,
    }
    return artifacts


def generate(params_path: Path, *, check: bool = False) -> None:
    """Write only configured owned artifacts, or detect generated-file drift without writes."""
    cfg = yaml.safe_load(params_path.read_text())["phase3_observability"]
    for name, content in build_artifacts(cfg).items():
        path = (params_path.resolve().parent / cfg["outputs"][name]).resolve()
        if check:
            if not path.is_file() or path.read_text() != content:
                raise ValueError("Provisioning artifacts differ from params.yaml")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content)


def main() -> None:
    """Generate/check Person 2 configuration without launching services."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--params", required=True, type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    generate(args.params, check=args.check)
    LOGGER.info(
        "monitoring_provisioning_validated" if args.check else "monitoring_provisioning_generated"
    )


if __name__ == "__main__":
    main()
