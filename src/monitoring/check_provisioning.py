"""Native promtool validation without Docker, network access or running services.

All temporary paths/tool settings are explicit in component params. A generated
validation copy changes only container-mounted file paths to local test paths;
the original deployment configuration is also checked with --syntax-only.
"""

from __future__ import annotations

import argparse
import json
import logging
import secrets
import subprocess
import sys
import tempfile
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import yaml

from src.monitoring.provisioning import build_artifacts, generate

LOGGER = logging.getLogger(__name__)


def _run(arguments: list[str], *, cwd: Path | None = None, input_text: str | None = None) -> str:
    """Fail on native errors, without echoing credential-bearing files or tracebacks."""
    result = subprocess.run(
        arguments, cwd=cwd, input=input_text, capture_output=True, text=True, check=False
    )
    if result.returncode:
        raise ValueError("Native Prometheus validation failed: " + result.stdout + result.stderr)
    return result.stdout + result.stderr


def validate(params_path: Path) -> dict[str, int | str]:
    """Check real config/rules/alert behavior and parse every dashboard PromQL query."""
    generate(params_path, check=True)
    cfg = yaml.safe_load(params_path.read_text())["phase3_observability"]
    tool = cfg["validation"]["promtool_path"]
    version = _run([tool, "--version"])
    if "version " + cfg["validation"]["expected_promtool_version"] + " " not in version:
        raise ValueError("Unexpected native validation tool version")
    artifacts = build_artifacts(cfg)
    root = params_path.resolve().parent
    _run([tool, "check", "config", "--syntax-only", str(root / cfg["outputs"]["prometheus"])])
    _run([tool, "check", "rules", str(root / cfg["outputs"]["alerts"])])
    _run([tool, "test", "rules", str(root / cfg["outputs"]["rule_tests"])], cwd=root)
    work = Path(cfg["validation"]["work_dir"])
    work.mkdir(parents=True, exist_ok=True, mode=0o700)
    with tempfile.TemporaryDirectory(dir=work) as temporary:
        local = Path(temporary)
        credential = local / "test-only-credential"
        credential.write_text(secrets.token_urlsafe())
        credential.chmod(0o600)
        target = local / "backend.yml"
        target.write_text(artifacts["targets"])
        conf = yaml.safe_load(artifacts["prometheus"])
        conf["rule_files"] = [str(root / cfg["outputs"]["alerts"])]
        scrape = conf["scrape_configs"][0]
        scrape["authorization"]["credentials_file"] = str(credential)
        scrape["file_sd_configs"][0]["files"] = [str(target)]
        local_conf = local / "prometheus.yml"
        local_conf.write_text(yaml.safe_dump(conf))
        _run([tool, "check", "config", str(local_conf)])
        dashboard = json.loads(artifacts["dashboard"])
        expressions = [
            target["expr"] for panel in dashboard["panels"] for target in panel.get("targets", [])
        ]
        for variable in dashboard["templating"]["list"]:
            if variable["type"] == "query":
                expressions.append(
                    variable["query"].removeprefix("label_values(").removesuffix(",model_version)")
                )
        rules = []
        for index, expression in enumerate(expressions):
            expr = (
                expression.replace("$__rate_interval", cfg["rate_interval"])
                .replace("$model_version", ".*")
                .replace("$source", "user")
            )
            rules.append({"record": f"interview_validation_panel_{index}", "expr": expr})
        path = local / "dashboard-queries.yml"
        path.write_text(
            yaml.safe_dump({"groups": [{"name": "dashboard-query-validation", "rules": rules}]})
        )
        _run([tool, "check", "rules", str(path)])
    return {
        "promtool_version": cfg["validation"]["expected_promtool_version"],
        "alert_rules": len(yaml.safe_load(artifacts["alerts"])["groups"][0]["rules"]),
        "alert_cases": len(yaml.safe_load(artifacts["rule_tests"])["tests"]),
        "dashboard_queries": len(expressions),
    }


def main() -> None:
    """Run validation only; never start Prometheus, Grafana or existing containers."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--params", required=True, type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    LOGGER.info("native_validation %s", json.dumps(validate(args.params), sort_keys=True))


if __name__ == "__main__":
    main()
