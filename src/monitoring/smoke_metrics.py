"""Isolated native Prometheus scrape check; never deploy or touch existing services.

Only two new temporary processes are started, bound to configured loopback
addresses/ephemeral ports, and always stopped. No model inference or artificial
prediction/counter traffic is generated. Secrets stay in memory/private files.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import secrets
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import httpx
import yaml

LOGGER = logging.getLogger(__name__)


def _free_port(host: str, port: int) -> int:
    """Ask the OS for a temporary test port without using production bindings."""
    with socket.socket() as sock:
        sock.bind((host, port))
        return sock.getsockname()[1]


def run_smoke(params_path: Path) -> dict:
    """Verify the real HTTP auth/scrape/protocol path against native Prometheus."""
    cfg = yaml.safe_load(params_path.read_text())["phase3_observability"]
    options = cfg["validation"]
    root = params_path.resolve().parent
    host = options["bind_host"]
    if host != "127.0.0.1":
        raise ValueError("Smoke tests require IPv4 loopback bindings")
    api_port = _free_port(host, options["port"])
    prom_port = _free_port(host, options["port"])
    Path(options["work_dir"]).mkdir(parents=True, exist_ok=True, mode=0o700)
    with tempfile.TemporaryDirectory(dir=options["work_dir"]) as directory:
        temporary = Path(directory)
        data = yaml.safe_load((root / options["metrics_params"]).resolve().read_text())
        data["phase3_monitoring"]["database_path"] = str(temporary / "private" / "events.sqlite3")
        data["phase3_monitoring"]["metrics_demo"] = {"host": host, "port": api_port}
        local_params = temporary / "params.yaml"
        local_params.write_text(yaml.safe_dump(data))
        token = secrets.token_urlsafe()
        credential = temporary / "scrape-secret"
        credential.write_text(token)
        credential.chmod(0o600)
        conf = {
            "global": {"scrape_interval": cfg["scrape_interval"]},
            "scrape_configs": [
                {
                    "job_name": cfg["job_name"],
                    "metrics_path": cfg["metrics_path"],
                    "scrape_timeout": cfg["scrape_timeout"],
                    "authorization": {"type": "Bearer", "credentials_file": str(credential)},
                    "static_configs": [{"targets": [f"{host}:{api_port}"]}],
                }
            ],
        }
        path = temporary / "prometheus.yml"
        path.write_text(yaml.safe_dump(conf))
        environment = {**os.environ, "MLOPS_ADMIN_TOKEN": token}
        environment.pop("MLOPS_MONITORING_DB", None)
        processes = []
        try:
            with (
                (temporary / "api.log").open("w") as api_log,
                (temporary / "prometheus.log").open("w") as prom_log,
            ):
                processes.append(
                    subprocess.Popen(
                        [
                            options["python_path"],
                            str((root / options["metrics_script"]).resolve()),
                            "--params",
                            str(local_params),
                        ],
                        env=environment,
                        stdout=api_log,
                        stderr=api_log,
                    )
                )
                processes.append(
                    subprocess.Popen(
                        [
                            options["prometheus_path"],
                            "--config.file=" + str(path),
                            "--storage.tsdb.path=" + str(temporary / "tsdb"),
                            "--web.listen-address=" + f"{host}:{prom_port}",
                        ],
                        stdout=prom_log,
                        stderr=prom_log,
                    )
                )
                return _verify(host, api_port, prom_port, token, cfg)
        finally:
            for process in processes:
                process.terminate()
            for process in processes:
                try:
                    process.wait(timeout=options["shutdown_timeout_seconds"])
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=options["shutdown_timeout_seconds"])


def _verify(host: str, api_port: int, prom_port: int, token: str, cfg: dict) -> dict:
    """Wait for observed scrape success; report only measurements actually read."""
    options = cfg["validation"]
    deadline = time.monotonic() + options["timeout_seconds"]
    url = f"http://{host}:{api_port}"
    with httpx.Client(timeout=options["shutdown_timeout_seconds"], trust_env=False) as client:
        while time.monotonic() < deadline:
            try:
                response = client.get(
                    f"http://{host}:{prom_port}/api/v1/query",
                    params={"query": 'up{job="' + cfg["job_name"] + '"}'},
                )
                result = response.json()["data"]["result"]
                if result and float(result[0]["value"][1]) == 1:
                    observed_up = float(result[0]["value"][1])
                    break
            except (httpx.HTTPError, ValueError, KeyError):
                pass
            time.sleep(options["poll_seconds"])
        else:
            raise ValueError("Native authenticated scrape did not become healthy")
        unauth = client.get(url + "/metrics")
        authenticated = client.get(url + "/metrics", headers={"Authorization": "Bearer " + token})
        if unauth.status_code != 401 or authenticated.status_code != 200:
            raise ValueError("Unexpected exposition authorization result")
        measurements = {}
        for metric in (
            "interview_monitoring_ready",
            "interview_predictions_total",
            "interview_active_model",
        ):
            result = client.get(
                f"http://{host}:{prom_port}/api/v1/query", params={"query": metric}
            ).json()["data"]["result"]
            measurements[metric] = [float(series["value"][1]) for series in result]
        if measurements != {
            "interview_monitoring_ready": [0.0],
            "interview_predictions_total": [],
            "interview_active_model": [],
        }:
            raise ValueError("Uninstrumented demo must not invent model observations")
        return {
            "mode": "isolated_native_scrape_no_inference",
            "scrape_up": observed_up,
            "unauthenticated_http_status": unauth.status_code,
            "authenticated_http_status": authenticated.status_code,
            "measurements": measurements,
        }


def main() -> None:
    """Run the short-lived smoke procedure with explicitly configured native tools."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--params", required=True, type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    LOGGER.info("native_scrape_validation %s", json.dumps(run_smoke(args.params), sort_keys=True))


if __name__ == "__main__":
    main()
