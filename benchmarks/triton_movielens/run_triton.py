# /// script
# requires-python = "==3.12.*"
# ///

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.triton_movielens.repository import load_config, write_model_repository


def main() -> int:
    config = load_config(repo_root=REPO_ROOT)
    write_model_repository(config)

    command = [
        "docker",
        "run",
        "--rm",
        "--name",
        config.container_name,
        "-p",
        f"{config.http_port}:8000",
        "-p",
        f"{config.grpc_port}:8001",
        "-p",
        f"{config.metrics_port}:8002",
        "-v",
        f"{config.model_repository}:/models:ro",
        config.image,
        "tritonserver",
        "--model-repository=/models",
        "--disable-auto-complete-config",
    ]
    try:
        completed = subprocess.run(command, check=False, cwd=REPO_ROOT)
    except KeyboardInterrupt:
        return 130
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())
