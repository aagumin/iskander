# /// script
# requires-python = "==3.12.*"
# dependencies = ["mlserver>=1.7,<2", "numpy>=2", "onnxruntime>=1.18"]
# ///

from __future__ import annotations

from pathlib import Path
import subprocess


def main() -> int:
    config_dir = Path(__file__).resolve().parent
    repo_root = Path(__file__).resolve().parents[2]
    command = ["mlserver", "start", str(config_dir)]
    try:
        completed = subprocess.run(command, check=False, cwd=repo_root)
    except KeyboardInterrupt:
        return 130
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())
