# /// script
# requires-python = "==3.12.*"
# dependencies = ["grpcio>=1.74", "locust>=2.43,<3", "mlserver>=1.7,<2"]
# ///

from __future__ import annotations

from pathlib import Path
import subprocess
import sys


def main() -> int:
    locustfile = Path(__file__).with_name("locustfile.py")
    command = [sys.executable, "-m", "locust", "-f", str(locustfile), *sys.argv[1:]]
    completed = subprocess.run(command, check=False)
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())

