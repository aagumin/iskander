# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = []
# ///

from __future__ import annotations

import shutil
from pathlib import Path


ROOT = Path("benchmarks/onnx-serving")
MODELS = {
    "dynamic-mlp": ROOT / "models" / "dynamic-mlp.onnx",
    "complex-io": ROOT / "models" / "complex-io.onnx",
}


def main() -> None:
    copied = 0
    for name, source in MODELS.items():
        if not source.exists():
            continue
        destination = ROOT / "mlserver" / name / "model.onnx"
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
        copied += 1
        print(f"wrote {destination}")
    if copied == 0:
        raise SystemExit("no ONNX benchmark models found; run a model preparation script first")


if __name__ == "__main__":
    main()
