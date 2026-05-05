# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["numpy>=2", "onnx>=1.17"]
# ///

from pathlib import Path
import shutil

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


BENCH_MODEL_DIR = Path("benchmarks/onnx-serving/models")
MODEL_PATH = BENCH_MODEL_DIR / "dynamic-mlp.onnx"
ARROW_SCHEMA_PATH = BENCH_MODEL_DIR / "dynamic-mlp.arrow.toml"
MODEL_REPOSITORY = Path("benchmarks/onnx-serving/model-repository")
TRITON_MODEL_NAME = "dynamic_mlp"
INPUT_NAME = "features"
OUTPUT_NAME = "scores"


def build_model() -> onnx.ModelProto:
    weights = np.linspace(-0.02, 0.02, 784 * 10, dtype=np.float32).reshape(784, 10)
    bias = np.linspace(-0.1, 0.1, 10, dtype=np.float32)

    graph = helper.make_graph(
        [
            helper.make_node("MatMul", [INPUT_NAME, "weight"], ["matmul_out"]),
            helper.make_node("Add", ["matmul_out", "bias"], [OUTPUT_NAME]),
        ],
        "dynamic_mlp",
        [helper.make_tensor_value_info(INPUT_NAME, TensorProto.FLOAT, ["batch", 784])],
        [helper.make_tensor_value_info(OUTPUT_NAME, TensorProto.FLOAT, ["batch", 10])],
        [
            numpy_helper.from_array(weights, name="weight"),
            numpy_helper.from_array(bias, name="bias"),
        ],
    )
    model = helper.make_model(
        graph,
        producer_name="iskander-benchmark",
        opset_imports=[helper.make_opsetid("", 17)],
    )
    model.ir_version = 9
    onnx.checker.check_model(model)
    return model


def write_triton_config(target_dir: Path) -> None:
    (target_dir / "config.pbtxt").write_text(
        f'''name: "{TRITON_MODEL_NAME}"
platform: "onnxruntime_onnx"
max_batch_size: 128
input [
  {{
    name: "{INPUT_NAME}"
    data_type: TYPE_FP32
    dims: [ 784 ]
  }}
]
output [
  {{
    name: "{OUTPUT_NAME}"
    data_type: TYPE_FP32
    dims: [ 10 ]
  }}
]
instance_group [
  {{
    count: 1
    kind: KIND_CPU
  }}
]
'''
    )


def write_arrow_schema_manifest() -> None:
    ARROW_SCHEMA_PATH.write_text(
        f'''model_name = "dynamic-mlp"
version = "1"

[[inputs]]
name = "{INPUT_NAME}"
dtype = "F32"
shape = [784]
required = true

[[outputs]]
name = "{OUTPUT_NAME}"
dtype = "F32"
shape = [10]
'''
    )


def main() -> None:
    BENCH_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model = build_model()
    onnx.save(model, MODEL_PATH)
    write_arrow_schema_manifest()

    if MODEL_REPOSITORY.exists():
        shutil.rmtree(MODEL_REPOSITORY)

    target_dir = MODEL_REPOSITORY / TRITON_MODEL_NAME
    version_dir = target_dir / "1"
    version_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(MODEL_PATH, version_dir / "model.onnx")
    write_triton_config(target_dir)

    print(f"model={MODEL_PATH}")
    print(f"arrow_schema={ARROW_SCHEMA_PATH}")
    print(f"triton_model={target_dir}")


if __name__ == "__main__":
    main()
