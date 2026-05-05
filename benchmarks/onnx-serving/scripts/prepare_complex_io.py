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
MODEL_PATH = BENCH_MODEL_DIR / "complex-io.onnx"
ARROW_SCHEMA_PATH = BENCH_MODEL_DIR / "complex-io.arrow.toml"
MODEL_REPOSITORY = Path("benchmarks/onnx-serving/model-repository")
TRITON_MODEL_NAME = "complex_io"

DENSE_NAME = "dense_features"
TOKEN_IDS_NAME = "token_ids"
TOKEN_MASK_NAME = "token_mask"
CONTEXT_NAME = "context"
SCORES_NAME = "scores"
EMBEDDING_NAME = "embedding"


def build_model() -> onnx.ModelProto:
    rng = np.random.default_rng(42)
    dense_weight = rng.normal(0.0, 0.02, (64, 16)).astype(np.float32)
    token_weight = rng.normal(0.0, 0.001, (32, 16)).astype(np.float32)
    context_weight = rng.normal(0.0, 0.02, (32, 32)).astype(np.float32)
    scores_bias = np.linspace(-0.05, 0.05, 16, dtype=np.float32)
    context_shape = np.array([-1, 32], dtype=np.int64)

    graph = helper.make_graph(
        [
            helper.make_node("MatMul", [DENSE_NAME, "dense_weight"], ["dense_scores"]),
            helper.make_node("Cast", [TOKEN_IDS_NAME], ["token_ids_f32"], to=TensorProto.FLOAT),
            helper.make_node("Cast", [TOKEN_MASK_NAME], ["token_mask_f32"], to=TensorProto.FLOAT),
            helper.make_node("Mul", ["token_ids_f32", "token_mask_f32"], ["masked_tokens"]),
            helper.make_node("MatMul", ["masked_tokens", "token_weight"], ["token_scores"]),
            helper.make_node("Add", ["dense_scores", "token_scores"], ["scores_without_bias"]),
            helper.make_node("Add", ["scores_without_bias", "scores_bias"], [SCORES_NAME]),
            helper.make_node("Reshape", [CONTEXT_NAME, "context_shape"], ["context_flat"]),
            helper.make_node("MatMul", ["context_flat", "context_weight"], [EMBEDDING_NAME]),
        ],
        "complex_io",
        [
            helper.make_tensor_value_info(DENSE_NAME, TensorProto.FLOAT, ["batch", 64]),
            helper.make_tensor_value_info(TOKEN_IDS_NAME, TensorProto.INT64, ["batch", 32]),
            helper.make_tensor_value_info(TOKEN_MASK_NAME, TensorProto.INT64, ["batch", 32]),
            helper.make_tensor_value_info(CONTEXT_NAME, TensorProto.FLOAT, ["batch", 4, 8]),
        ],
        [
            helper.make_tensor_value_info(SCORES_NAME, TensorProto.FLOAT, ["batch", 16]),
            helper.make_tensor_value_info(EMBEDDING_NAME, TensorProto.FLOAT, ["batch", 32]),
        ],
        [
            numpy_helper.from_array(dense_weight, name="dense_weight"),
            numpy_helper.from_array(token_weight, name="token_weight"),
            numpy_helper.from_array(context_weight, name="context_weight"),
            numpy_helper.from_array(scores_bias, name="scores_bias"),
            numpy_helper.from_array(context_shape, name="context_shape"),
        ],
    )
    model = helper.make_model(
        graph,
        producer_name="iskander-complex-benchmark",
        opset_imports=[helper.make_opsetid("", 17)],
    )
    model.ir_version = 9
    onnx.checker.check_model(model)
    return model


def write_arrow_schema_manifest() -> None:
    ARROW_SCHEMA_PATH.write_text(
        f'''model_name = "complex-io"
version = "1"

[[inputs]]
name = "{DENSE_NAME}"
dtype = "F32"
shape = [64]
required = true

[[inputs]]
name = "{TOKEN_IDS_NAME}"
dtype = "I64"
shape = [32]
required = true

[[inputs]]
name = "{TOKEN_MASK_NAME}"
dtype = "I64"
shape = [32]
required = true

[[inputs]]
name = "{CONTEXT_NAME}"
dtype = "F32"
shape = [4, 8]
required = true

[[outputs]]
name = "{SCORES_NAME}"
dtype = "F32"
shape = [16]

[[outputs]]
name = "{EMBEDDING_NAME}"
dtype = "F32"
shape = [32]
'''
    )


def write_triton_config(target_dir: Path) -> None:
    (target_dir / "config.pbtxt").write_text(
        f'''name: "{TRITON_MODEL_NAME}"
platform: "onnxruntime_onnx"
max_batch_size: 128
input [
  {{
    name: "{DENSE_NAME}"
    data_type: TYPE_FP32
    dims: [ 64 ]
  }},
  {{
    name: "{TOKEN_IDS_NAME}"
    data_type: TYPE_INT64
    dims: [ 32 ]
  }},
  {{
    name: "{TOKEN_MASK_NAME}"
    data_type: TYPE_INT64
    dims: [ 32 ]
  }},
  {{
    name: "{CONTEXT_NAME}"
    data_type: TYPE_FP32
    dims: [ 4, 8 ]
  }}
]
output [
  {{
    name: "{SCORES_NAME}"
    data_type: TYPE_FP32
    dims: [ 16 ]
  }},
  {{
    name: "{EMBEDDING_NAME}"
    data_type: TYPE_FP32
    dims: [ 32 ]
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


def main() -> None:
    BENCH_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model = build_model()
    onnx.save(model, MODEL_PATH)
    write_arrow_schema_manifest()

    target_dir = MODEL_REPOSITORY / TRITON_MODEL_NAME
    if target_dir.exists():
        shutil.rmtree(target_dir)
    version_dir = target_dir / "1"
    version_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(MODEL_PATH, version_dir / "model.onnx")
    write_triton_config(target_dir)

    print(f"model={MODEL_PATH}")
    print(f"arrow_schema={ARROW_SCHEMA_PATH}")
    print(f"triton_model={target_dir}")


if __name__ == "__main__":
    main()
