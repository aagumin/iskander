from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import os
from pathlib import Path
import shutil

DEFAULT_IMAGE = "nvcr.io/nvidia/tritonserver:26.04-py3"
DEFAULT_MODEL_NAME = "movielens-two-tower"
DEFAULT_MODEL_PATH = Path("devmodels/movielens_two_tower/artifacts/two_tower.onnx")
DEFAULT_MODEL_REPOSITORY = Path("benchmarks/triton_movielens/.generated/model_repository")
DEFAULT_CONTAINER_NAME = "iskander-benchmark-triton-movielens"
DEFAULT_HTTP_PORT = 8000
DEFAULT_GRPC_PORT = 8001
DEFAULT_METRICS_PORT = 8002
DEFAULT_INTRA_OP_THREAD_COUNT = 4
DEFAULT_INTER_OP_THREAD_COUNT = 1


@dataclass(frozen=True)
class TritonServerConfig:
    image: str
    model_name: str
    model_path: Path
    model_repository: Path
    container_name: str
    http_port: int
    grpc_port: int
    metrics_port: int
    intra_op_thread_count: int
    inter_op_thread_count: int
    parallel_execution: bool
    memory_pattern: bool


def load_config(
    env: Mapping[str, str] | None = None,
    *,
    repo_root: Path | None = None,
) -> TritonServerConfig:
    values = os.environ if env is None else env
    root = Path.cwd() if repo_root is None else repo_root
    intra = _positive_int(
        values.get("TRITON_INTRA_OP_THREAD_COUNT", str(DEFAULT_INTRA_OP_THREAD_COUNT)),
        "TRITON_INTRA_OP_THREAD_COUNT",
    )
    inter = _positive_int(
        values.get("TRITON_INTER_OP_THREAD_COUNT", str(DEFAULT_INTER_OP_THREAD_COUNT)),
        "TRITON_INTER_OP_THREAD_COUNT",
    )
    http_port = _positive_int(values.get("TRITON_HTTP_PORT", str(DEFAULT_HTTP_PORT)), "TRITON_HTTP_PORT")
    grpc_port = _positive_int(values.get("TRITON_GRPC_PORT", str(DEFAULT_GRPC_PORT)), "TRITON_GRPC_PORT")
    metrics_port = _positive_int(
        values.get("TRITON_METRICS_PORT", str(DEFAULT_METRICS_PORT)),
        "TRITON_METRICS_PORT",
    )

    return TritonServerConfig(
        image=values.get("TRITON_IMAGE", DEFAULT_IMAGE),
        model_name=values.get("TRITON_MODEL_NAME", DEFAULT_MODEL_NAME),
        model_path=root / Path(values.get("TRITON_MODEL_PATH", str(DEFAULT_MODEL_PATH))),
        model_repository=root / Path(values.get("TRITON_MODEL_REPOSITORY", str(DEFAULT_MODEL_REPOSITORY))),
        container_name=values.get("TRITON_CONTAINER_NAME", DEFAULT_CONTAINER_NAME),
        http_port=http_port,
        grpc_port=grpc_port,
        metrics_port=metrics_port,
        intra_op_thread_count=intra,
        inter_op_thread_count=inter,
        parallel_execution=_parse_bool(values.get("TRITON_PARALLEL_EXECUTION", "false")),
        memory_pattern=_parse_bool(values.get("TRITON_MEMORY_PATTERN", "true")),
    )


def render_config_pbtxt(config: TritonServerConfig) -> str:
    execution_mode = "1" if config.parallel_execution else "0"
    enable_mem_pattern = "1" if config.memory_pattern else "0"
    return f"""name: "{config.model_name}"
backend: "onnxruntime"
default_model_filename: "model.onnx"
max_batch_size: 0

input [
  {{
    name: "user_id"
    data_type: TYPE_INT64
    dims: [ -1 ]
  }},
  {{
    name: "movie_id"
    data_type: TYPE_INT64
    dims: [ -1 ]
  }}
]

output [
  {{
    name: "score"
    data_type: TYPE_FP32
    dims: [ -1, 1 ]
  }},
  {{
    name: "user_embedding"
    data_type: TYPE_FP32
    dims: [ -1, 32 ]
  }},
  {{
    name: "movie_embedding"
    data_type: TYPE_FP32
    dims: [ -1, 32 ]
  }}
]

instance_group [
  {{
    kind: KIND_CPU
    count: 1
  }}
]

parameters {{
  key: "intra_op_thread_count"
  value: {{ string_value: "{config.intra_op_thread_count}" }}
}}
parameters {{
  key: "inter_op_thread_count"
  value: {{ string_value: "{config.inter_op_thread_count}" }}
}}
parameters {{
  key: "execution_mode"
  value: {{ string_value: "{execution_mode}" }}
}}
parameters {{
  key: "enable_mem_pattern"
  value: {{ string_value: "{enable_mem_pattern}" }}
}}
"""


def write_model_repository(config: TritonServerConfig) -> Path:
    model_dir = config.model_repository / config.model_name
    version_dir = model_dir / "1"
    version_dir.mkdir(parents=True, exist_ok=True)
    if not config.model_path.is_file():
        raise FileNotFoundError(f"Triton ONNX model not found at {config.model_path}")

    shutil.copy2(config.model_path, version_dir / "model.onnx")
    (model_dir / "config.pbtxt").write_text(render_config_pbtxt(config), encoding="utf-8")
    return model_dir


def _positive_int(raw_value: str, env_name: str) -> int:
    value = int(raw_value)
    if value < 1:
        raise ValueError(f"{env_name} must be >= 1")
    return value


def _parse_bool(raw_value: str) -> bool:
    return raw_value.strip().lower() in {"1", "true", "yes", "on"}
