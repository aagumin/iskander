from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import os

from mlserver.grpc import dataplane_pb2

DEFAULT_ENDPOINT = "127.0.0.1:8081"
DEFAULT_MODEL_NAME = "movielens-two-tower"
DEFAULT_BATCH_SIZE = 128


@dataclass(frozen=True)
class MlserverScenarioConfig:
    endpoint: str
    model_name: str
    batch_size: int


def load_config(env: Mapping[str, str] | None = None) -> MlserverScenarioConfig:
    values = os.environ if env is None else env
    batch_size = int(values.get("MLSERVER_BATCH_SIZE", str(DEFAULT_BATCH_SIZE)))
    if batch_size < 1:
        raise ValueError("MLSERVER_BATCH_SIZE must be >= 1")

    return MlserverScenarioConfig(
        endpoint=values.get("MLSERVER_GRPC_ENDPOINT", DEFAULT_ENDPOINT),
        model_name=values.get("MLSERVER_MODEL_NAME", DEFAULT_MODEL_NAME),
        batch_size=batch_size,
    )


def build_infer_request(config: MlserverScenarioConfig) -> dataplane_pb2.ModelInferRequest:
    user_ids = _cycle_int64([42, 100, 7, 305], config.batch_size)
    movie_ids = _cycle_int64([10, 150, 42, 999], config.batch_size)
    return dataplane_pb2.ModelInferRequest(
        model_name=config.model_name,
        inputs=[
            _infer_input("user_id", user_ids),
            _infer_input("movie_id", movie_ids),
        ],
    )


def _cycle_int64(values: list[int], batch_size: int) -> list[int]:
    return [values[index % len(values)] for index in range(batch_size)]


def _infer_input(name: str, values: list[int]) -> dataplane_pb2.ModelInferRequest.InferInputTensor:
    return dataplane_pb2.ModelInferRequest.InferInputTensor(
        name=name,
        datatype="INT64",
        shape=[len(values)],
        contents=dataplane_pb2.InferTensorContents(int64_contents=values),
    )

