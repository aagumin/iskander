from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import os

import pyarrow as pa

DEFAULT_ENDPOINT = "grpc://127.0.0.1:50051"
DEFAULT_MODEL_NAME = "movielens-two-tower"
DEFAULT_SCENARIO = "movielens_rerank"
DEFAULT_BATCH_SIZE = 128


@dataclass(frozen=True)
class ScenarioConfig:
    endpoint: str
    model_name: str
    scenario: str
    batch_size: int


def load_config(env: Mapping[str, str] | None = None) -> ScenarioConfig:
    values = os.environ if env is None else env
    scenario = values.get("ISKANDER_SCENARIO", DEFAULT_SCENARIO)
    if scenario not in SCENARIO_BUILDERS:
        supported = ", ".join(sorted(SCENARIO_BUILDERS))
        raise ValueError(f"Unsupported scenario {scenario!r}. Supported scenarios: {supported}")

    batch_size = int(values.get("ISKANDER_BATCH_SIZE", str(DEFAULT_BATCH_SIZE)))
    if batch_size < 1:
        raise ValueError("ISKANDER_BATCH_SIZE must be >= 1")

    endpoint = values.get("ISKANDER_FLIGHT_ENDPOINT", DEFAULT_ENDPOINT)
    model_name = values.get("ISKANDER_MODEL_NAME", DEFAULT_MODEL_NAME)
    return ScenarioConfig(
        endpoint=endpoint,
        model_name=model_name,
        scenario=scenario,
        batch_size=batch_size,
    )


def build_record_batch(config: ScenarioConfig) -> pa.RecordBatch:
    return SCENARIO_BUILDERS[config.scenario](config.batch_size)


def _cycle_int64(values: list[int], batch_size: int) -> pa.Array:
    data = [values[index % len(values)] for index in range(batch_size)]
    return pa.array(data, type=pa.int64())


def _cycle_float32(values: list[float], batch_size: int) -> pa.Array:
    data = [values[index % len(values)] for index in range(batch_size)]
    return pa.array(data, type=pa.float32())


def _movielens_rerank_batch(batch_size: int) -> pa.RecordBatch:
    return pa.record_batch(
        [
            _cycle_int64([42, 100, 7, 305], batch_size),
            _cycle_int64([10, 150, 42, 999], batch_size),
        ],
        names=["user_id", "movie_id"],
    )


def _tabular_scoring_batch(batch_size: int) -> pa.RecordBatch:
    entity_ids = pa.array(
        [f"entity-{index % 32:02d}" for index in range(batch_size)],
        type=pa.utf8(),
    )
    return pa.record_batch(
        [
            entity_ids,
            _cycle_float32([0.12, 0.87, 0.34, 0.65], batch_size),
            _cycle_float32([1.25, 0.54, 0.91, 0.18], batch_size),
        ],
        names=["entity_id", "feature_1", "feature_2"],
    )


def _batch_embeddings_batch(batch_size: int) -> pa.RecordBatch:
    ids = pa.array([f"doc-{index:05d}" for index in range(batch_size)], type=pa.utf8())
    texts = pa.array(
        [
            "Arrow Flight keeps inference payloads columnar."
            if index % 2 == 0
            else "Iskander validates schema contracts before backend execution."
            for index in range(batch_size)
        ],
        type=pa.utf8(),
    )
    return pa.record_batch([ids, texts], names=["id", "text"])


SCENARIO_BUILDERS = {
    "batch_embeddings": _batch_embeddings_batch,
    "movielens_rerank": _movielens_rerank_batch,
    "tabular_scoring": _tabular_scoring_batch,
}

