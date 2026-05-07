from pathlib import Path
import sys

import pyarrow as pa
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from benchmarks.locust_arrow_flight.support import (  # noqa: E402
    DEFAULT_BATCH_SIZE,
    DEFAULT_ENDPOINT,
    DEFAULT_MODEL_NAME,
    DEFAULT_SCENARIO,
    ScenarioConfig,
    build_record_batch,
    load_config,
)


def test_load_config_uses_movielens_defaults() -> None:
    config = load_config({})

    assert config == ScenarioConfig(
        endpoint=DEFAULT_ENDPOINT,
        model_name=DEFAULT_MODEL_NAME,
        scenario=DEFAULT_SCENARIO,
        batch_size=DEFAULT_BATCH_SIZE,
    )


def test_load_config_rejects_unknown_scenario() -> None:
    with pytest.raises(ValueError, match="Unsupported scenario"):
        load_config({"ISKANDER_SCENARIO": "unknown"})


def test_build_record_batch_for_movielens_repeats_known_pattern() -> None:
    batch = build_record_batch(
        ScenarioConfig(
            endpoint=DEFAULT_ENDPOINT,
            model_name=DEFAULT_MODEL_NAME,
            scenario="movielens_rerank",
            batch_size=5,
        )
    )

    assert batch.num_rows == 5
    assert batch.schema.names == ["user_id", "movie_id"]
    assert batch.schema.field("user_id").type == pa.int64()
    assert batch.schema.field("movie_id").type == pa.int64()
    assert batch.column(0).to_pylist() == [42, 100, 7, 305, 42]
    assert batch.column(1).to_pylist() == [10, 150, 42, 999, 10]
