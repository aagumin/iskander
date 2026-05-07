from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from benchmarks.locust_mlserver_grpc.support import (  # noqa: E402
    DEFAULT_BATCH_SIZE,
    DEFAULT_ENDPOINT,
    DEFAULT_MODEL_NAME,
    MlserverScenarioConfig,
    build_infer_request,
    load_config,
)


def test_load_config_uses_mlserver_defaults() -> None:
    config = load_config({})

    assert config == MlserverScenarioConfig(
        endpoint=DEFAULT_ENDPOINT,
        model_name=DEFAULT_MODEL_NAME,
        batch_size=DEFAULT_BATCH_SIZE,
    )


def test_load_config_rejects_non_positive_batch_size() -> None:
    with pytest.raises(ValueError, match="MLSERVER_BATCH_SIZE must be >= 1"):
        load_config({"MLSERVER_BATCH_SIZE": "0"})


def test_build_infer_request_uses_movielens_inputs_and_batch_size() -> None:
    request = build_infer_request(
        MlserverScenarioConfig(
            endpoint=DEFAULT_ENDPOINT,
            model_name=DEFAULT_MODEL_NAME,
            batch_size=5,
        )
    )

    assert request.model_name == DEFAULT_MODEL_NAME
    assert len(request.inputs) == 2
    assert request.inputs[0].name == "user_id"
    assert request.inputs[0].datatype == "INT64"
    assert list(request.inputs[0].shape) == [5]
    assert list(request.inputs[0].contents.int64_contents) == [42, 100, 7, 305, 42]
    assert request.inputs[1].name == "movie_id"
    assert list(request.inputs[1].shape) == [5]
    assert list(request.inputs[1].contents.int64_contents) == [10, 150, 42, 999, 10]
