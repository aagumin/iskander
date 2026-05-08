from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from benchmarks.triton_movielens.repository import (  # noqa: E402
    DEFAULT_GRPC_PORT,
    DEFAULT_HTTP_PORT,
    DEFAULT_IMAGE,
    DEFAULT_INTER_OP_THREAD_COUNT,
    DEFAULT_INTRA_OP_THREAD_COUNT,
    DEFAULT_METRICS_PORT,
    DEFAULT_MODEL_NAME,
    DEFAULT_MODEL_PATH,
    TritonServerConfig,
    load_config,
    render_config_pbtxt,
    write_model_repository,
)


def test_load_config_uses_triton_defaults(tmp_path: Path) -> None:
    config = load_config({}, repo_root=tmp_path)

    assert config.image == DEFAULT_IMAGE
    assert config.model_name == DEFAULT_MODEL_NAME
    assert config.model_path == tmp_path / DEFAULT_MODEL_PATH
    assert config.model_repository == tmp_path / "benchmarks/triton_movielens/.generated/model_repository"
    assert config.http_port == DEFAULT_HTTP_PORT
    assert config.grpc_port == DEFAULT_GRPC_PORT
    assert config.metrics_port == DEFAULT_METRICS_PORT
    assert config.intra_op_thread_count == DEFAULT_INTRA_OP_THREAD_COUNT
    assert config.inter_op_thread_count == DEFAULT_INTER_OP_THREAD_COUNT
    assert config.parallel_execution is False
    assert config.memory_pattern is True


def test_load_config_rejects_non_positive_threads(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="TRITON_INTRA_OP_THREAD_COUNT must be >= 1"):
        load_config({"TRITON_INTRA_OP_THREAD_COUNT": "0"}, repo_root=tmp_path)


def test_render_config_pbtxt_matches_cpu_baseline(tmp_path: Path) -> None:
    config = load_config({}, repo_root=tmp_path)

    rendered = render_config_pbtxt(config)

    assert 'name: "movielens-two-tower"' in rendered
    assert 'backend: "onnxruntime"' in rendered
    assert "max_batch_size: 0" in rendered
    assert 'kind: KIND_CPU' in rendered
    assert 'key: "intra_op_thread_count"' in rendered
    assert 'string_value: "4"' in rendered
    assert 'key: "inter_op_thread_count"' in rendered
    assert 'string_value: "1"' in rendered
    assert 'key: "execution_mode"' in rendered
    assert 'key: "enable_mem_pattern"' in rendered
    assert 'name: "score"' in rendered
    assert 'dims: [ -1, 1 ]' in rendered
    assert 'name: "user_embedding"' in rendered
    assert 'dims: [ -1, 32 ]' in rendered


def test_write_model_repository_materializes_config_and_model(tmp_path: Path) -> None:
    source_model = tmp_path / "artifacts" / "two_tower.onnx"
    source_model.parent.mkdir(parents=True)
    source_model.write_bytes(b"fake-onnx")
    config = TritonServerConfig(
        image=DEFAULT_IMAGE,
        model_name=DEFAULT_MODEL_NAME,
        model_path=source_model,
        model_repository=tmp_path / "model_repository",
        container_name="triton-test",
        http_port=DEFAULT_HTTP_PORT,
        grpc_port=DEFAULT_GRPC_PORT,
        metrics_port=DEFAULT_METRICS_PORT,
        intra_op_thread_count=DEFAULT_INTRA_OP_THREAD_COUNT,
        inter_op_thread_count=DEFAULT_INTER_OP_THREAD_COUNT,
        parallel_execution=False,
        memory_pattern=True,
    )

    model_dir = write_model_repository(config)

    assert model_dir == tmp_path / "model_repository" / DEFAULT_MODEL_NAME
    assert (model_dir / "config.pbtxt").is_file()
    assert (model_dir / "1" / "model.onnx").read_bytes() == b"fake-onnx"
