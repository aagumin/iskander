from pathlib import Path
import sys

import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from benchmarks.mlserver_movielens.runtime import build_session_options  # noqa: E402


def test_build_session_options_matches_iskander_defaults() -> None:
    options = build_session_options({})

    assert options.intra_op_num_threads == 4
    assert options.inter_op_num_threads == 1
    assert options.execution_mode == ort.ExecutionMode.ORT_SEQUENTIAL
    assert options.graph_optimization_level == ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    assert options.enable_mem_pattern is True


def test_build_session_options_allows_overrides() -> None:
    options = build_session_options(
        {
            "intra_op_num_threads": 2,
            "inter_op_num_threads": 3,
            "parallel_execution": True,
            "memory_pattern": False,
            "optimization_level": "level1",
        }
    )

    assert options.intra_op_num_threads == 2
    assert options.inter_op_num_threads == 3
    assert options.execution_mode == ort.ExecutionMode.ORT_PARALLEL
    assert options.graph_optimization_level == ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    assert options.enable_mem_pattern is False
