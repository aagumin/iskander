# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["pytest>=8"]
# ///

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import pytest


SCRIPT_DIR = Path(__file__).parent


def load_script(name: str):
    path = SCRIPT_DIR / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_local_all_profile_expands_expected_matrix() -> None:
    run_profiles = load_script("run_profiles")

    cases = run_profiles.expand_profile("local-all")

    assert (1, 1) in cases
    assert (16, 8) in cases
    assert (64, 16) in cases
    assert len(cases) == 20


def test_compare_rows_adds_server_speedups_for_matching_pair() -> None:
    compare_results = load_script("compare_results")
    rows = [
        {
            "target": "arrow-flight",
            "batch_size": 16,
            "concurrency": 8,
            "summary": {"request_rps": 1000.0, "mean_ms": 2.0, "p95_ms": 3.0},
        },
        {
            "target": "triton-grpc",
            "batch_size": 16,
            "concurrency": 8,
            "summary": {"request_rps": 2500.0, "mean_ms": 1.0, "p95_ms": 1.5},
        },
        {
            "target": "mlserver-grpc",
            "batch_size": 16,
            "concurrency": 8,
            "summary": {"request_rps": 1500.0, "mean_ms": 1.25, "p95_ms": 2.0},
        },
    ]

    comparisons = compare_results.paired_comparisons(rows)

    assert comparisons == [
        {
            "batch_size": 16,
            "concurrency": 8,
            "target": "mlserver-grpc",
            "rps_vs_arrow": 1.5,
            "mean_latency_vs_arrow": 1.6,
            "p95_latency_vs_arrow": 1.5,
        },
        {
            "batch_size": 16,
            "concurrency": 8,
            "target": "triton-grpc",
            "rps_vs_arrow": 2.5,
            "mean_latency_vs_arrow": 2.0,
            "p95_latency_vs_arrow": 2.0,
        },
    ]


def test_run_target_passes_seed_and_input_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    run_profiles = load_script("run_profiles")
    captured = {}

    class FakeModule:
        @staticmethod
        def run(args):
            captured["input_mode"] = args.input_mode
            captured["seed"] = args.seed
            return {
                "target": "arrow-flight",
                "batch_size": args.batch_size,
                "concurrency": args.concurrency,
                "summary": {},
            }

    monkeypatch.setattr(run_profiles, "load_script", lambda _name: FakeModule)

    result = run_profiles.run_target(
        "arrow-flight",
        16,
        4,
        1,
        argparse.Namespace(
            arrow_endpoint="grpc://127.0.0.1:50051",
            triton_endpoint="127.0.0.1:8001",
            mlserver_endpoint="127.0.0.1:8081",
            workload="dynamic-mlp",
            arrow_model_name=None,
            triton_model_name=None,
            mlserver_model_name=None,
            model_path=None,
            requests=10,
            warmup=2,
            include_samples=False,
            profile="smoke",
            input_mode="random",
            seed=1234,
        ),
    )

    assert result["profile"] == "smoke"
    assert result["repeat"] == 1
    assert captured == {"input_mode": "random", "seed": 1234}


def test_target_names_accepts_mlserver() -> None:
    run_profiles = load_script("run_profiles")

    assert run_profiles.target_names("arrow-flight,triton-grpc,mlserver-grpc") == [
        "arrow-flight",
        "triton-grpc",
        "mlserver-grpc",
    ]


def test_complex_io_workload_selects_complex_benchmark_scripts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_profiles = load_script("run_profiles")
    loaded_scripts = []

    class FakeModule:
        @staticmethod
        def run(args):
            return {
                "target": "fake",
                "model_name": args.model_name,
                "model_path": args.model_path,
                "batch_size": args.batch_size,
                "concurrency": args.concurrency,
                "summary": {},
            }

    def fake_load_script(name: str):
        loaded_scripts.append(name)
        return FakeModule

    monkeypatch.setattr(run_profiles, "load_script", fake_load_script)
    args = argparse.Namespace(
        workload="complex-io",
        arrow_endpoint="grpc://127.0.0.1:50051",
        triton_endpoint="127.0.0.1:8001",
        mlserver_endpoint="127.0.0.1:8081",
        arrow_model_name=None,
        triton_model_name=None,
        mlserver_model_name=None,
        model_path=None,
        requests=10,
        warmup=2,
        include_samples=False,
        profile="smoke",
        input_mode="random",
        seed=1234,
    )

    arrow = run_profiles.run_target("arrow-flight", 16, 4, 1, args)
    triton = run_profiles.run_target("triton-grpc", 16, 4, 1, args)
    mlserver = run_profiles.run_target("mlserver-grpc", 16, 4, 1, args)

    assert loaded_scripts == [
        "bench_arrow_complex_io",
        "bench_triton_complex_io",
        "bench_mlserver_complex_io",
    ]
    assert arrow["model_name"] == "complex-io"
    assert triton["model_name"] == "complex_io"
    assert mlserver["model_name"] == "complex-io"
    assert arrow["model_path"] == "benchmarks/onnx-serving/models/complex-io.onnx"


def test_server_profile_summary_groups_inference_events(tmp_path: Path) -> None:
    summarize_server_profile = load_script("summarize_server_profile")
    path = tmp_path / "profile.jsonl"
    path.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "event": "inference",
                        "model_name": "dynamic-mlp",
                        "batch_rows": 16,
                        "validation_duration_us": 1_000,
                        "inference_duration_us": 4_000,
                    }
                ),
                json.dumps(
                    {
                        "event": "inference",
                        "model_name": "dynamic-mlp",
                        "batch_rows": 16,
                        "validation_duration_us": 3_000,
                        "inference_duration_us": 8_000,
                    }
                ),
            ]
        )
        + "\n"
    )

    summary = summarize_server_profile.summarize(path)

    assert summary == [
        {
            "model_name": "dynamic-mlp",
            "events": 2,
            "rows": 32,
            "validation_p50_ms": 1.0,
            "validation_p95_ms": 3.0,
            "inference_p50_ms": 4.0,
            "inference_p95_ms": 8.0,
        }
    ]


def test_server_profile_summary_skips_malformed_trailing_line(tmp_path: Path) -> None:
    summarize_server_profile = load_script("summarize_server_profile")
    path = tmp_path / "profile.jsonl"
    path.write_text(
        json.dumps(
            {
                "event": "inference",
                "model_name": "dynamic-mlp",
                "batch_rows": 1,
                "validation_duration_us": 0,
                "inference_duration_us": 1_000,
            }
        )
        + "\n"
        + '{"event":"inference","timestamp_unix_ms":123,"'
    )

    summary = summarize_server_profile.summarize(path)

    assert summary[0]["events"] == 1
    assert summary[0]["rows"] == 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
