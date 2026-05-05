# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["numpy>=2", "onnx>=1.17", "pyarrow>=18", "tritonclient[grpc]>=2.51"]
# ///

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any


SCRIPT_DIR = Path(__file__).parent
DEFAULT_MODEL_PATH = "benchmarks/onnx-serving/models/dynamic-mlp.onnx"

WORKLOADS: dict[str, dict[str, str]] = {
    "dynamic-mlp": {
        "model_path": "benchmarks/onnx-serving/models/dynamic-mlp.onnx",
        "arrow_model_name": "dynamic-mlp",
        "triton_model_name": "dynamic_mlp",
        "mlserver_model_name": "dynamic-mlp",
        "arrow_script": "bench_arrow_flight",
        "triton_script": "bench_triton_grpc",
        "mlserver_script": "bench_mlserver_grpc",
    },
    "complex-io": {
        "model_path": "benchmarks/onnx-serving/models/complex-io.onnx",
        "arrow_model_name": "complex-io",
        "triton_model_name": "complex_io",
        "mlserver_model_name": "complex-io",
        "arrow_script": "bench_arrow_complex_io",
        "triton_script": "bench_triton_complex_io",
        "mlserver_script": "bench_mlserver_complex_io",
    },
}

PROFILES: dict[str, list[tuple[int, int]]] = {
    "smoke": [(1, 1), (16, 1)],
    "latency": [(1, 1), (1, 4), (1, 8), (1, 16)],
    "batch-sweep": [(1, 8), (8, 8), (16, 8), (64, 8), (128, 8)],
    "concurrency-sweep": [(16, 1), (16, 4), (16, 8), (16, 16)],
    "throughput": [(16, 8), (64, 8), (128, 8), (64, 16), (128, 16)],
    "local-all": [(batch, conc) for batch in [1, 8, 16, 64, 128] for conc in [1, 4, 8, 16]],
}


def load_script(name: str):
    path = SCRIPT_DIR / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    if spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    spec.loader.exec_module(module)
    return module


def expand_profile(profile: str) -> list[tuple[int, int]]:
    try:
        return list(PROFILES[profile])
    except KeyError as err:
        choices = ", ".join(sorted(PROFILES))
        raise ValueError(f"unknown profile {profile!r}; choices: {choices}") from err


def parse_csv_ints(value: str) -> list[int]:
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def target_names(value: str) -> list[str]:
    targets = [item.strip() for item in value.split(",") if item.strip()]
    valid = {"arrow-flight", "triton-grpc", "mlserver-grpc"}
    unknown = sorted(set(targets) - valid)
    if unknown:
        raise argparse.ArgumentTypeError(f"unknown target(s): {', '.join(unknown)}")
    return targets


def matrix_cases(args: argparse.Namespace) -> list[tuple[int, int]]:
    if args.batch_sizes or args.concurrencies:
        batches = parse_csv_ints(args.batch_sizes) if args.batch_sizes else [16]
        concurrencies = parse_csv_ints(args.concurrencies) if args.concurrencies else [8]
        return [(batch, conc) for batch in batches for conc in concurrencies]
    return expand_profile(args.profile)


def default_requests(profile: str) -> int:
    return 5 if profile == "smoke" else 500


def default_warmup(profile: str) -> int:
    return 1 if profile == "smoke" else 50


def run_target(
    target: str,
    batch_size: int,
    concurrency: int,
    repeat: int,
    args: argparse.Namespace,
) -> dict[str, Any]:
    workload = WORKLOADS[args.workload]
    if target == "arrow-flight":
        module = load_script(workload["arrow_script"])
        endpoint = args.arrow_endpoint
        model_name = args.arrow_model_name or workload["arrow_model_name"]
    elif target == "triton-grpc":
        module = load_script(workload["triton_script"])
        endpoint = args.triton_endpoint
        model_name = args.triton_model_name or workload["triton_model_name"]
    elif target == "mlserver-grpc":
        module = load_script(workload["mlserver_script"])
        endpoint = args.mlserver_endpoint
        model_name = args.mlserver_model_name or workload["mlserver_model_name"]
    else:
        raise ValueError(f"unsupported target: {target}")

    model_path = args.model_path or workload["model_path"]
    run_args = SimpleNamespace(
        endpoint=endpoint,
        model_name=model_name,
        model_path=model_path,
        batch_size=batch_size,
        requests=args.requests,
        warmup=args.warmup,
        concurrency=concurrency,
        include_samples=args.include_samples,
        input_mode=args.input_mode,
        seed=args.seed,
    )
    result = module.run(run_args)
    result["profile"] = args.profile
    result["repeat"] = repeat
    return result


def result_path(output_dir: Path, profile: str, target: str, batch: int, concurrency: int, repeat: int) -> Path:
    filename = f"{profile}_{target}_b{batch}_c{concurrency}_r{repeat}.json"
    return output_dir / filename


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2))


def run_matrix(args: argparse.Namespace) -> dict[str, Any]:
    targets = target_names(args.targets)
    cases = matrix_cases(args)
    output_dir = Path(args.output_dir)
    results: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []

    for repeat in range(1, args.repeats + 1):
        for batch_size, concurrency in cases:
            for target in targets:
                path = result_path(output_dir, args.profile, target, batch_size, concurrency, repeat)
                print(f"running target={target} batch={batch_size} concurrency={concurrency} repeat={repeat}")
                try:
                    result = run_target(target, batch_size, concurrency, repeat, args)
                    write_json(path, result)
                    results.append(result)
                except Exception as err:
                    error = {
                        "target": target,
                        "batch_size": batch_size,
                        "concurrency": concurrency,
                        "repeat": repeat,
                        "error": str(err),
                    }
                    errors.append(error)
                    write_json(path.with_suffix(".error.json"), error)
                    if not args.continue_on_error:
                        raise

    summary = {
        "profile": args.profile,
        "targets": targets,
        "requests": args.requests,
        "warmup": args.warmup,
        "repeats": args.repeats,
        "cases": [{"batch_size": batch, "concurrency": conc} for batch, conc in cases],
        "results": results,
        "errors": errors,
    }
    write_json(output_dir / f"{args.profile}_summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", choices=sorted(PROFILES), default="local-all")
    parser.add_argument("--workload", choices=sorted(WORKLOADS), default="dynamic-mlp")
    parser.add_argument("--targets", default="arrow-flight,triton-grpc")
    parser.add_argument("--batch-sizes", help="Comma-separated override, for example: 1,8,16,64")
    parser.add_argument("--concurrencies", help="Comma-separated override, for example: 1,4,8,16")
    parser.add_argument("--requests", type=int)
    parser.add_argument("--warmup", type=int)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--arrow-endpoint", default="grpc://127.0.0.1:50051")
    parser.add_argument("--triton-endpoint", default="127.0.0.1:8001")
    parser.add_argument("--mlserver-endpoint", default="127.0.0.1:8081")
    parser.add_argument("--arrow-model-name")
    parser.add_argument("--triton-model-name")
    parser.add_argument("--mlserver-model-name")
    parser.add_argument("--model-path")
    parser.add_argument("--output-dir", default="benchmarks/onnx-serving/results/matrix")
    parser.add_argument("--input-mode", choices=["zeros", "random", "ramp"], default="zeros")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--include-samples", action="store_true")
    parser.add_argument("--continue-on-error", action="store_true")
    args = parser.parse_args()

    args.requests = args.requests if args.requests is not None else default_requests(args.profile)
    args.warmup = args.warmup if args.warmup is not None else default_warmup(args.profile)

    summary = run_matrix(args)
    result_files = [
        str(result_path(Path(args.output_dir), args.profile, row["target"], row["batch_size"], row["concurrency"], row["repeat"]))
        for row in summary["results"]
    ]
    print(json.dumps({"results": len(summary["results"]), "errors": len(summary["errors"])}, indent=2))
    if result_files:
        compare_results = load_script("compare_results")
        compare_results.print_results(summary["results"])


if __name__ == "__main__":
    main()
