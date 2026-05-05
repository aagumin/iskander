# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["numpy>=2", "tritonclient[grpc]>=2.51"]
# ///

from __future__ import annotations

import argparse
import json
import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import tritonclient.grpc as grpcclient


THREAD_LOCAL = threading.local()

INPUT_NAMES = ["dense_features", "token_ids", "token_mask", "context"]
OUTPUT_NAMES = ["scores", "embedding"]


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, int(round((pct / 100.0) * (len(ordered) - 1))))
    return ordered[index]


def summarize(latencies_ms: list[float], total_s: float, batch_size: int) -> dict[str, float]:
    requests = len(latencies_ms)
    return {
        "requests": requests,
        "items": requests * batch_size,
        "duration_s": total_s,
        "request_rps": requests / total_s if total_s else 0.0,
        "item_throughput_per_s": (requests * batch_size) / total_s if total_s else 0.0,
        "mean_ms": statistics.fmean(latencies_ms) if latencies_ms else 0.0,
        "p50_ms": percentile(latencies_ms, 50),
        "p90_ms": percentile(latencies_ms, 90),
        "p95_ms": percentile(latencies_ms, 95),
        "p99_ms": percentile(latencies_ms, 99),
        "min_ms": min(latencies_ms) if latencies_ms else 0.0,
        "max_ms": max(latencies_ms) if latencies_ms else 0.0,
    }


def client(endpoint: str) -> grpcclient.InferenceServerClient:
    if not hasattr(THREAD_LOCAL, "triton_client"):
        THREAD_LOCAL.triton_client = grpcclient.InferenceServerClient(url=endpoint)
    return THREAD_LOCAL.triton_client


def make_inputs(batch_size: int, input_mode: str, seed: int) -> dict[str, np.ndarray]:
    if input_mode == "zeros":
        dense = np.zeros((batch_size, 64), dtype=np.float32)
        dense[:, 3:9] = 1.0
        context = np.zeros((batch_size, 4, 8), dtype=np.float32)
        context[:, 0, :] = 0.25
    elif input_mode == "random":
        rng = np.random.default_rng(seed)
        dense = rng.standard_normal((batch_size, 64), dtype=np.float32)
        context = rng.standard_normal((batch_size, 4, 8), dtype=np.float32)
    elif input_mode == "ramp":
        dense = np.arange(batch_size * 64, dtype=np.float32).reshape(batch_size, 64) / 64.0
        context = np.arange(batch_size * 32, dtype=np.float32).reshape(batch_size, 4, 8) / 32.0
    else:
        raise ValueError(f"unsupported input_mode: {input_mode}")

    row_offsets = np.arange(batch_size, dtype=np.int64).reshape(batch_size, 1)
    token_positions = np.arange(32, dtype=np.int64).reshape(1, 32)
    token_ids = ((row_offsets + token_positions + seed) % 30_000).astype(np.int64)
    token_mask = (token_positions < 24).astype(np.int64).repeat(batch_size, axis=0)
    return {
        "dense_features": dense,
        "token_ids": token_ids,
        "token_mask": token_mask,
        "context": context,
    }


def make_infer_inputs(batch_size: int, input_mode: str, seed: int) -> list[grpcclient.InferInput]:
    arrays = make_inputs(batch_size, input_mode, seed)
    specs = [
        ("dense_features", arrays["dense_features"], "FP32"),
        ("token_ids", arrays["token_ids"], "INT64"),
        ("token_mask", arrays["token_mask"], "INT64"),
        ("context", arrays["context"], "FP32"),
    ]
    inputs = []
    for name, values, dtype in specs:
        tensor = grpcclient.InferInput(name, values.shape, dtype)
        tensor.set_data_from_numpy(values)
        inputs.append(tensor)
    return inputs


def infer_once(
    endpoint: str,
    model_name: str,
    batch_size: int,
    input_mode: str,
    seed: int,
) -> float:
    inputs = make_infer_inputs(batch_size, input_mode, seed)
    outputs = [grpcclient.InferRequestedOutput(name) for name in OUTPUT_NAMES]
    started = time.perf_counter()
    client(endpoint).infer(model_name=model_name, inputs=inputs, outputs=outputs)
    return (time.perf_counter() - started) * 1000.0


def run(args: argparse.Namespace) -> dict[str, object]:
    for _ in range(args.warmup):
        infer_once(args.endpoint, args.model_name, args.batch_size, args.input_mode, args.seed)

    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        latencies = list(
            pool.map(
                lambda _: infer_once(
                    args.endpoint,
                    args.model_name,
                    args.batch_size,
                    args.input_mode,
                    args.seed,
                ),
                range(args.requests),
            )
        )
    total_s = time.perf_counter() - started
    summary = summarize(latencies, total_s, args.batch_size)
    return {
        "target": "triton-grpc",
        "endpoint": args.endpoint,
        "model_name": args.model_name,
        "model_path": args.model_path,
        "input_name": ",".join(INPUT_NAMES),
        "output_name": ",".join(OUTPUT_NAMES),
        "batch_size": args.batch_size,
        "concurrency": args.concurrency,
        "input_mode": args.input_mode,
        "seed": args.seed,
        "summary": summary,
        "latencies_ms": latencies if args.include_samples else [],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--endpoint", default="127.0.0.1:8001")
    parser.add_argument("--model-name", default="complex_io")
    parser.add_argument("--model-path", default="benchmarks/onnx-serving/models/complex-io.onnx")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--requests", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--input-mode", choices=["zeros", "random", "ramp"], default="zeros")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--include-samples", action="store_true")
    parser.add_argument("--out", default="benchmarks/onnx-serving/results/triton-grpc-complex-io.json")
    args = parser.parse_args()

    result = run(args)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2))
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
