# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["numpy>=2", "onnx>=1.17", "pyarrow>=18"]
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
import onnx
import pyarrow as pa
import pyarrow.flight as flight


THREAD_LOCAL = threading.local()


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


def model_io_names(path: Path) -> tuple[str, str]:
    model = onnx.load(path)
    return model.graph.input[0].name, model.graph.output[0].name


def client(endpoint: str) -> flight.FlightClient:
    if not hasattr(THREAD_LOCAL, "flight_client"):
        THREAD_LOCAL.flight_client = flight.FlightClient(endpoint)
    return THREAD_LOCAL.flight_client


def make_features(batch_size: int, input_mode: str, seed: int) -> np.ndarray:
    if input_mode == "zeros":
        features = np.zeros((batch_size, 784), dtype=np.float32)
        features[:, 11:17] = 1.0
        return features
    if input_mode == "random":
        rng = np.random.default_rng(seed)
        return rng.standard_normal((batch_size, 784), dtype=np.float32)
    if input_mode == "ramp":
        return np.arange(batch_size * 784, dtype=np.float32).reshape(batch_size, 784) / 784.0
    raise ValueError(f"unsupported input_mode: {input_mode}")


def make_batch(input_name: str, batch_size: int, input_mode: str, seed: int) -> pa.RecordBatch:
    features = make_features(batch_size, input_mode, seed)
    flat = pa.array(features.reshape(-1), type=pa.float32())
    column = pa.FixedSizeListArray.from_arrays(flat, 784)
    return pa.RecordBatch.from_arrays([column], names=[input_name])


def infer_once(
    endpoint: str,
    model_name: str,
    input_name: str,
    batch_size: int,
    batches_per_stream: int,
    input_mode: str,
    seed: int,
) -> float:
    started = time.perf_counter()
    writer, reader = client(endpoint).do_exchange(flight.FlightDescriptor.for_path(model_name))
    batch = make_batch(input_name, batch_size, input_mode, seed)
    writer.begin(batch.schema)
    writer.write_batch(batch)
    for batch_index in range(1, batches_per_stream):
        writer.write_batch(make_batch(input_name, batch_size, input_mode, seed + batch_index))
    writer.done_writing()
    reader.read_all()
    return (time.perf_counter() - started) * 1000.0


def run(args: argparse.Namespace) -> dict[str, object]:
    input_name, output_name = model_io_names(Path(args.model_path))
    batches_per_stream = getattr(args, "batches_per_stream", 1)
    for _ in range(args.warmup):
        infer_once(
            args.endpoint,
            args.model_name,
            input_name,
            args.batch_size,
            batches_per_stream,
            args.input_mode,
            args.seed,
        )

    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        latencies = list(
            pool.map(
                lambda _: infer_once(
                    args.endpoint,
                    args.model_name,
                    input_name,
                    args.batch_size,
                    batches_per_stream,
                    args.input_mode,
                    args.seed,
                ),
                range(args.requests),
            )
        )
    total_s = time.perf_counter() - started
    summary = summarize(latencies, total_s, args.batch_size * batches_per_stream)
    return {
        "target": "arrow-flight",
        "endpoint": args.endpoint,
        "model_name": args.model_name,
        "input_name": input_name,
        "output_name": output_name,
        "batch_size": args.batch_size,
        "batches_per_stream": batches_per_stream,
        "concurrency": args.concurrency,
        "input_mode": args.input_mode,
        "seed": args.seed,
        "summary": summary,
        "latencies_ms": latencies if args.include_samples else [],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--endpoint", default="grpc://127.0.0.1:50051")
    parser.add_argument("--model-name", default="dynamic-mlp")
    parser.add_argument("--model-path", default="benchmarks/onnx-serving/models/dynamic-mlp.onnx")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--requests", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--batches-per-stream", type=int, default=1)
    parser.add_argument("--input-mode", choices=["zeros", "random", "ramp"], default="zeros")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--include-samples", action="store_true")
    parser.add_argument("--out", default="benchmarks/onnx-serving/results/arrow-flight.json")
    args = parser.parse_args()

    result = run(args)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2))
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
