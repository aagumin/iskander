# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["numpy>=2", "tritonclient[grpc]>=2.51"]
# ///

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import tritonclient.grpc as grpcclient

sys.path.insert(0, str(Path(__file__).parent))
from bench_triton_complex_io import OUTPUT_NAMES, make_infer_inputs, summarize


THREAD_LOCAL = threading.local()


def client(endpoint: str) -> grpcclient.InferenceServerClient:
    if not hasattr(THREAD_LOCAL, "mlserver_client"):
        THREAD_LOCAL.mlserver_client = grpcclient.InferenceServerClient(url=endpoint)
    return THREAD_LOCAL.mlserver_client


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
        "target": "mlserver-grpc",
        "endpoint": args.endpoint,
        "model_name": args.model_name,
        "model_path": args.model_path,
        "input_name": "dense_features,token_ids,token_mask,context",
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
    parser.add_argument("--endpoint", default="127.0.0.1:8081")
    parser.add_argument("--model-name", default="complex-io")
    parser.add_argument("--model-path", default="benchmarks/onnx-serving/models/complex-io.onnx")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--requests", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--input-mode", choices=["zeros", "random", "ramp"], default="zeros")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--include-samples", action="store_true")
    parser.add_argument("--out", default="benchmarks/onnx-serving/results/mlserver-grpc-complex-io.json")
    args = parser.parse_args()

    result = run(args)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2))
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
