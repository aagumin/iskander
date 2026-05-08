# Benchmark Launch Guide

This directory contains the benchmark baselines and load generators used by [BENCHMARK.md](/Users/arsengumin/projects/iskander/BENCHMARK.md).

Use this file as the entry point when you need the exact server-start and publishable load-test commands.

## Iskander Server Baseline

Start the matched-baseline Iskander node:

```bash
cargo run --release -p iskander-server --features onnx -- \
  --config benchmarks/iskander_movielens.toml
```

Use the Rust open-loop harness:

- [crates/iskander-bench/README.md](/Users/arsengumin/projects/iskander/crates/iskander-bench/README.md)

Current canonical Iskander commands:

Arrow Flight:

```bash
cargo run --release -p iskander-bench -- \
  --transport flight \
  --endpoint grpc://127.0.0.1:50051 \
  --model-name movielens-two-tower \
  --batch-size 128 \
  --connections 32 \
  --offered-rate-rps 3000 \
  --warmup-seconds 30 \
  --measure-seconds 90 \
  --summary-json results/benchmarks/2026-05-08-matched-baseline/iskander-flight.json \
  --benchmark-runs-csv results/benchmarks/2026-05-08-matched-baseline/runs.csv \
  --benchmark-report-id 2026-05-08-matched-baseline \
  --benchmark-layer matched-baseline \
  --benchmark-phase rate-sweep \
  --benchmark-repeat-index 1
```

gRPC / OIP v2:

```bash
cargo run --release -p iskander-bench -- \
  --transport oip \
  --endpoint 127.0.0.1:50051 \
  --model-name movielens-two-tower \
  --batch-size 128 \
  --connections 32 \
  --offered-rate-rps 3000 \
  --warmup-seconds 30 \
  --measure-seconds 90 \
  --summary-json results/benchmarks/2026-05-08-matched-baseline/iskander-oip.json \
  --benchmark-runs-csv results/benchmarks/2026-05-08-matched-baseline/runs.csv \
  --benchmark-report-id 2026-05-08-matched-baseline \
  --benchmark-layer matched-baseline \
  --benchmark-phase rate-sweep \
  --benchmark-repeat-index 1
```

## MLServer Baseline

Start the matched-baseline MLServer node:

```bash
uv run benchmarks/mlserver_movielens/run_mlserver.py
```

Then run the same open-loop harness against MLServer's OIP gRPC endpoint:

```bash
cargo run --release -p iskander-bench -- \
  --transport oip \
  --endpoint 127.0.0.1:8081 \
  --model-name movielens-two-tower \
  --batch-size 128 \
  --connections 32 \
  --offered-rate-rps 3000 \
  --warmup-seconds 30 \
  --measure-seconds 90 \
  --sut-id mlserver-ort \
  --sut-name "MLServer ORT" \
  --summary-json results/benchmarks/2026-05-08-matched-baseline/mlserver-oip.json \
  --benchmark-runs-csv results/benchmarks/2026-05-08-matched-baseline/runs.csv \
  --benchmark-report-id 2026-05-08-matched-baseline \
  --benchmark-layer matched-baseline \
  --benchmark-phase rate-sweep \
  --benchmark-repeat-index 1
```

## Triton Baseline

Start the matched-baseline Triton node:

```bash
uv run benchmarks/triton_movielens/run_triton.py
```

Then run the same open-loop harness against Triton's OIP gRPC endpoint:

```bash
cargo run --release -p iskander-bench -- \
  --transport oip \
  --endpoint 127.0.0.1:8001 \
  --model-name movielens-two-tower \
  --batch-size 128 \
  --connections 32 \
  --offered-rate-rps 3000 \
  --warmup-seconds 30 \
  --measure-seconds 90 \
  --sut-id triton-ort \
  --sut-name "Triton ORT" \
  --summary-json results/benchmarks/2026-05-08-matched-baseline/triton-oip.json \
  --benchmark-runs-csv results/benchmarks/2026-05-08-matched-baseline/runs.csv \
  --benchmark-report-id 2026-05-08-matched-baseline \
  --benchmark-layer matched-baseline \
  --benchmark-phase rate-sweep \
  --benchmark-repeat-index 1
```

## Notes

- The repository's publishable open-loop harness is `cargo run -p iskander-bench -- ...`.
- Keep `batch_size`, model artifact, ORT settings, and CPU budget aligned across all baselines.
