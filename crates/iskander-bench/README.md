# Iskander Bench

`iskander-bench` is the repository's reference open-loop fixed-rate load generator for publishable benchmark runs described in [BENCHMARK.md](/Users/arsengumin/projects/iskander/BENCHMARK.md).

It supports:

- `--transport flight` for Arrow Flight `DoExchange` protocol-parity runs
- `--transport oip` for Open Inference Protocol v2 unary `ModelInfer` runs

The same OIP client can be pointed at:

- `iskander-server`
- `MLServer`
- `Triton`
- a future minimal Rust OIP + ORT baseline

## Iskander Flight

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

## Iskander OIP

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

## Other OIP Servers

Override `--endpoint`, `--sut-id`, and `--sut-name` to target other OIP-compatible servers.

Example for Triton:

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
