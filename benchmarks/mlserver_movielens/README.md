# MLServer MovieLens Benchmark Server

This launcher starts the matched-baseline MLServer node for the shared `movielens-two-tower` ONNX artifact.

Matched-baseline runtime shape:

- `parallel_workers = 0`
- `CPUExecutionProvider`
- `intra_op_num_threads = 4`
- `inter_op_num_threads = 1`
- `optimization_level = level3`
- `parallel_execution = false`
- `memory_pattern = true`

Start the server:

```bash
uv run benchmarks/mlserver_movielens/run_mlserver.py
```

The default benchmark transport is OIP v2 gRPC on `127.0.0.1:8081`.

After the server is up, run the shared Rust benchmark harness:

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

Useful files:

- [model-settings.json](/Users/arsengumin/projects/iskander/benchmarks/mlserver_movielens/model-settings.json)
- [settings.json](/Users/arsengumin/projects/iskander/benchmarks/mlserver_movielens/settings.json)
- [runtime.py](/Users/arsengumin/projects/iskander/benchmarks/mlserver_movielens/runtime.py)
