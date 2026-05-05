# Server Profiling

Iskander has two profiling layers:

1. Server-side JSONL phase profiling for request-level timings.
2. External CPU sampling with tools such as `samply`, macOS `sample`, or Linux `perf`.

## JSONL Phase Profiler

Start the server with:

```bash
cargo run --release -p iskander-server --features onnx -- \
  --config benchmarks/onnx-serving/iskander-config.toml \
  --profile-jsonl benchmarks/onnx-serving/results/server-profile.jsonl \
  --profile-flush-every 100
```

The profiler writes one JSON object per inference request. Fields include:

- `event`
- `timestamp_unix_ms`
- `request_id`
- `model_name`
- `backend_name`
- `batch_rows`
- `batch_columns`
- `estimated_batch_bytes`
- `validation_duration_ms`
- `validation_duration_us`
- `inference_duration_ms`
- `inference_duration_us`
- `outcome`
- `error_kind` for failures

Summarize the file:

```bash
uv run benchmarks/onnx-serving/scripts/summarize_server_profile.py \
  benchmarks/onnx-serving/results/server-profile.jsonl
```

This profiler is intentionally simple and always off by default. It adds lock contention and buffered file writes on the request path, so use it to find phase-level bottlenecks, then disable it for clean throughput measurements. `--profile-flush-every` controls how often buffered JSONL records are flushed; keep it at `1` when debugging crashes and raise it during benchmark profiling to reduce per-request I/O overhead.

## CPU Sampling

Use release builds for CPU profiling:

```bash
cargo build --release -p iskander-server --features onnx
```

macOS:

```bash
samply record ./target/release/iskander-server \
  --config benchmarks/onnx-serving/iskander-config.toml

sample "$(pgrep -n iskander-server)" 30 -file /tmp/iskander-server.sample.txt
```

Linux:

```bash
perf record -F 997 -g -- ./target/release/iskander-server \
  --config benchmarks/onnx-serving/iskander-config.toml
perf report
```

## Reading Results

Use client benchmark latency as the end-to-end number. Use JSONL timings to split the server work into validation and backend inference. Use CPU samples to inspect where the backend phase spends CPU, for example Arrow Flight decoding, Arrow array conversion, ONNX Runtime calls, output materialization, allocator overhead, or logging/profiling overhead.

Do not compare profiled and unprofiled throughput directly. JSONL profiling is a measurement tool, not a production telemetry path.

## Benchmark Snapshot

The benchmark harness in `benchmarks/onnx-serving` compares Iskander over Arrow Flight with Triton over gRPC using the same generated dynamic ONNX MLP:

```text
features: float32[batch, 784] -> scores: float32[batch, 10]
```

Recent local run:

```bash
uv run benchmarks/onnx-serving/scripts/run_profiles.py \
  --batch-sizes 1,8,16,32,64,128 \
  --concurrencies 8 \
  --requests 1000 --warmup 100 --repeats 1 \
  --input-mode random --seed 42
```

Summary:

| batch | Arrow items/s | Triton items/s | Arrow mean ms | Triton mean ms | Arrow p95 ms | Triton p95 ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 4,177 | 9,681 | 1.826 | 0.761 | 5.827 | 1.106 |
| 8 | 50,524 | 67,192 | 1.190 | 0.805 | 1.701 | 1.088 |
| 16 | 99,035 | 103,581 | 1.213 | 1.094 | 1.768 | 1.516 |
| 32 | 201,769 | 110,409 | 1.193 | 2.151 | 1.728 | 3.715 |
| 64 | 408,264 | 144,723 | 1.198 | 3.316 | 1.639 | 5.499 |
| 128 | 734,733 | 150,197 | 1.365 | 6.343 | 1.586 | 9.726 |

Interpret these as workload-specific evidence. Triton is stronger for very small batches in this run. Iskander wins at larger batches because the workload is Arrow-native, dense, CPU-bound, and the benchmark includes client/server serialization cost.

The `complex-io` workload stresses multiple inputs and outputs:

```text
inputs:
  dense_features: float32[batch, 64]
  token_ids: int64[batch, 32]
  token_mask: int64[batch, 32]
  context: float32[batch, 4, 8]

outputs:
  scores: float32[batch, 16]
  embedding: float32[batch, 32]
```

Recent local run:

```bash
uv run benchmarks/onnx-serving/scripts/run_profiles.py \
  --workload complex-io \
  --batch-sizes 1,8,16,32,64,128 \
  --concurrencies 8 \
  --requests 1000 --warmup 100 --repeats 1 \
  --input-mode random --seed 42
```

| batch | Arrow items/s | Triton items/s | Arrow mean ms | Triton mean ms | Arrow p95 ms | Triton p95 ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 4,416 | 8,629 | 1.726 | 0.820 | 2.504 | 1.262 |
| 8 | 33,733 | 60,055 | 1.819 | 0.834 | 2.578 | 1.301 |
| 16 | 61,354 | 98,125 | 2.013 | 0.811 | 2.795 | 1.187 |
| 32 | 122,327 | 188,867 | 2.023 | 0.867 | 2.763 | 1.182 |
| 64 | 229,764 | 298,499 | 2.154 | 1.283 | 3.055 | 1.846 |
| 128 | 446,076 | 365,174 | 2.217 | 2.376 | 3.078 | 3.731 |

On this workload Triton is faster through batch 64; Iskander wins at batch 128. This is useful evidence that the crossover point depends on input/output structure, not only total payload size.
