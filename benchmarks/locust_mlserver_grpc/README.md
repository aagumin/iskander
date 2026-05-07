# Locust MLServer gRPC Benchmark

This benchmark sends the same MovieLens `user_id` / `movie_id` request pattern through MLServer's V2 gRPC inference API.

The bundled MLServer runtime uses `onnxruntime` with defaults aligned to the Iskander example config:

- `CPUExecutionProvider`
- `intra_op_num_threads = 4`
- `inter_op_num_threads = 1`
- `optimization_level = level3`
- `parallel_execution = false`
- `memory_pattern = true`

The server config keeps `"parallel_workers": 0` for the baseline comparison so requests do not pay MLServer's extra worker-pool IPC hop. If you want a throughput-oriented MLServer profile instead of a matched baseline, increase `parallel_workers` separately and compare that run on its own.

Start the MLServer gRPC service first:

```bash
uv run benchmarks/mlserver_movielens/run_mlserver.py
```

Then run Locust:

```bash
uv run benchmarks/locust_mlserver_grpc/run_locust.py --host 127.0.0.1:8081
```

Headless example:

```bash
MLSERVER_MODEL_NAME=movielens-two-tower \
MLSERVER_BATCH_SIZE=128 \
uv run benchmarks/locust_mlserver_grpc/run_locust.py \
  --host 127.0.0.1:8081 \
  --iskander-summary-json results/locust/mlserver-movielens-summary.json \
  --users 20 \
  --spawn-rate 5 \
  --run-time 1m \
  --headless
```

Configuration:

- `MLSERVER_MODEL_NAME`: V2 model name. Default: `movielens-two-tower`
- `MLSERVER_BATCH_SIZE`: rows per request. Default: `128`
- `MLSERVER_GRPC_ENDPOINT`: fallback endpoint when `--host` is omitted. Default: `127.0.0.1:8081`
- `ISKANDER_SUMMARY_JSON`: optional path for the high-resolution JSON summary

As with the Arrow Flight benchmark, Locust's built-in console tables round to whole milliseconds. This harness also prints a high-resolution summary in microseconds with `req/s`, `rows/s`, and request/response `MiB/s`.
