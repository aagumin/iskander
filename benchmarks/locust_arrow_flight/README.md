# Locust Arrow Flight Benchmark

This harness sends Arrow `RecordBatch` requests to Iskander over Arrow Flight and reports them to Locust as `arrow-flight` requests.

Locust's built-in console tables report response times in whole milliseconds, so sub-millisecond Arrow Flight requests often appear as `0` in `Avg` / `Min` / `Med`. This harness adds its own high-resolution end-of-run summary in microseconds.

Run the server first. The default benchmark target matches the quickstart model:

```bash
uv run devmodels/movielens_two_tower/train_two_tower.py
cargo run --release -p iskander-server --features onnx -- \
  --config examples/movielens-two-tower/config.toml
```

Start Locust:

```bash
uv run benchmarks/locust_arrow_flight/run_locust.py --host grpc://127.0.0.1:50051
```

Headless example:

```bash
ISKANDER_MODEL_NAME=movielens-two-tower \
ISKANDER_SCENARIO=movielens_rerank \
ISKANDER_BATCH_SIZE=128 \
uv run benchmarks/locust_arrow_flight/run_locust.py \
  --host grpc://127.0.0.1:50051 \
  --iskander-summary-json results/locust/movielens-summary.json \
  --users 20 \
  --spawn-rate 5 \
  --run-time 1m \
  --headless
```

Supported scenarios:

- `movielens_rerank`: `user_id: int64`, `movie_id: int64`
- `tabular_scoring`: `entity_id: utf8`, `feature_1: float32`, `feature_2: float32`
- `batch_embeddings`: `id: utf8`, `text: utf8`

Configuration comes from environment variables:

- `ISKANDER_MODEL_NAME`: Flight descriptor model name. Default: `movielens-two-tower`
- `ISKANDER_SCENARIO`: One of the supported scenarios. Default: `movielens_rerank`
- `ISKANDER_BATCH_SIZE`: Rows per request. Default: `128`
- `ISKANDER_FLIGHT_ENDPOINT`: Fallback endpoint when `--host` is omitted. Default: `grpc://127.0.0.1:50051`
- `ISKANDER_SUMMARY_JSON`: Optional path for the high-resolution JSON summary. Equivalent to `--iskander-summary-json`

The extra end-of-run summary includes:

- latency in `us`: `min`, `p50`, `p95`, `p99`, `p99.9`, `max`, `avg`
- throughput: `req/s`, `rows/s`
- bandwidth: request and response `MiB/s`

Note: `pyarrow.flight` is backed by native code, so gevent cannot fully monkey-patch its I/O path. The harness is still useful for request timing and smoke load tests, but high parallelism usually requires multiple Locust worker processes instead of relying on a single worker's greenlets.
