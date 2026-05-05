# Iskander

Experimental MVP: a high-performance Arrow Flight inference ML server for batch, streaming, and data-native ML workloads.

## Status

This project is an experimental foundation, not a production-ready inference platform. The current MVP focuses on Arrow `RecordBatch` in, schema validation, resource limits, ONNX Runtime inference, and Arrow `RecordBatch` out over Apache Arrow Flight.

## What It Is

Iskander is a Rust inference server built around Apache Arrow Flight. Clients send typed Arrow batches, the server validates a model schema contract, applies security and resource limits, dispatches to a pluggable backend, and returns typed Arrow batches.

For ONNX models, the server can load an Arrow schema manifest next to the model artifact. That manifest defines the Arrow-facing input/output contract, lets the backend compile tensor mappings at model load time, and gives clients a stable schema contract instead of relying on runtime shape guessing.

The target workloads are embeddings, recommendations, tabular scoring, micro-batch streaming, lakehouse inference, ETL feature generation, and scientific or industrial batch analytics.

## What It Is Not

It is not a generic Triton replacement, REST-first prediction API, LLM token streaming server, hard real-time robotics control loop, or universal inference server for every model family.

## Why Arrow Flight

Arrow Flight carries columnar data over gRPC without converting every request into JSON or row-oriented payloads. It fits systems that already produce Arrow, Parquet, DataFusion, Polars, Spark, Iceberg, Delta, feature-store, or vector indexing pipelines.

## Why Rust

Rust gives this project memory safety, typed errors, async networking, strong Arrow ecosystem support, and clean integration points for model backends. ONNX Runtime support is implemented through the `ort` crate, while `safetensors` is used for safe tensor artifact metadata and loading rather than compute.

## Zero-Copy Aware Design

The design keeps Arrow buffers as the transport and validation representation. It does not claim full zero-copy inference. The ONNX backend has an input fast path that borrows non-null Arrow `float32` / `int64` primitive and fixed-size-list buffers as ORT tensor views, and it uses ONNX Runtime I/O binding with preallocated `float32` outputs for known output shapes. Copies may still happen during Flight decode, nullable input handling, CPU-to-GPU transfer, and final Arrow output materialization. Copy boundaries are documented in [docs/memory_model.md](docs/memory_model.md).

The current runtime is optimized for data-native batch and micro-batch inference. It is strongest when clients already hold Arrow-compatible columnar data and want Arrow-compatible results back. It is not optimized for single-row REST latency.

## Architecture

```text
Client
  -> Arrow Flight DoExchange
  -> Flight Frontend
  -> FlightData Decoder
  -> Arrow Schema Contract / Model Manifest
  -> Schema Validator / Security Limits
  -> Batch Scheduler
  -> Backend Registry
       -> Mock Backend
       -> ONNX Backend
       -> SafeTensors Artifact Loader
       -> Torch Worker Backend
  -> Arrow RecordBatch Response
```

## Quickstart

```bash
cargo test --workspace
cargo run -p iskander-server -- --config config.example.toml
```

Default server address:

```text
127.0.0.1:50051
```

The default config registers `mock-embeddings`.

ONNX models can declare their Arrow contract with a sidecar manifest:

```toml
model_name = "dynamic-mlp"
version = "1"

[[inputs]]
name = "features"
dtype = "F32"
shape = [784]
required = true

[[outputs]]
name = "scores"
dtype = "F32"
shape = [10]
```

Then reference it from config:

```toml
[[models]]
name = "dynamic-mlp"
backend = "onnx"
path = "models/dynamic-mlp.onnx"
schema_path = "models/dynamic-mlp.arrow.toml"
execution_providers = ["cpu"]
```

If `schema_path` is omitted, the server also looks for `<model>.arrow.toml` next to the ONNX file.

Real ONNX example with a Hugging Face model:

```bash
uv run examples/huggingface/mnist-12/download_model.py
cargo run -p iskander-server --features onnx -- --config examples/huggingface/mnist-12/config.toml
uv run examples/huggingface/mnist-12/client.py
```

See [docs/examples/huggingface_mnist_onnx.md](docs/examples/huggingface_mnist_onnx.md).

Feature extraction / embedding ONNX example:

```bash
uv run examples/huggingface/granite-embedding-97m-multilingual-r2/download_model.py
cargo run -p iskander-server --features onnx -- --config examples/huggingface/granite-embedding-97m-multilingual-r2/config.toml
uv run examples/huggingface/granite-embedding-97m-multilingual-r2/client.py
```

See [docs/examples/huggingface_granite_embedding_onnx.md](docs/examples/huggingface_granite_embedding_onnx.md).

## Example Schemas

Mock input:

```text
id: utf8
feature_1: float32
feature_2: float32
```

Mock output:

```text
id: utf8
score: float32
embedding: fixed_size_list<float32>[8]
```

## Use Cases

### A. Batch Embeddings

Generate embeddings for documents, products, users, or images; run batch re-indexing; feed vector databases, feature stores, or lakehouse tables.

Input: `id: utf8`, `text: utf8`

Output: `id: utf8`, `embedding: fixed_size_list<float32>[768]`

### B. Tabular Batch Scoring

Use for churn prediction, fraud scoring, credit risk, lead scoring, price prediction, and demand forecasting.

Input: `entity_id: utf8`, `feature_1: float32`, `feature_2: float32`, `feature_n: float32`

Output: `entity_id: utf8`, `score: float32`, `label: utf8`

### C. Recommendation Reranking

Score user-item candidates for feeds, ads, marketplaces, and matching systems.

Input: `user_id: utf8`, `item_id: utf8`, `user_features: struct`, `item_features: struct`

Output: `user_id: utf8`, `item_id: utf8`, `relevance_score: float32`, `rank: int32`

### D. Streaming Micro-Batch Inference

Apply inference to fraud detection, anomaly detection, IoT telemetry, clickstream scoring, and monitoring streams.

This server is designed for micro-batches, not single-event REST latency.

### E. Lakehouse / ETL Inference

Run offline inference over Parquet, Iceberg, Delta, and Arrow pipelines. Add prediction columns, generate features, and write enriched datasets.

### F. Robotics / Sensor Analytics

Handle lidar point cloud batches, sensor windows, telemetry anomaly detection, fleet analytics, and perception pipeline support.

Not intended for hard real-time control loops.

### G. Scientific / Industrial Data

Support genomics, manufacturing sensors, energy grids, finance time series, climate data, and simulation outputs.

## Backend Support Matrix

| Backend | Status | Notes |
| --- | --- | --- |
| `mock` | Implemented | Deterministic scores and fixed-size embeddings. |
| `onnx` | Implemented / feature-gated | Uses `ort 2.0.0-rc.12`; supports Float32/Int64 inputs with borrowed Arrow-buffer fast paths for compatible non-null layouts. |
| `safetensors` | Artifact loader | Metadata and tensor inventory; not a compute runtime. |
| `torch-worker` | Stub | External Python/C++ worker over IPC/gRPC/Arrow IPC planned. |
| `python-worker` | Planned | Mosec-style worker process for pickle/sklearn/Python models. |

## Security Model

The MVP enforces row, byte, column, nested-depth, string/binary, and timeout limits before backend execution. Planned work includes auth, TLS/mTLS, quotas, model-level permissions, malformed payload hardening, and better OOM protection.

## Roadmap

Near-term: stream coalescing into larger backend batches, richer Flight smoke tests, expanded ONNX dtype/rank support, metrics exporters, Python worker protocol, and Python client validation.

Later: dynamic batching across streams, backpressure, per-model concurrency, copy-count instrumentation, auth, TLS, and external worker protocols.

## Benchmarks

The `benchmarks/onnx-serving` harness compares Iskander over Arrow Flight with NVIDIA Triton Inference Server over gRPC and Seldon MLServer over gRPC using the same dynamic-batch ONNX model. The MLServer target uses a small custom MLServer runtime backed by `onnxruntime`. The harness is designed for local and Kubernetes runs, with client-observed latency and throughput including serialization, network hop, server inference, and response deserialization.

```bash
uv run benchmarks/onnx-serving/scripts/prepare_dynamic_mlp.py
uv run benchmarks/onnx-serving/scripts/prepare_mlserver_repo.py
uv run benchmarks/onnx-serving/scripts/compare_results.py \
  benchmarks/onnx-serving/results/arrow-flight.json \
  benchmarks/onnx-serving/results/triton-grpc.json \
  benchmarks/onnx-serving/results/mlserver-grpc.json
```

Server-side profiling is available with `--profile-jsonl`; see [docs/profiling.md](docs/profiling.md). Benchmark methodology and bias limits are documented in [benchmarks/onnx-serving/README.md](benchmarks/onnx-serving/README.md).

The harness includes two workloads:

- `dynamic-mlp`: one `float32[batch, 784]` input and one `float32[batch, 10]` output.
- `complex-io`: four inputs across `float32` and `int64`, including a rank-3 tensor, and two `float32` outputs.

### Benchmark Evidence: Arrow Flight vs Triton gRPC vs MLServer gRPC

The latest local `dynamic-mlp` benchmark used:

```bash
uv run benchmarks/onnx-serving/scripts/run_profiles.py \
  --targets arrow-flight,triton-grpc,mlserver-grpc \
  --batch-sizes 1,8,16,32,64,128 \
  --concurrencies 4 \
  --requests 1000 --warmup 100 --repeats 3 \
  --input-mode random --seed 42
```

Environment: MacBook Pro M4, localhost, same generated dynamic ONNX MLP, CPU execution, client concurrency `4`, deterministic random payloads, client-observed end-to-end latency. Iskander and MLServer used ONNX Runtime with `intra_threads = 4` / `inter_threads = 1`; Triton ran in Docker with a 4 CPU limit. Table values are medians across 3 repeats. These results are evidence for this Arrow-native batch workload, not a universal claim that Iskander is faster for every model, hardware target, or deployment topology.

| batch | Arrow items/s | Triton items/s | MLServer items/s | Arrow mean ms | Triton mean ms | MLServer mean ms | Arrow p95 ms | Triton p95 ms | MLServer p95 ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 9,074 | 6,566 | 6,774 | 0.414 | 0.566 | 0.560 | 0.559 | 0.695 | 0.654 |
| 8 | 74,309 | 44,253 | 27,881 | 0.407 | 0.643 | 1.104 | 0.521 | 0.777 | 1.196 |
| 16 | 143,293 | 71,404 | 37,626 | 0.424 | 0.803 | 1.631 | 0.533 | 1.086 | 1.781 |
| 32 | 255,235 | 81,657 | 45,238 | 0.480 | 1.441 | 2.737 | 0.554 | 2.624 | 2.944 |
| 64 | 436,083 | 110,742 | 48,645 | 0.569 | 2.109 | 5.102 | 0.654 | 3.525 | 5.283 |
| 128 | 557,397 | 123,565 | 50,049 | 0.899 | 3.692 | 9.931 | 1.073 | 6.318 | 10.265 |

Interpretation:

- Arrow Flight was fastest across this local three-way run, including batch size 1.
- Triton remained the stronger protobuf/gRPC baseline and was consistently faster than MLServer for this ONNX workload.
- MLServer used a custom Python runtime backed by `onnxruntime`, so its numbers include MLServer gRPC/V2 handling plus Python runtime overhead.
- As batch size grows, Arrow Flight's columnar payload path scales better than the protobuf tensor paths in this setup.
- `batches-per-stream > 1` currently sends multiple Arrow batches over one Flight stream, but each batch is still one backend inference call. Stream coalescing is planned to turn multiple stream batches into one larger ONNX Runtime call.

The latest local `complex-io` benchmark used:

```bash
uv run benchmarks/onnx-serving/scripts/run_profiles.py \
  --workload complex-io \
  --batch-sizes 1,8,16,32,64,128 \
  --concurrencies 8 \
  --requests 1000 --warmup 100 --repeats 1 \
  --input-mode random --seed 42
```

`complex-io` has four inputs (`float32[64]`, `int64[32]`, `int64[32]`, `float32[4,8]`) and two outputs (`float32[16]`, `float32[32]`).

| batch | Arrow items/s | Triton items/s | Arrow mean ms | Triton mean ms | Arrow p95 ms | Triton p95 ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 4,416 | 8,629 | 1.726 | 0.820 | 2.504 | 1.262 |
| 8 | 33,733 | 60,055 | 1.819 | 0.834 | 2.578 | 1.301 |
| 16 | 61,354 | 98,125 | 2.013 | 0.811 | 2.795 | 1.187 |
| 32 | 122,327 | 188,867 | 2.023 | 0.867 | 2.763 | 1.182 |
| 64 | 229,764 | 298,499 | 2.154 | 1.283 | 3.055 | 1.846 |
| 128 | 446,076 | 365,174 | 2.217 | 2.376 | 3.078 | 3.731 |

Interpretation:

- Triton is faster for small and medium batches on this mixed-input workload.
- Arrow Flight catches up as payload size grows and wins at batch 128 in this local run.
- This benchmark is useful because it stresses multiple input columns, mixed `float32`/`int64` tensor conversion, and multiple outputs instead of the simpler single-input MLP path.

## Development

```bash
cargo fmt --all
cargo test --workspace
cargo test --workspace --all-features
```

Feature flags live on `iskander-backends`:

```text
mock
onnx
safetensors
torch-worker
```

Run with ONNX Runtime enabled:

```bash
cargo run -p iskander-server --features onnx -- --config config.example.toml
```

Example ONNX model config:

```toml
[[models]]
name = "onnx-scoring"
backend = "onnx"
path = "models/scoring.onnx"
schema_path = "models/scoring.arrow.toml"
execution_providers = ["cpu"]
intra_threads = 4
inter_threads = 1
optimization_level = "level3"
parallel_execution = false
memory_pattern = true
```

## License

TBD.
