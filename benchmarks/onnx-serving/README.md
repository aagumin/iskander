# ONNX Serving Benchmark: Arrow Flight vs Triton gRPC vs MLServer gRPC

This benchmark compares this project's Arrow Flight ONNX server with NVIDIA Triton Inference Server and Seldon MLServer using the same dynamic-batch ONNX model and the same synthetic float32 input.

Baseline:

- Iskander: Arrow Flight `DoExchange`, Arrow IPC payloads, Rust + `ort`.
- Triton: gRPC inference API, protobuf payloads, Triton ONNX Runtime backend.
- MLServer: gRPC V2 inference API, protobuf payloads, Seldon MLServer custom runtime + ONNX Runtime.
- Model: generated ONNX dynamic MLP, `features: float32[batch, 784] -> scores: float32[batch, 10]`.
- Metric: client-observed end-to-end latency and throughput, including client serialization, request framing, network hop, server inference, response framing, and client deserialization.

Triton model repositories require a model-name directory, optional `config.pbtxt`, and numeric version directories. ONNX models are conventionally placed at `<model-name>/<version>/model.onnx`. MLServer uses `settings.json` and `model-settings.json` next to model artifacts. This harness supplies a small custom MLServer runtime that calls `onnxruntime.InferenceSession` directly, so the comparison is MLServer gRPC/V2 serving overhead plus ONNX Runtime compute. Triton's own performance tooling reports client latency and throughput, and can break down gRPC client time into marshal/unmarshal and response-wait components. This harness uses one custom client shape for the protobuf-based systems so the top-level numbers are comparable.

Sources:

- NVIDIA Triton model repository docs: https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/model_repository.html
- NVIDIA Triton performance analyzer measurement docs: https://docs.nvidia.com/deeplearning/triton-inference-server/archives/triton-inference-server-2520/user-guide/docs/perf_analyzer/docs/measurements_metrics.html
- Seldon MLServer model settings docs: https://docs.seldon.ai/mlserver/reference/model-settings
- Seldon MLServer custom runtime docs: https://docs.seldon.ai/mlserver/user-guide/custom

## Local Preparation

The Python benchmark scripts are `uv` scripts pinned to Python 3.11/3.12 because Triton's gRPC client depends on `grpcio`, which may not have wheels for newer Python releases on every platform. Run these files directly with `uv run benchmarks/.../script.py`; do not wrap them in `uv run python ...`, because that bypasses the script metadata.

Prepare the shared ONNX model and Triton model repository:

```bash
uv run benchmarks/onnx-serving/scripts/prepare_dynamic_mlp.py
uv run benchmarks/onnx-serving/scripts/prepare_mlserver_repo.py
```

This writes:

```text
benchmarks/onnx-serving/models/dynamic-mlp.onnx
benchmarks/onnx-serving/models/dynamic-mlp.arrow.toml
benchmarks/onnx-serving/model-repository/dynamic_mlp/config.pbtxt
benchmarks/onnx-serving/model-repository/dynamic_mlp/1/model.onnx
benchmarks/onnx-serving/mlserver/dynamic-mlp/model.onnx
```

Prepare the more complex multi-input benchmark model:

```bash
uv run benchmarks/onnx-serving/scripts/prepare_complex_io.py
uv run benchmarks/onnx-serving/scripts/prepare_mlserver_repo.py
```

This writes:

```text
benchmarks/onnx-serving/models/complex-io.onnx
benchmarks/onnx-serving/models/complex-io.arrow.toml
benchmarks/onnx-serving/model-repository/complex_io/config.pbtxt
benchmarks/onnx-serving/model-repository/complex_io/1/model.onnx
benchmarks/onnx-serving/mlserver/complex-io/model.onnx
```

`complex-io` is a synthetic ONNX graph with multiple Arrow/Triton inputs and outputs:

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

The Arrow-facing manifest flattens shaped tensor columns into fixed-size-list Arrow columns:

```toml
model_name = "complex-io"
version = "1"

[[inputs]]
name = "dense_features"
dtype = "F32"
shape = [64]
required = true

[[inputs]]
name = "token_ids"
dtype = "I64"
shape = [32]
required = true

[[inputs]]
name = "token_mask"
dtype = "I64"
shape = [32]
required = true

[[inputs]]
name = "context"
dtype = "F32"
shape = [4, 8]
required = true

[[outputs]]
name = "scores"
dtype = "F32"
shape = [16]

[[outputs]]
name = "embedding"
dtype = "F32"
shape = [32]
```

Iskander also uses a model-adjacent Arrow schema manifest:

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

The server loads this from `schema_path` in `iskander-config.toml`, or discovers it automatically next to the ONNX file as `dynamic-mlp.arrow.toml`. This lets the backend compile the Arrow contract, input tensor mapping, and output Arrow schema once at model load time.

The earlier Hugging Face MNIST example remains useful as an end-to-end ONNX example, but its graph contains fixed-batch reshape nodes. This benchmark uses a generated dynamic-batch model so `batch_size = 1, 8, 16, 64` tests actual micro-batch behavior instead of failing inside ONNX Runtime.

`prepare_dynamic_mlp.py` recreates `benchmarks/onnx-serving/model-repository` on each run. This is intentional: Triton loads every model directory under `--model-repository`, so stale directories from older experiments can make server startup fail even when the target benchmark model is valid. Run `prepare_complex_io.py` after it if you want both benchmark models in the same Triton repository.

## Local Run

Start Iskander:

```bash
cargo run --release -p iskander-server --features onnx -- \
  --config benchmarks/onnx-serving/iskander-config.toml
```

For the complex benchmark model, start Iskander with:

```bash
cargo run --release -p iskander-server --features onnx -- \
  --config benchmarks/onnx-serving/iskander-complex-config.toml
```

Start Triton:

```bash
docker run --rm --net=host \
  -v "$(pwd)/benchmarks/onnx-serving/model-repository:/models" \
  nvcr.io/nvidia/tritonserver:25.02-py3 \
  tritonserver --model-repository=/models
```

Start MLServer for the dynamic benchmark:

```bash
uv run --with mlserver==1.7.1 --with "onnxruntime>=1.18" --with "numpy>=2" \
  mlserver start benchmarks/onnx-serving/mlserver/dynamic-mlp
```

For the complex benchmark model, start MLServer with:

```bash
uv run --with mlserver==1.7.1 --with "onnxruntime>=1.18" --with "numpy>=2" \
  mlserver start benchmarks/onnx-serving/mlserver/complex-io
```

Run benchmark clients:

```bash
uv run benchmarks/onnx-serving/scripts/bench_arrow_flight.py \
  --endpoint grpc://127.0.0.1:50051 \
  --requests 500 --warmup 50 --batch-size 16 --concurrency 8

uv run benchmarks/onnx-serving/scripts/bench_triton_grpc.py \
  --endpoint 127.0.0.1:8001 \
  --requests 500 --warmup 50 --batch-size 16 --concurrency 8

uv run benchmarks/onnx-serving/scripts/bench_mlserver_grpc.py \
  --endpoint 127.0.0.1:8081 \
  --requests 500 --warmup 50 --batch-size 16 --concurrency 8

uv run benchmarks/onnx-serving/scripts/compare_results.py \
  benchmarks/onnx-serving/results/arrow-flight.json \
  benchmarks/onnx-serving/results/triton-grpc.json \
  benchmarks/onnx-serving/results/mlserver-grpc.json
```

Run the complex multi-input benchmark directly:

```bash
uv run benchmarks/onnx-serving/scripts/bench_arrow_complex_io.py \
  --endpoint grpc://127.0.0.1:50051 \
  --requests 500 --warmup 50 --batch-size 32 --concurrency 8 \
  --input-mode random --seed 42 \
  --out benchmarks/onnx-serving/results/arrow-flight-complex-io.json

uv run benchmarks/onnx-serving/scripts/bench_triton_complex_io.py \
  --endpoint 127.0.0.1:8001 \
  --requests 500 --warmup 50 --batch-size 32 --concurrency 8 \
  --input-mode random --seed 42 \
  --out benchmarks/onnx-serving/results/triton-grpc-complex-io.json

uv run benchmarks/onnx-serving/scripts/bench_mlserver_complex_io.py \
  --endpoint 127.0.0.1:8081 \
  --requests 500 --warmup 50 --batch-size 32 --concurrency 8 \
  --input-mode random --seed 42 \
  --out benchmarks/onnx-serving/results/mlserver-grpc-complex-io.json

uv run benchmarks/onnx-serving/scripts/compare_results.py \
  benchmarks/onnx-serving/results/arrow-flight-complex-io.json \
  benchmarks/onnx-serving/results/triton-grpc-complex-io.json \
  benchmarks/onnx-serving/results/mlserver-grpc-complex-io.json
```

Or use the shared profile runner:

```bash
uv run benchmarks/onnx-serving/scripts/run_profiles.py \
  --workload complex-io \
  --targets arrow-flight,triton-grpc,mlserver-grpc \
  --batch-sizes 1,8,16,32,64,128 \
  --concurrencies 8 \
  --requests 500 --warmup 50 --repeats 1 \
  --input-mode random --seed 42
```

Arrow Flight can also test the optimized long-lived exchange path by sending multiple
`RecordBatch` values through one `DoExchange` stream:

```bash
uv run benchmarks/onnx-serving/scripts/bench_arrow_flight.py \
  --endpoint grpc://127.0.0.1:50051 \
  --requests 500 --warmup 50 --batch-size 16 --concurrency 8 \
  --batches-per-stream 8 \
  --input-mode random --seed 42
```

This mode is intentionally Arrow-only. It measures the server's intended streaming UX:
schema once, then many batches on the same stream.

## Profile Runner

Use `run_profiles.py` once the target servers are running. It executes the same target clients over a matrix of batch sizes and concurrency levels, writes one JSON file per run, writes a summary JSON, and prints raw metrics plus paired server-vs-Arrow ratios.

Fast smoke:

```bash
uv run benchmarks/onnx-serving/scripts/run_profiles.py \
  --profile smoke \
  --requests 5 --warmup 1
```

Local full matrix:

```bash
uv run benchmarks/onnx-serving/scripts/run_profiles.py \
  --profile local-all \
  --targets arrow-flight,triton-grpc,mlserver-grpc \
  --requests 500 --warmup 50 --repeats 1
```

Available profiles:

| profile | purpose | cases |
| --- | --- | ---: |
| `smoke` | Fast connectivity and shape check. | 2 |
| `latency` | Single-item latency under increasing concurrency. | 4 |
| `batch-sweep` | Batch scaling at fixed concurrency. | 5 |
| `concurrency-sweep` | Concurrency scaling at fixed batch size. | 4 |
| `throughput` | Larger-batch throughput checks. | 5 |
| `local-all` | Cartesian local matrix: batch `1,8,16,64,128` x concurrency `1,4,8,16`. | 20 |

You can override the matrix:

```bash
uv run benchmarks/onnx-serving/scripts/run_profiles.py \
  --batch-sizes 1,16,64 \
  --concurrencies 1,8,16 \
  --requests 1000 --warmup 100 --repeats 3
```

For noisy local machines, use `--repeats 3` and compare medians from the generated JSON files rather than trusting a single run.

The harness supports deterministic payload modes. Both clients receive the same generated input values:

```bash
uv run benchmarks/onnx-serving/scripts/run_profiles.py \
  --profile local-all \
  --requests 1000 --warmup 100 --repeats 3 \
  --input-mode random --seed 42
```

Payload modes:

| mode | purpose |
| --- | --- |
| `zeros` | Stable default with a small non-zero stripe. Useful for low-noise transport checks. |
| `random` | Deterministic pseudo-random float32 payload. Useful to avoid constant-data special cases. |
| `ramp` | Deterministic increasing float32 payload. Useful for simple inspection and reproducibility. |

## Benchmark Results

Recent local `dynamic-mlp` run:

```bash
uv run benchmarks/onnx-serving/scripts/run_profiles.py \
  --batch-sizes 1,8,16,32,64,128 \
  --concurrencies 8 \
  --requests 1000 --warmup 100 --repeats 1 \
  --input-mode random --seed 42
```

| batch | Arrow items/s | Triton items/s | Arrow mean ms | Triton mean ms | Arrow p95 ms | Triton p95 ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 4,177 | 9,681 | 1.826 | 0.761 | 5.827 | 1.106 |
| 8 | 50,524 | 67,192 | 1.190 | 0.805 | 1.701 | 1.088 |
| 16 | 99,035 | 103,581 | 1.213 | 1.094 | 1.768 | 1.516 |
| 32 | 201,769 | 110,409 | 1.193 | 2.151 | 1.728 | 3.715 |
| 64 | 408,264 | 144,723 | 1.198 | 3.316 | 1.639 | 5.499 |
| 128 | 734,733 | 150,197 | 1.365 | 6.343 | 1.586 | 9.726 |

Recent local `complex-io` run:

```bash
uv run benchmarks/onnx-serving/scripts/run_profiles.py \
  --workload complex-io \
  --batch-sizes 1,8,16,32,64,128 \
  --concurrencies 4 \
  --requests 1000 --warmup 100 --repeats 3 \
  --input-mode random --seed 42
```

Run result: `54` benchmark runs, `0` errors. Full result: [RESULT_COMPLEX.md](RESULT_COMPLEX.md).

| batch | Arrow items/s | Triton items/s | MLServer items/s | Arrow mean ms | Triton mean ms | MLServer mean ms | Arrow p95 ms | Triton p95 ms | MLServer p95 ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 6,552 | 6,386 | 5,846 | 0.581 | 0.572 | 0.643 | 0.799 | 0.692 | 0.730 |
| 8 | 51,606 | 48,713 | 39,150 | 0.594 | 0.582 | 0.768 | 0.822 | 0.727 | 0.847 |
| 16 | 97,063 | 86,733 | 67,112 | 0.633 | 0.625 | 0.895 | 0.868 | 0.768 | 0.973 |
| 32 | 189,253 | 156,265 | 107,361 | 0.650 | 0.686 | 1.131 | 0.873 | 0.843 | 1.233 |
| 64 | 370,070 | 248,050 | 147,371 | 0.667 | 0.889 | 1.669 | 0.889 | 1.144 | 1.792 |
| 128 | 707,236 | 330,007 | 178,116 | 0.700 | 1.397 | 2.782 | 0.915 | 1.831 | 2.932 |

Interpretation:

- `dynamic-mlp`: Triton is better for very small batches, near parity at batch 16, and Arrow Flight is faster from batch 32 upward in this local run.
- `complex-io`: Arrow Flight has the highest request throughput at every batch size. Triton has slightly lower mean/p95 latency at very small batches, while Arrow Flight clearly wins latency from batch 32 upward.
- These are workload-specific local results. Re-run in your deployment topology before making capacity decisions.

## Server Profiling

Iskander can write per-request server-side profile events as JSONL:

```bash
cargo run --release -p iskander-server --features onnx -- \
  --config benchmarks/onnx-serving/iskander-config.toml \
  --profile-jsonl benchmarks/onnx-serving/results/server-profile.jsonl \
  --profile-flush-every 100
```

Each event includes `model_name`, `backend_name`, `batch_rows`, `batch_columns`,
`estimated_batch_bytes`, `validation_duration_ms`, `validation_duration_us`,
`inference_duration_ms`, `inference_duration_us`, `outcome`, and failure `error_kind`.
This profiler adds file I/O on the request path, so use it to locate bottlenecks and then turn it off for clean throughput numbers.

Summarize the profile:

```bash
uv run benchmarks/onnx-serving/scripts/summarize_server_profile.py \
  benchmarks/onnx-serving/results/server-profile.jsonl
```

For CPU sampling, keep profiling outside the server binary:

```bash
# macOS, if samply is installed
samply record ./target/release/iskander-server \
  --config benchmarks/onnx-serving/iskander-config.toml

# macOS built-in sampler against a running server
sample "$(pgrep -n iskander-server)" 30 -file /tmp/iskander-server.sample.txt

# Linux perf
perf record -F 997 -g -- ./target/release/iskander-server \
  --config benchmarks/onnx-serving/iskander-config.toml
perf report
```

Use the JSONL profiler and CPU sampler together: JSONL tells whether latency is in validation or backend inference; CPU sampling tells which functions burn CPU inside those phases.

## Container Images

Build images:

```bash
docker build -f docker/Dockerfile.iskander-server -t ghcr.io/your-org/iskander-server:bench .
docker build -f docker/Dockerfile.bench-client -t ghcr.io/your-org/iskander-bench-client:bench .
docker build -f docker/Dockerfile.mlserver-onnx -t ghcr.io/your-org/mlserver-onnx:bench .
```

Push them to a registry your cluster can pull.

## Kubernetes Run

Create namespace and PVC:

```bash
kubectl apply -f benchmarks/onnx-serving/k8s/namespace.yaml
kubectl apply -f benchmarks/onnx-serving/k8s/pvc.yaml
```

Populate the PVC with:

```text
/models/benchmarks/dynamic-mlp.onnx
/models/benchmarks/dynamic-mlp.arrow.toml
/models/triton-model-repository/dynamic_mlp/config.pbtxt
/models/triton-model-repository/dynamic_mlp/1/model.onnx
/models/mlserver/dynamic-mlp/settings.json
/models/mlserver/dynamic-mlp/model-settings.json
/models/mlserver/dynamic-mlp/runtime.py
/models/mlserver/dynamic-mlp/model.onnx
```

For the complex workload, also include:

```text
/models/benchmarks/complex-io.onnx
/models/benchmarks/complex-io.arrow.toml
/models/triton-model-repository/complex_io/config.pbtxt
/models/triton-model-repository/complex_io/1/model.onnx
/models/mlserver/complex-io/settings.json
/models/mlserver/complex-io/model-settings.json
/models/mlserver/complex-io/runtime.py
/models/mlserver/complex-io/model.onnx
```

The exact PVC population command depends on your cluster storage class. For a quick smoke test, run a temporary pod with the PVC mounted and use the same `uv run` download/prepare scripts.

The PVC is only a simple way to give Iskander, Triton, and the benchmark client the exact same generated model artifacts in Kubernetes. It is not required by the benchmark design. You can replace it with model artifacts baked into images, an init container that downloads/generates files into an `emptyDir`, an object-store sync step, or your platform's model registry mount.

Deploy servers:

```bash
kubectl apply -f benchmarks/onnx-serving/k8s/iskander-configmap.yaml
kubectl apply -f benchmarks/onnx-serving/k8s/iskander.yaml
kubectl apply -f benchmarks/onnx-serving/k8s/triton.yaml
kubectl apply -f benchmarks/onnx-serving/k8s/mlserver.yaml
kubectl -n onnx-serving-bench rollout status deploy/iskander
kubectl -n onnx-serving-bench rollout status deploy/triton
kubectl -n onnx-serving-bench rollout status deploy/mlserver
```

The Kubernetes manifests default to `dynamic-mlp`. For `complex-io`, point the Iskander ConfigMap at `iskander-complex-config.toml`, change the MLServer deployment args to `/models/mlserver/complex-io`, and run the profile with `--workload complex-io`.

Run benchmark job:

```bash
kubectl apply -f benchmarks/onnx-serving/k8s/bench-client-job.yaml
kubectl -n onnx-serving-bench logs -f job/onnx-serving-bench-client
```

The Kubernetes job runs `local-all` by default. For a first cluster smoke test, temporarily change `--profile local-all` to `--profile smoke`.

## Methodology Notes

Run several profiles:

```text
batch_size = 1, 8, 16, 64
concurrency = 1, 4, 8, 16
requests >= 500 after warmup
```

Keep model, node pool, CPU/GPU allocation, pod placement, and warmup equal. Pin all servers to the same class of node or use node selectors. For network-hop measurements, run the benchmark client as a separate pod in the same namespace and avoid localhost-only tests as the main evidence.

Interpretation:

- Iskander numbers include Arrow IPC serialization/deserialization plus Flight/gRPC transport.
- Triton numbers include protobuf tensor serialization/deserialization plus Triton gRPC transport.
- MLServer numbers include protobuf tensor serialization/deserialization plus MLServer gRPC transport.
- All targets include ONNX Runtime compute.
- Triton may use dynamic batching and scheduler behavior depending on config. Keep config explicit when comparing.

Bias and trust limits:

- This benchmark is not proof of general serving superiority. It is a controlled Arrow-native transport benchmark for one generated ONNX MLP shape.
- The same ONNX graph, input shape, batch matrix, request count, warmup count, and deterministic payload generator are used for all clients.
- The Arrow client sends an Arrow `fixed_size_list<float32>[784]` column because that is the target workload: a data pipeline that already holds Arrow batches. This is favorable to Iskander and should be called out when interpreting results.
- The Triton client sends the same logical tensor as a Triton gRPC FP32 tensor, which is the native Triton path.
- The MLServer client sends the same logical tensor through the V2 gRPC tensor path. The script uses the Triton Python client as a compatible V2 wire client.
- Use `--input-mode random --seed <n>`, `--repeats 3+`, release builds, remote client pods, and real production-like models before making a production decision.
- For Triton, also run NVIDIA `perf_analyzer`; it can expose Triton-specific request, queue, compute, and network breakdowns that this shared Python harness does not collect.
