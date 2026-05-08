# Triton MovieLens Benchmark Server

This launcher materializes a local Triton model repository for the same `movielens-two-tower` ONNX artifact used by the Iskander and MLServer benchmarks, then starts `nvcr.io/nvidia/tritonserver:26.04-py3`.

Matched-baseline defaults:

- `backend: "onnxruntime"`
- `instance_group { kind: KIND_CPU count: 1 }`
- `max_batch_size: 0`
- `intra_op_thread_count = 4`
- `inter_op_thread_count = 1`
- `execution_mode = 0` (`ORT_SEQUENTIAL`)
- `enable_mem_pattern = 1`

## Start Server

Start the server:

```bash
uv run benchmarks/triton_movielens/run_triton.py
```

After the server is up, use the load generator documented in:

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

Useful overrides:

- `TRITON_IMAGE`: container image. Default: `nvcr.io/nvidia/tritonserver:26.04-py3`
- `TRITON_MODEL_PATH`: ONNX artifact path. Default: `devmodels/movielens_two_tower/artifacts/two_tower.onnx`
- `TRITON_MODEL_REPOSITORY`: generated model repository root. Default: `benchmarks/triton_movielens/.generated/model_repository`
- `TRITON_HTTP_PORT`: host HTTP port. Default: `8000`
- `TRITON_GRPC_PORT`: host gRPC port. Default: `8001`
- `TRITON_METRICS_PORT`: host metrics port. Default: `8002`
- `TRITON_INTRA_OP_THREAD_COUNT`: ONNX Runtime intra-op threads. Default: `4`
- `TRITON_INTER_OP_THREAD_COUNT`: ONNX Runtime inter-op threads. Default: `1`
- `TRITON_PARALLEL_EXECUTION`: `true` to switch ORT execution mode to parallel. Default: `false`
- `TRITON_MEMORY_PATTERN`: `false` to disable ORT memory pattern. Default: `true`
