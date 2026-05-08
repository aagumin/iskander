# Open Inference Protocol gRPC Endpoint And Benchmark Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Add an Open Inference Protocol gRPC endpoint to `iskander-server` and a Locust benchmark harness so the same ONNX model can be compared over Arrow Flight and OIP gRPC.

**Architecture:** Keep one `Iskander` runtime and one `InferenceEngine`, then add a second transport adapter that speaks OIP gRPC and converts protobuf tensors to and from Arrow `RecordBatch` values. Expose the OIP adapter on its own port so Flight and OIP can be benchmarked independently against the same backend registry and ONNX settings.

**Tech Stack:** Rust, tonic/prost codegen, Arrow arrays/schema, Locust, grpcio Python client generated from the OIP proto.

### Task 1: Add red tests for the OIP transport surface

**Files:**
- Create: `crates/iskander-server/tests/oip_grpc.rs`
- Modify: `crates/iskander-server/Cargo.toml`

**Step 1: Write the failing tests**

Cover:
- `ServerLive` / `ServerReady` return `true`
- `ModelReady` returns `true` for registered model and `false` / `not_found` handling for missing model
- `ModelMetadata` exposes current model inputs/outputs
- `ModelInfer` accepts `INT64` scalar inputs for `movielens-two-tower`-style requests and returns `FP32` scalar and vector outputs
- Invalid datatype / missing input maps to typed gRPC errors

**Step 2: Run test to verify it fails**

Run: `cargo test -p iskander-server --test oip_grpc --features onnx`

Expected: compile or test failure because OIP service/proto code does not exist yet.

### Task 2: Implement the minimal OIP gRPC service

**Files:**
- Create: `crates/iskander-server/build.rs`
- Create: `crates/iskander-server/proto/open_inference_grpc.proto`
- Create: `crates/iskander-server/src/oip.rs`
- Modify: `crates/iskander-server/src/lib.rs`
- Modify: `crates/iskander-server/src/iskander.rs`
- Modify: `crates/iskander-core/src/application/config.rs`
- Modify: `config.example.toml`

**Step 1: Generate proto bindings**

Add build-time proto compilation and commit the upstream OIP proto file into the crate.

**Step 2: Implement transport conversion**

Support the tensor shapes and datatypes needed by the current benchmark baseline:
- request inputs: `INT64` scalar columns encoded as OIP tensors with shape `[rows]`
- response outputs: `FP32` scalar columns as `[rows, 1]` and fixed-size-list `FP32` outputs as `[rows, width]`

**Step 3: Wire server startup**

Add an `oip_grpc_port` to `ServerConfig`, construct the OIP service from the existing scheduler, and serve Flight and OIP on separate listeners under the same shutdown flow.

**Step 4: Run tests**

Run: `cargo test -p iskander-server --test oip_grpc --features onnx`

Expected: PASS.

### Task 3: Add benchmark harness and docs

**Files:**
- Create: `benchmarks/locust_iskander_oip_grpc/README.md`
- Create: `benchmarks/locust_iskander_oip_grpc/run_locust.py`
- Create: `benchmarks/locust_iskander_oip_grpc/locustfile.py`
- Create: `benchmarks/locust_iskander_oip_grpc/support.py`
- Create: `benchmarks/locust_iskander_oip_grpc/tests/test_support.py`
- Modify: `README.md`

**Step 1: Write the failing benchmark support tests**

Cover env/config parsing and request generation for the same `movielens-two-tower` input pattern used by the existing MLServer and Triton harnesses.

**Step 2: Implement the minimal harness**

Reuse the shared high-resolution Locust reporting and send OIP `ModelInfer` requests over gRPC with the same batch size/model envs as other baselines.

**Step 3: Run tests**

Run: `uv run --with pytest --python 3.12 python -m pytest benchmarks/locust_iskander_oip_grpc/tests/test_support.py -q`

Expected: PASS.

### Task 4: Full verification and docs sync

**Files:**
- Modify: `README.md`
- Modify: `docs/architecture.md` if transport descriptions need adjustment

**Step 1: Run targeted verification**

Run:
- `cargo test -p iskander-server --test oip_grpc --features onnx`
- `cargo test -p iskander-server --tests --features onnx`
- `uv run --with pytest --python 3.12 python -m pytest benchmarks/locust_iskander_oip_grpc/tests/test_support.py -q`

**Step 2: Run load-harness smoke checks**

Run:
- `uv run benchmarks/locust_iskander_oip_grpc/run_locust.py --list`

Expected: Locust sees the new user class and CLI options.
