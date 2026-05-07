# Agent Instructions

## Project Summary

This repository is Iskander, an experimental MVP for a high-performance Arrow Flight inference ML server in Rust.

The server accepts Apache Arrow `RecordBatch` input over Arrow Flight, validates model schema contracts and security limits, dispatches to a pluggable inference backend, and returns Arrow `RecordBatch` output.

Primary positioning:

```text
High-performance Arrow Flight inference ML server for batch, streaming, and data-native ML workloads.
```

## Scope

Build toward these workloads:

- Batch embeddings.
- Tabular batch scoring.
- Recommendation reranking.
- Streaming micro-batch inference.
- Lakehouse / ETL inference.
- Scientific, industrial, sensor, and fleet analytics.

Do not turn this into:

- A generic Triton replacement.
- A REST-first inference API.
- An LLM token streaming server.
- A hard real-time robotics control loop.
- A universal model-serving platform for every runtime.

The core MVP flow is:

```text
Arrow Flight RecordBatch
  -> validate schema
  -> apply limits
  -> backend inference
  -> Arrow Flight RecordBatch response
```

## Architecture Boundaries

Keep module boundaries strict. The project follows a lightweight hexagonal/onion architecture:

- `iskander-core::domain`: stable domain structs and typed errors (`ModelSchema`, tensor specs, request/response, limits).
- `iskander-core::ports`: traits implemented by adapters (`InferenceBackend`, `MetricsSink`).
- `iskander-core::application`: core use-case services (`SchemaValidator`, `BackendRegistry`, startup config DTOs).
- `iskander-backends`: backend implementations and stubs.
- `iskander-server`: Arrow Flight transport, scheduler, CLI, shutdown, service wiring.
- `examples/`: intended user experience, not core logic.
- `docs/`: architecture, memory model, schema contracts, security, and backend guidance.

Dependency direction points inward:

```text
adapters -> application -> domain
adapters -> ports
```

Domain modules must not depend on `tonic`, `arrow-flight`, `ort`, filesystem layout, or Tokio networking. Application services can depend on domain and ports, but not on concrete transport or backend crates. Adapters perform boundary conversion and own external library integration.

Do not mix transport logic, validation logic, backend logic, scheduler logic, and config parsing.

## Rust Standards

Use idiomatic stable Rust.

Prefer:

- Typed errors with `thiserror`.
- `anyhow` only in binary/application glue if needed.
- `Arc` for shared Arrow schemas, arrays, registries, and backends.
- `async_trait` for backend implementations unless the project migrates cleanly to native async traits.
- `tracing` spans/events for request-level observability.
- Small, focused modules with explicit ownership.

Avoid:

- Unnecessary `unsafe`.
- Ad hoc string parsing when structured APIs exist.
- Backend-specific logic in the Flight service.
- Transport-specific types in backend APIs.
- Broad refactors unrelated to the current task.

## Python Rule

All Python tooling in this repository must be managed and run through `uv`.

The repository pins local Python selection with `.python-version` to Python 3.12. This avoids accidental use of bleeding-edge Homebrew Python versions with native wheels that may not be available or stable yet.

Use `uv` for:

- Creating or syncing Python environments.
- Installing Python dependencies.
- Running Python examples.
- Running Python tests or scripts.

Examples:

```bash
uv run python examples/python/client_python_arrow_flight.py
uv run python examples/python/batch_embeddings.py
uv run python examples/python/tabular_scoring.py
uv run python examples/python/recommendation_rerank.py
```

For PEP 723 scripts that declare dependencies and `requires-python`, prefer running the script file directly so `uv` reads its metadata:

```bash
uv run benchmarks/onnx-serving/scripts/bench_triton_grpc.py --help
```

For ad-hoc one-liners, specify the interpreter explicitly:

```bash
uv run --python 3.12 python -c 'print("ok")'
```

Do not use direct `python`, `pip`, `pipenv`, `poetry`, or global virtualenv commands unless the user explicitly asks for an exception.

If Python dependencies are added later, add project metadata compatible with `uv` and keep lock/sync behavior explicit.

## Backend Guidance

ONNX backend:

- Keep behind the `onnx` feature.
- Use `ort 2.0.0-rc.12` as the ONNX Runtime binding.
- Treat ONNX Runtime as the primary production-oriented in-process backend.
- Delegate GPU/accelerator execution to ORT execution providers rather than custom device code.
- Current mapping supports `Float32` scalar columns and `fixed_size_list<float32>[N]` columns.
- Run synchronous ORT calls behind `tokio::task::spawn_blocking`.
- Use ORT `RunOptions::terminate()` when scheduler timeout metadata is present. This is cooperative backend cancellation, not process isolation.
- Add dtype/rank support incrementally with tests.

SafeTensors backend:

- Treat SafeTensors as tensor artifact loading and metadata support.
- Do not describe it as an inference runtime.
- Use the `safetensors` feature for crate integration.

Torch backend:

- Do not link PyTorch directly into Rust core.
- Prefer an external worker model over Unix socket, gRPC, or Arrow IPC.
- Keep process isolation as the default design assumption.

Python / pickle backend:

- Do not load pickle models inside Rust core.
- Follow a Mosec-style boundary: Rust scheduler/transport coordinates external Python worker processes over IPC.
- Use `uv` for all Python worker tooling and execution.
- Pickle/sklearn support belongs in a future `python-worker` backend.

## Schema And Security

Schema validation must cover:

- Required columns.
- Unknown column rejection.
- Arrow dtype compatibility.
- Row count limits.
- Estimated batch byte limits.
- Column count limits.
- Nested depth limits.
- String/binary byte limits.
- Fixed-size list dimensions for embeddings.

Security limits must stay enforced before backend execution.

Default limits are intentionally conservative:

```text
max_batch_rows = 65536
max_batch_bytes = 134217728
max_columns = 512
max_string_bytes = 16777216
max_nested_depth = 8
request_timeout_ms = 30000
```

## Observability

Preserve or improve tracing fields for:

- `request_id`
- `model_name`
- `backend_name`
- `batch_rows`
- `batch_columns`
- `estimated_batch_bytes`
- `validation_duration_ms`
- `inference_duration_ms`

Metrics can remain a stub trait until a concrete exporter is introduced.

## Documentation Expectations

Keep README and docs honest about copy boundaries.

Do not claim full zero-copy inference. The project is zero-copy aware, but copies may happen during:

- Flight decode.
- Arrow-to-tensor conversion.
- Backend allocation.
- CPU-to-GPU transfer.
- Output materialization.

When adding backend capabilities, update:

- `README.md`
- `docs/backend_interface.md`
- `docs/memory_model.md`
- `docs/schema_contracts.md` if schema behavior changes.
- `docs/security.md` if limits or trust boundaries change.

## Testing And Verification

Primary verification commands:

```bash
cargo fmt --all -- --check
cargo test --workspace
cargo test --workspace --all-features
```

Use targeted tests during development, then run the full verification set before claiming completion.

Current root integration tests cover:

- Schema validation success and failures.
- Security limit failures.
- Backend registry model-not-found and duplicate-registration behavior.
- Scheduler timeout, failure metrics, and smoke flow.

Add tests before or with behavior changes. Keep tests focused on public contracts rather than implementation details.

## CLI And Config

Server binary:

```bash
cargo run -p iskander-server -- --config config.example.toml
```

Config shape:

```toml
[server]
host = "127.0.0.1"
port = 50051

[security]
max_batch_rows = 65536
max_batch_bytes = 134217728
max_columns = 512
max_string_bytes = 16777216
max_nested_depth = 8
request_timeout_ms = 30000

# ONNX Runtime models:
# [[models]]
# name = "onnx-scoring"
# backend = "onnx"
# path = "models/scoring.onnx"
# schema_path = "models/scoring.arrow.toml"
# execution_providers = ["cpu"]
# intra_threads = 4
# inter_threads = 1
# optimization_level = "level3"
# parallel_execution = false
# memory_pattern = true
```

## File Hygiene

Do not commit build artifacts.

Keep ignored:

```text
/target/
**/*.rs.bk
```

When editing files, preserve existing structure and style. Use `rg` for search and `cargo fmt` for Rust formatting.
