# Architecture

Diagram sources:

- [architecture.puml](diagrams/architecture.puml) - full component architecture.
- [structurizr/architecture.dsl](diagrams/structurizr/architecture.dsl) - Structurizr C4 version of the architecture diagram.
- [class_model.puml](diagrams/class_model.puml) - Rust class and interface model for core contracts, `InferenceEngine`, and backend adapters.
- [startup.puml](diagrams/startup.puml) - binary startup mechanism.
- [request_sequence.puml](diagrams/request_sequence.puml) - `DoExchange` inference request sequence.
- [get_schema_sequence.puml](diagrams/get_schema_sequence.puml) - schema discovery sequence.

```text
Client
  -> Arrow Flight DoExchange
  -> Flight Frontend
  -> FlightData Decoder
  -> Arrow Schema Contract / Model Manifest
  -> Schema Validator / Security Limits
  -> Batch Scheduler
  -> Backend Registry
       -> ONNX Backend
       -> SafeTensors Artifact Loader
       -> Torch Worker Backend
  -> Arrow RecordBatch Response
```

The transport layer is isolated in `iskander-server`. It receives Flight payloads and turns them into Arrow `RecordBatch` values before inference logic starts.

`iskander-core` owns the inner hexagon: domain contracts, inference services, and ports. This keeps transport code and runtime-specific backend code out of the core.

## Hexagonal Boundaries

The codebase follows a lightweight hexagonal/onion architecture. Dependency direction points inward:

```text
adapters -> application -> domain
adapters -> ports
```

`iskander-core` is split into:

```text
domain/
  model.rs      ModelSchema, ModelInputSpec, ModelOutputSpec, TensorDType, BackendKind
  batch.rs      InferenceRequest, InferenceResponse, RecordBatch byte estimate
  errors.rs     typed InferenceError
  security.rs   SecurityLimits

ports/
  backend.rs    InferenceBackend trait
  metrics.rs    MetricsSink trait and inference metric event DTOs

application/
  schema.rs     SchemaValidator and CompiledSchemaValidator
  registry.rs   BackendRegistry
  inference.rs  InferenceEngine request validation + timeout + metrics

startup DTOs currently housed in core/
  config.rs     AppConfig / ModelConfig / ServerConfig
```

The core crate now exposes one public surface: the boundary modules above plus the root-level re-exports in `iskander_core`. Older compatibility shim modules were removed to keep the package surface compact.

`config.rs` is intentionally called out separately because it is startup/config DTOs, not steady-state inference logic. It currently lives in `iskander-core::application`, but it should be treated as boundary-adjacent data shaping rather than a core use-case service.

Adapters live outside the core:

- `iskander-server`: Arrow Flight transport, CLI startup, bootstrap/config loading, profiling sink, and shutdown.
- `iskander-backends`: ONNX Runtime, SafeTensors artifact support, and external worker backend adapters.
- `examples` and `benchmarks`: clients and UX validation.

Rules:

- Domain modules must not depend on `tonic`, `arrow-flight`, `ort`, filesystem layout, or Tokio networking.
- Ports define behavior needed by the application; adapters implement ports.
- Application services can depend on domain and ports, but not on concrete transport or backend crates.
- Adapters can depend on core and external libraries, and they perform conversion at the boundary.

## Runtime Flow

`iskander-server` uses an object-first composition root: `Iskander`. It is responsible for composing:
- loaded `AppConfig`
- `BackendRegistry` built from backend adapters
- `InferenceEngine` from `iskander-core::application`
- `InferenceFlightService` transport adapter

`main.rs` is intentionally thin and calls:

```text
load_config -> Iskander::from_config -> Iskander::serve
```

The main runtime path is:

```text
FlightDescriptor(model_name)
  -> stateful FlightDataDecoder
  -> RecordBatch
  -> compiled schema validator
  -> InferenceEngine scheduler-wait timeout boundary
  -> backend execution plan
  -> RecordBatch response
  -> stateful FlightDataEncoder
```

`DoExchange` supports long-lived streams. A client can send a schema once and then multiple `RecordBatch` values on the same stream. The server decodes and responds batch-by-batch. This reduces Flight schema/stream setup overhead, but the current MVP still calls the backend once per decoded `RecordBatch`.

`get_schema` acts as a lightweight contract discovery endpoint. `FlightDescriptor.for_path(model, "input")` returns the Arrow input schema, and `FlightDescriptor.for_path(model, "output")` returns the Arrow output schema.

## Model Manifest

For ONNX models, the default path is to infer the Arrow-facing `ModelSchema` from ONNX Runtime input/output metadata at model load time. This covers the common case where the graph exposes simple tensor inputs and outputs and the Arrow contract mirrors those tensors.

When you need a stricter public contract, the server can still load an Arrow schema manifest from config (`schema_path`) or from a sidecar file next to the ONNX artifact (`<model>.arrow.toml`). This manifest overrides the inferred shape/type contract and is used to compile backend execution plans at model load time.

Example:

```toml
model_name = "privacy-filter"
version = "q4f16-s128"

[[inputs]]
name = "input_ids"
dtype = "I64"
shape = [128]
required = true

[[inputs]]
name = "attention_mask"
dtype = "I64"
shape = [128]
required = true

[[outputs]]
name = "logits"
dtype = "F32"
shape = [128, 33]
```

This keeps the serving contract explicit and stable. ONNX Runtime still owns model execution, hardware providers, graph optimization, and device transfers.

`InferenceEngine` is intentionally simple in the MVP. One decoded batch maps to one backend call, validation runs before inference, and backend execution is wrapped in an async wait timeout. For ONNX, the backend also passes a matching ORT `RunOptions::terminate()` timer into ONNX Runtime. Future work can add stream coalescing, dynamic batching, queues, priority, per-model concurrency, and backpressure without changing backend contracts.

Backends live in `iskander-backends`. ONNX Runtime is the first real runtime backend and delegates hardware acceleration to ORT execution providers. SafeTensors is artifact metadata support, while Torch/Python models should run behind external worker processes.

## Diagram Notes

The binary config path is now the primary startup path. It reads TOML config, optional schema overrides, and ONNX model metadata, then builds the same `AppConfig`, `ModelSchema`, `BackendRegistry`, `InferenceEngine`, and Arrow Flight service.

The inference request path stays in Rust after startup. The Flight layer decodes Arrow IPC payloads into `RecordBatch` values, `InferenceEngine` validates schema and limits, and the backend runs ONNX Runtime on Tokio's blocking pool. Responses are materialized as Arrow `RecordBatch` values and encoded back to FlightData. The request sequence diagram also shows the error path: registry, validation, limit, and backend failures are converted into typed `InferenceError` values and then mapped to gRPC statuses.
