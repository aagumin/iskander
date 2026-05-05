# Architecture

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

`iskander-core` owns contracts: model schemas, typed errors, validation, limits, config, metrics events, and the backend trait. This keeps transport code from leaking into backend code.

## Runtime Flow

The main runtime path is:

```text
FlightDescriptor(model_name)
  -> stateful FlightDataDecoder
  -> RecordBatch
  -> compiled schema validator
  -> BatchScheduler scheduler-wait timeout boundary
  -> backend execution plan
  -> RecordBatch response
  -> stateful FlightDataEncoder
```

`DoExchange` supports long-lived streams. A client can send a schema once and then multiple `RecordBatch` values on the same stream. The server decodes and responds batch-by-batch. This reduces Flight schema/stream setup overhead, but the current MVP still calls the backend once per decoded `RecordBatch`.

`get_schema` acts as a lightweight contract discovery endpoint. `FlightDescriptor.for_path(model, "input")` returns the Arrow input schema, and `FlightDescriptor.for_path(model, "output")` returns the Arrow output schema.

## Model Manifest

For ONNX models, the server can load an Arrow schema manifest from config (`schema_path`) or from a sidecar file next to the ONNX artifact (`<model>.arrow.toml`). This manifest defines the Arrow-facing input/output schema and is used to compile backend execution plans at model load time.

Example:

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

This keeps the serving contract explicit and stable. ONNX Runtime still owns model execution, hardware providers, graph optimization, and device transfers.

`BatchScheduler` is intentionally simple in the MVP. One decoded batch maps to one backend call, validation runs before inference, and backend execution is wrapped in a scheduler wait timeout. For ONNX, the backend also passes a matching ORT `RunOptions::terminate()` timer into ONNX Runtime. Future work can add stream coalescing, dynamic batching, queues, priority, per-model concurrency, and backpressure without changing backend contracts.

Backends live in `iskander-backends`. ONNX Runtime is the first real runtime backend and delegates hardware acceleration to ORT execution providers. SafeTensors is artifact metadata support, while Torch/Python models should run behind external worker processes.
