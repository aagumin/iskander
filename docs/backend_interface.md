# Backend Interface

Backends implement:

```rust
#[async_trait::async_trait]
pub trait InferenceBackend: Send + Sync + 'static {
    fn kind(&self) -> BackendKind;
    fn name(&self) -> &str;
    fn schema(&self) -> &ModelSchema;
    async fn infer(&self, request: InferenceRequest) -> Result<InferenceResponse, InferenceError>;
}
```

Lifecycle is intentionally minimal. A backend is constructed with its model artifacts and schema, registered by model name, then called with one validated `RecordBatch` at a time.

The preferred production path is manifest-first: load the model artifact plus an Arrow schema manifest, compile the backend execution plan once, then serve batches against that plan. Runtime inference should not rediscover column indexes, output fields, or tensor shapes on every request.

Errors are typed as schema, limit, backend, model-not-found, unsupported-backend, or internal failures. Transport layers map these to gRPC status codes.

The ONNX backend uses `ort 2.0.0-rc.12` and is the first real in-process runtime backend. It loads an ONNX Runtime session, exposes model IO schema from `Session::inputs()` and `Session::outputs()` when no manifest is present, converts Arrow columns to ONNX tensors, runs inference, and converts ONNX outputs back to Arrow.

The ORT call itself is synchronous native work, so the backend runs it inside `tokio::task::spawn_blocking` instead of occupying a Tokio worker thread. The session handle is shared as `Arc<Mutex<Session>>`, which serializes calls per loaded model session in the MVP. The scheduler still applies an async wait timeout; for ONNX, that same timeout is also passed into an ORT `RunOptions` timer which calls `RunOptions::terminate()`. ORT termination is cooperative: it asks ONNX Runtime to stop graph execution, but it is not a hard process kill and should not be treated as sandboxing.

When a model manifest is present, the ONNX backend uses it as the Arrow-facing contract and compiles an `OnnxExecutionPlan` at load time:

- input names and preferred Arrow column indexes;
- tensor dtype and fixed-size-list shape expectations;
- output tensor shapes and per-row element counts;
- reusable output Arrow schema;
- preallocation plans for known `float32` outputs.

The manifest can be configured explicitly:

```toml
[[models]]
name = "dynamic-mlp"
backend = "onnx"
path = "models/dynamic-mlp.onnx"
schema_path = "models/dynamic-mlp.arrow.toml"
```

If `schema_path` is omitted, the server checks for `<model>.arrow.toml` next to the ONNX file.

Current ONNX backend scope:

- `Float32` scalar input/output columns as tensors shaped `[batch]`.
- `fixed_size_list<float32>[N]` input/output columns as tensors shaped `[batch, N]`.
- `Int64` scalar and `fixed_size_list<int64>[N]` inputs for tokenized transformer-style models.
- Borrowed input fast path for non-null Arrow primitive/fixed-size-list buffers using `ort::value::TensorRef::from_array_view`; nullable inputs fall back to copy-and-null-substitution.
- Preallocated `Float32` output tensors for known output shapes using ONNX Runtime `IoBinding`; final Arrow output materialization still copies from ORT output data.
- Execution providers configured by model config, currently `cpu`, `cuda`, `tensorrt`, `coreml`, `openvino`, and `xnnpack`.
- ORT session controls for intra/inter threads, graph optimization level, parallel execution, and memory pattern.
- Scheduler wait timeout plus cooperative ORT `RunOptions::terminate()` for long-running calls.
- Arrow Flight `get_schema` support for input/output contract discovery.

Expanded dtype and tensor-rank support should be added incrementally with tests.

SafeTensors support is artifact-oriented. It can load metadata and tensor inventory, but it is not an inference runtime.

Torch support should start as an external worker connected over Unix socket, gRPC, or Arrow IPC. Keeping PyTorch out of the Rust core avoids heavy runtime coupling, C++ ABI issues, CUDA/toolchain friction, and improves reliability through process isolation.

Pickle, scikit-learn, and arbitrary Python models should follow the same external-process principle. Mosec uses a Rust coordination/web layer with Python worker processes, IPC over Unix sockets, dynamic batching, and pickle as the default Python IPC serialization. This project should adopt that boundary as a future `python-worker` backend instead of loading pickle inside Rust core.
