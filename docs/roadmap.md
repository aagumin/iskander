# Roadmap

## MVP

- Arrow Flight DoExchange skeleton.
- Schema validation and security limits.
- ONNX Runtime backend.
- Scheduler wait timeout and cooperative ONNX Runtime cancellation.
- Typed errors.
- README, docs, examples, and tests.

## Near Term

- Stream coalescing: merge compatible batches from one `DoExchange` stream before backend execution.
- Dynamic batching across streams with explicit latency and queue limits.
- Expand ONNX Runtime dtype and rank support beyond Float32 scalar/rank-2 tensors.
- Reduce ONNX output materialization copies where `ort` ownership APIs allow it.
- SafeTensors metadata CLI.
- Metrics exporter integration.
- Python client compatibility tests.
- Benchmark reporting for local and Kubernetes runs.

## Later

- Backpressure and queueing.
- Per-model concurrency limits.
- Copy-count instrumentation.
- TLS/mTLS and auth.
- External Torch worker protocol.
- Mosec-style Python worker protocol for pickle/sklearn models.
- Benchmark suite.
