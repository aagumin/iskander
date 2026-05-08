# Benchmark Methodology

This document defines the reference load-testing methodology for comparing Iskander against:

- Iskander over Arrow Flight with ONNX Runtime
- Iskander over Open Inference Protocol v2 gRPC with ONNX Runtime
- A minimal Rust OIP v2 gRPC server with ONNX Runtime
- Triton with ONNX Runtime over gRPC
- Seldon MLServer with ONNX Runtime over gRPC

The purpose of this methodology is to evaluate whether Iskander's Arrow Flight and Arrow-native data path provide a measurable advantage beyond "the server is written in Rust".

This document is normative for future benchmark implementation and result interpretation.

## Goal

The benchmark protocol is designed to answer three separate questions:

1. Does Arrow Flight improve the request data path versus OIP v2 unary gRPC when the backend runtime is otherwise the same?
2. How much overhead does the Iskander server shell add compared with a minimal Rust gRPC + ONNX Runtime server?
3. How does Iskander compare with Triton and MLServer under the same CPU budget and the same ONNX model?

## Non-Goals

This protocol does not attempt to prove:

- absolute production throughput for any server
- GPU serving behavior
- distributed cluster behavior
- dynamic batching quality
- cross-model generalization from one model to all models

This protocol is CPU-only and focused on one inference node receiving requests from many client replicas.

## Core Principle

The benchmark must compare servers under the same backend and CPU budget before comparing product-specific scaling features.

The primary comparison is not:

- "which client harness can push more req/s from one Python process"

The primary comparison is:

- "at the same offered load and the same server CPU budget, how do latency, errors, and efficiency differ"

## Benchmark Layers

The benchmark suite has two layers.

### Layer A: Matched Baseline

This is the main comparison and the one that validates or falsifies the Arrow Flight hypothesis.

Rules:

- CPU-only
- same ONNX model artifact
- same input pattern
- same batch size
- same ONNX Runtime settings
- same server CPU budget
- no extra scale-out knobs unique to one server

### Layer B: Native-Strength Scaling

This is secondary and is not used to prove the Arrow Flight hypothesis.

Examples:

- Triton with multiple model instances
- MLServer with worker pool tuning
- any future Iskander transport or scheduler scaling knobs

These runs are useful for product tuning, but they must be reported separately from Layer A.

## System Under Test Matrix

Layer A must cover these SUTs:

1. Iskander Arrow Flight + ONNX Runtime
2. Iskander OIP v2 gRPC + ONNX Runtime
3. Minimal Rust OIP v2 gRPC + ONNX Runtime
4. Triton + ONNX Runtime + gRPC
5. MLServer + ONNX Runtime + gRPC

## Shared Model And Runtime Configuration

For matched-baseline runs, all SUTs must use the same model and equivalent ORT settings.

### Model

- Model: `movielens-two-tower`
- Artifact: `devmodels/movielens_two_tower/artifacts/two_tower.onnx`
- Input pattern:
  - `user_id: int64`
  - `movie_id: int64`
- Default benchmark batch size: `128`

### ORT Configuration

Matched-baseline ORT settings:

- CPU execution provider only
- `intra_op_num_threads = 4`
- `inter_op_num_threads = 1`
- sequential execution
- maximum graph optimization
- memory pattern enabled

If a server cannot express these knobs with identical names, use the closest semantically equivalent configuration and document the mapping.

## CPU Budget And Isolation

Each server under test must receive the same total CPU budget.

Recommended baseline:

- SUT CPU budget: `4 physical cores`
- Load generator CPU budget: separate `4-8 physical cores`

Important rule:

- Do not allocate "4 cores for the server plus 4 more for ONNX Runtime" when ORT runs inside the same server process or node.

ORT thread pools live inside the SUT budget. Otherwise the comparison is invalid due to CPU oversubscription.

### Isolation Rules

- Pin each SUT to the same number of physical cores.
- Keep the load generator on different cores from the SUT.
- Prefer separate machines for load generation and serving.
- If the load generator shares the same host and competes for the same cores as the SUT, that run is exploratory only and not part of the final comparison.

## Transport Modes

Two transport modes must be distinguished clearly.

### Protocol-Parity Mode

Use this as the main cross-server comparison.

Definition:

- one request contains one batch
- one backend inference call per request

Examples:

- Arrow Flight: one `DoExchange` carrying one `RecordBatch`
- OIP v2 gRPC: one unary `ModelInfer`

This mode is the baseline for comparing Iskander Arrow Flight against OIP v2 gRPC servers.

### Native Transport Mode

Use this as a secondary experiment for Arrow-native strengths.

Definition:

- one transport session may carry many batches

Example:

- Arrow Flight persistent stream with many `RecordBatch` messages over one `DoExchange`

This mode is useful but must not be compared directly against unary OIP v2 as if it were the same transport pattern.

## Load Generation Requirements

### Preferred Model

Final comparison runs should use an open-loop fixed-rate generator.

Reason:

- closed-loop clients hide queueing effects
- client latency feeds back into request rate
- coordinated omission becomes a problem
- Python client bottlenecks distort transport comparisons

### Practical Rule

- Use the repository's open-loop fixed-rate Rust generator for both exploratory and publishable runs.
- Do not use closed-loop client numbers as the final proof of transport superiority.
- Use an open-loop fixed-rate load generator for final comparisons.

Repository reference implementation:

- `cargo run --release -p iskander-bench -- ...`
- `iskander-bench` is the repository's canonical publishable harness for `Flight DoExchange` and OIP v2 `ModelInfer`

## Phases Of Testing

### Phase 0: Correctness

Before any load test:

- verify that all SUTs return the same output shapes
- verify that numeric outputs are comparable within expected tolerance
- verify that the same input pattern is used everywhere

No performance result is valid without correctness parity first.

### Phase 1: Connection Fan-In Test

Purpose:

- understand how one inference node behaves under many client connections

Configuration:

- fixed low offered load, such as `500 req/s`
- vary only the number of open client connections

Recommended connection levels:

- `1`
- `8`
- `32`
- `128`
- `512`

Measure:

- p50, p95, p99 latency
- error rate
- server CPU
- RSS
- open connections

This phase isolates connection-management behavior from raw throughput saturation.

### Phase 2: Rate Sweep Test

This is the primary comparison phase.

Purpose:

- compare latency and efficiency at equal offered load

Configuration per step:

- warmup: `30s`
- measure: `90s`
- repeats: `3`

Recommended offered-rate ladder:

- `500 req/s`
- `1000 req/s`
- `2000 req/s`
- `3000 req/s`
- `4000 req/s`
- `6000 req/s`
- `8000 req/s`

Extend upward only if all SUTs remain stable and the load generator is not the bottleneck.

### Phase 3: Saturation Test

Purpose:

- find each SUT's maximum stable throughput

This is not the main latency-comparison phase.

It answers:

- how far can this server scale before queueing collapse or error growth

Stability criteria:

- near-zero errors
- no runaway tail latency growth
- no obvious memory blow-up
- offered load is actually achieved by the generator

## Metrics

### Primary Metrics

- achieved `req/s`
- achieved `rows/s`
- p50 latency
- p95 latency
- p99 latency
- p99.9 latency
- error rate
- total server CPU
- per-core CPU utilization
- RSS / resident memory

### Secondary Metrics

- client CPU
- request bytes per second
- response bytes per second
- context switches
- open connection count
- transport error types

### Important Warning About Bytes

Do not compare bandwidth numbers unless they are measured the same way.

For example:

- Arrow `RecordBatch.nbytes`
- protobuf `ByteSize()`

These are not directly equivalent measures. If bandwidth is reported, define the measurement method explicitly and use the same method across all SUTs when possible.

## Success Criteria For The Arrow Flight Hypothesis

The Arrow Flight hypothesis is supported only if Iskander Arrow Flight shows an advantage under the matched baseline.

Evidence should look like one or more of:

- lower server CPU at the same offered load
- lower p95 or p99 latency at the same offered load
- higher stable throughput before tail collapse
- better behavior as connection count rises

It is not enough to show:

- a lower client-side latency when the server is under-driven
- a higher req/s from one client harness that scales differently

## Fairness Rules

These rules are mandatory.

1. Same CPU budget for every SUT.
2. Same ONNX artifact for every SUT.
3. Same batch size and input pattern for every SUT.
4. Same ORT settings for every SUT.
5. Same warmup and measurement windows for every SUT.
6. Same offered-load schedule for every SUT.
7. Client must not share the SUT CPU budget.
8. Client bottlenecks must be measured and reported.
9. Layer A and Layer B results must never be mixed.
10. Protocol-parity mode and native transport mode must never be mixed.

## Recommended Run Matrix

The minimum publishable comparison set is:

### Matched Baseline

- Connection fan-in test for all five SUTs
- Rate sweep test for all five SUTs
- Saturation test for all five SUTs

### Optional Native-Strength Extensions

- Arrow Flight persistent-stream mode
- Triton multi-instance mode
- MLServer worker-pool mode

These must be reported in a separate section.

## Reporting Format

Every benchmark report should include:

### Environment

- CPU model
- number of physical cores
- RAM size
- OS version
- Rust version
- Python version
- ORT version
- Triton version
- MLServer version

### SUT Configuration

- exact config file or command line
- exact CPU pinning or container limits
- exact ORT settings
- model artifact path and checksum if possible

### Load Generator Configuration

- tool name and version
- open-loop or closed-loop
- worker count
- connection count
- rate schedule
- warmup and measure durations

### Results

- one table per phase
- one row per SUT per offered-load level
- medians or means across the `3` repeated runs
- variance or min/max across repeats

### Interpretation

- separate statements about transport effects from statements about runtime effects
- explicitly note any run that was client-limited
- explicitly note any run that was exploratory rather than publishable

## Invalid Result Conditions

A run must not be used as evidence for the final comparison if any of the following happened:

- client CPU saturation before server saturation
- shared CPU budget between load generator and SUT
- non-matching ORT settings
- non-matching batch size
- hidden scale-out knobs enabled for only one SUT
- server correctness mismatch
- transport mode mismatch

## Recommended Immediate Next Step

For this repository, the next benchmark implementation should target:

- Layer A matched baseline
- protocol-parity mode
- `batch_size = 128`
- `4 physical cores` per SUT
- separate client CPU budget
- connection fan-in test
- rate sweep test

This is the smallest protocol that can support defensible claims about whether Arrow Flight improves Iskander's inference-serving data path.

## Runnable Checklist

This section turns the methodology into an operational checklist that can be used for repeated benchmark runs.

### Step 1: Prepare The Model

Generate or refresh the shared `movielens-two-tower` artifact:

```bash
uv run devmodels/movielens_two_tower/train_two_tower.py
```

This must be done before matched-baseline runs if the ONNX artifact is missing or stale.

### Step 2: Reserve CPU Budgets

The benchmark operator must allocate:

- one CPU set for the server under test
- one separate CPU set for the load generator

Recommended baseline:

- SUT cores: `4 physical cores`
- load-generator cores: `4-8 physical cores`

Use platform-specific pinning outside this document as needed.

Examples:

- Linux: `taskset`, `cset`, `docker --cpuset-cpus`, `systemd` CPU affinity
- macOS: use separate machines if possible; otherwise keep the load generator and SUT isolated as much as the platform allows

If the generator and SUT are not isolated, mark the run as exploratory only.

### Step 3: Start Exactly One SUT

Only one server under test should be active during a matched-baseline run.

#### A. Iskander Arrow Flight + OIP gRPC

This launches the same Iskander node that exposes both Arrow Flight and OIP v2 gRPC on the same port.

```bash
cargo run --release -p iskander-server --features onnx -- \
  --config benchmarks/iskander_movielens.toml
```

Matched-baseline runtime settings in `benchmarks/iskander_movielens.toml`:

- `execution_providers = ["cpu"]`
- `intra_threads = 4`
- `inter_threads = 1`
- `optimization_level = "level3"`
- `parallel_execution = false`
- `memory_pattern = true`

#### B. MLServer + OIP v2 gRPC

```bash
uv run benchmarks/mlserver_movielens/run_mlserver.py
```

Matched-baseline assumptions:

- `parallel_workers = 0`
- `CPUExecutionProvider`
- `intra_op_num_threads = 4`
- `inter_op_num_threads = 1`
- sequential execution
- `memory_pattern = true`

#### C. Triton + OIP v2 gRPC

```bash
uv run benchmarks/triton_movielens/run_triton.py
```

Matched-baseline assumptions:

- `backend: "onnxruntime"`
- `instance_group { kind: KIND_CPU count: 1 }`
- `max_batch_size = 0`
- `intra_op_thread_count = 4`
- `inter_op_thread_count = 1`
- sequential execution
- `enable_mem_pattern = 1`

#### D. Minimal Rust OIP v2 gRPC + ORT

This SUT is part of the benchmark target matrix but is not implemented in this repository yet.

When it exists, it must follow the same baseline:

- same ONNX artifact
- same `4-core` CPU budget
- same ORT `4/1` thread settings
- sequential execution
- memory pattern enabled

### Step 4: Choose The Transport Mode

#### Protocol-Parity Mode

Use this for the official cross-SUT comparison.

- Arrow Flight: one `DoExchange` carrying one `RecordBatch`
- OIP v2 gRPC: one unary `ModelInfer`

#### Native Transport Mode

Use this only as an additional Arrow-native experiment.

- Arrow Flight persistent stream with many batches over one `DoExchange`

Do not mix these modes in one comparison table.

### Step 5: Validate Correctness Before Load

Before any benchmark phase:

- verify the server is up
- verify the model is loaded
- send one small request
- verify output names and shapes

Expected `movielens-two-tower` output contract:

- `score`
- `user_embedding`
- `movie_embedding`

### Step 6: Exploratory Range Finding

Use `iskander-bench` first with shorter windows to discover approximate safe ranges for:

- connection counts
- offered rate candidates
- obvious client bottlenecks

These short exploratory runs are useful, but they are not the final evidence for transport claims.

#### Iskander Arrow Flight Exploratory Run

```bash
cargo run --release -p iskander-bench -- \
  --transport flight \
  --endpoint grpc://127.0.0.1:50051 \
  --model-name movielens-two-tower \
  --batch-size 128 \
  --connections 16 \
  --offered-rate-rps 1000 \
  --warmup-seconds 5 \
  --measure-seconds 15
```

#### Iskander OIP v2 gRPC Exploratory Run

```bash
cargo run --release -p iskander-bench -- \
  --transport oip \
  --endpoint 127.0.0.1:50051 \
  --model-name movielens-two-tower \
  --batch-size 128 \
  --connections 16 \
  --offered-rate-rps 1000 \
  --warmup-seconds 5 \
  --measure-seconds 15
```

#### MLServer Exploratory Run

```bash
cargo run --release -p iskander-bench -- \
  --transport oip \
  --endpoint 127.0.0.1:8081 \
  --model-name movielens-two-tower \
  --batch-size 128 \
  --connections 16 \
  --offered-rate-rps 1000 \
  --warmup-seconds 5 \
  --measure-seconds 15 \
  --sut-id mlserver-ort \
  --sut-name "MLServer ORT"
```

#### Triton Exploratory Run

```bash
cargo run --release -p iskander-bench -- \
  --transport oip \
  --endpoint 127.0.0.1:8001 \
  --model-name movielens-two-tower \
  --batch-size 128 \
  --connections 16 \
  --offered-rate-rps 1000 \
  --warmup-seconds 5 \
  --measure-seconds 15 \
  --sut-id triton-ort \
  --sut-name "Triton ORT"
```

### Step 7: Run The Publishable Matched-Baseline Tests

These are the official experiments.

Use the Rust open-loop harness for these runs:

```bash
cargo run --release -p iskander-bench -- --help
```

#### Example: Iskander Flight Rate-Sweep Step

```bash
cargo run --release -p iskander-bench -- \
  --transport flight \
  --endpoint grpc://127.0.0.1:50051 \
  --model-name movielens-two-tower \
  --batch-size 128 \
  --connections 32 \
  --offered-rate-rps 3000 \
  --warmup-seconds 30 \
  --measure-seconds 90 \
  --summary-json results/benchmarks/2026-05-08-matched-baseline/iskander-flight.json \
  --benchmark-runs-csv results/benchmarks/2026-05-08-matched-baseline/runs.csv \
  --benchmark-report-id 2026-05-08-matched-baseline \
  --benchmark-layer matched-baseline \
  --benchmark-phase rate-sweep \
  --benchmark-repeat-index 1
```

#### Example: Iskander OIP Rate-Sweep Step

```bash
cargo run --release -p iskander-bench -- \
  --transport oip \
  --endpoint 127.0.0.1:50051 \
  --model-name movielens-two-tower \
  --batch-size 128 \
  --connections 32 \
  --offered-rate-rps 3000 \
  --warmup-seconds 30 \
  --measure-seconds 90 \
  --summary-json results/benchmarks/2026-05-08-matched-baseline/iskander-oip.json \
  --benchmark-runs-csv results/benchmarks/2026-05-08-matched-baseline/runs.csv \
  --benchmark-report-id 2026-05-08-matched-baseline \
  --benchmark-layer matched-baseline \
  --benchmark-phase rate-sweep \
  --benchmark-repeat-index 1
```

#### A. Connection Fan-In Test

Run at a fixed low offered load.

Recommended:

- offered load: `500 req/s`
- connection counts: `1, 8, 32, 128, 512`
- warmup: `30s`
- measure: `90s`
- repeats: `3`

#### B. Rate Sweep Test

Run at fixed offered-rate steps.

Recommended rate ladder:

- `500 req/s`
- `1000 req/s`
- `2000 req/s`
- `3000 req/s`
- `4000 req/s`
- `6000 req/s`
- `8000 req/s`

Per step:

- warmup: `30s`
- measure: `90s`
- repeats: `3`

#### C. Saturation Test

Run after the rate sweep.

Stop increasing rate when one or more of the following happen:

- p99 latency enters runaway growth
- error rate exceeds `0.1%`
- the generator fails to maintain the target offered load
- the server shows memory instability

### Step 8: Record The Required Metadata

For every run, save:

- SUT name
- transport mode
- exact command line
- exact config file
- CPU affinity or container CPU limits
- ORT settings
- offered rate
- connection count
- warmup duration
- measure duration
- repeat index
- achieved req/s
- achieved rows/s
- p50, p95, p99, p99.9 latency
- error rate
- server CPU
- server RSS
- client CPU

### Step 9: Reject Invalid Runs

Discard any run from the final comparison if:

- the load generator was the bottleneck
- the load generator shared the SUT CPU budget
- ORT settings diverged from the matched baseline
- batch size differed
- the protocol mode differed
- server correctness was not revalidated

### Step 10: Interpret Results In The Correct Order

Use this order when reading the results:

1. Check correctness parity.
2. Check that the run was not client-limited.
3. Compare latency at the same offered load.
4. Compare server CPU at the same offered load.
5. Compare stable throughput ceilings only after the above.

Do not claim:

- "Arrow Flight is faster"

unless the claim is supported under matched-baseline conditions with equal offered load and equal CPU budget.

## Result Templates

Use the repository templates in `results/benchmark_template` when recording benchmark runs:

- [README.md](/Users/arsengumin/projects/iskander/results/benchmark_template/README.md)
- [summary_template.md](/Users/arsengumin/projects/iskander/results/benchmark_template/summary_template.md)
- [runs.csv](/Users/arsengumin/projects/iskander/results/benchmark_template/runs.csv)
- [sut_inventory.csv](/Users/arsengumin/projects/iskander/results/benchmark_template/sut_inventory.csv)

Rules:

- `sut_inventory.csv` describes the exact SUT build, config, CPU budget, and runtime settings.
- `runs.csv` stores one row per measured run or repeated run.
- `summary_template.md` is the human-readable report built from the recorded runs.
- Do not publish benchmark conclusions without both the machine-readable run table and the human-readable summary.

The canonical open-loop harness is [crates/iskander-bench/README.md](/Users/arsengumin/projects/iskander/crates/iskander-bench/README.md).
