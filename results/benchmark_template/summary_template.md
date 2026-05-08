# Benchmark Report: <title>

## Scope

- Date:
- Operator:
- Benchmark layer: `Layer A matched baseline` or `Layer B native-strength scaling`
- Transport mode: `protocol-parity` or `native transport`
- Model: `movielens-two-tower`
- Batch size:
- Goal:

## Environment

- Server host:
- Load-generator host:
- CPU model:
- Physical cores:
- RAM:
- OS:
- Rust version:
- Python version:
- ONNX Runtime version:
- Triton version:
- MLServer version:

## SUT Matrix

List the systems included in this report:

- `iskander-flight`
- `iskander-oip`
- `rust-oip-ort`
- `triton-ort`
- `mlserver-ort`

Reference the exact rows from `sut_inventory.csv`.

## Methodology

Reference: [BENCHMARK.md](/Users/arsengumin/projects/iskander/BENCHMARK.md)

State the exact protocol used:

- CPU budget per SUT:
- Load-generator CPU budget:
- Offered-load model:
- Warmup duration:
- Measure duration:
- Repeat count:
- Connection counts tested:
- Rate ladder tested:

## Correctness Check

- Output names verified:
- Output shapes verified:
- Numeric parity spot-check performed:
- Any deviations:

## Results

### Connection Fan-In

Summarize:

- p50/p95/p99 latency by connection count
- errors by connection count
- CPU and RSS behavior

### Rate Sweep

Summarize:

- achieved req/s
- achieved rows/s
- p50/p95/p99/p99.9
- server CPU
- RSS

### Saturation

Summarize:

- max stable offered rate
- max stable achieved req/s
- failure mode after saturation

## Client Validity

- Was the client CPU-saturated:
- Was the offered rate achieved:
- Any signs of load-generator bottleneck:
- Were any runs excluded:

## Interpretation

Separate these conclusions:

1. Transport effect
2. Server-shell effect
3. Product-level effect

Do not make claims that exceed the validated layer and transport mode.

## Raw Artifacts

- `runs.csv`
- `sut_inventory.csv`
- client logs:
- server logs:
- profiles:
- extra notes:
