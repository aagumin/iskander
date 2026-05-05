# Complex IO Benchmark Result

This result captures a local `complex-io` run comparing Iskander over Arrow Flight, NVIDIA Triton over gRPC, and Seldon MLServer over gRPC.

## Command

```bash
uv run benchmarks/onnx-serving/scripts/run_profiles.py \
  --workload complex-io \
  --targets arrow-flight,triton-grpc,mlserver-grpc \
  --batch-sizes 1,8,16,32,64,128 \
  --concurrencies 4 \
  --requests 1000 --warmup 100 --repeats 3 \
  --input-mode random --seed 42
```

Run result: `54` benchmark runs, `0` errors.

## Workload

`complex-io` is a synthetic ONNX graph with multiple inputs and outputs:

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

For Iskander, these tensors are represented as Arrow `fixed_size_list` columns. This stresses mixed `float32` / `int64` conversion, multiple input columns, a flattened rank-3 tensor column, and multiple outputs.

## Median Results

Values below are the median row for each target/batch across the 3 repeats printed by `run_profiles.py`.

| target | batch | conc | request_rps | item_throughput_per_s | mean_ms | p50_ms | p95_ms | p99_ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| arrow-flight | 1 | 4 | 6,552.092 | 6,552.092 | 0.581 | 0.559 | 0.799 | 0.927 |
| triton-grpc | 1 | 4 | 6,385.931 | 6,385.931 | 0.572 | 0.555 | 0.692 | 0.792 |
| mlserver-grpc | 1 | 4 | 5,845.992 | 5,845.992 | 0.643 | 0.628 | 0.730 | 0.981 |
| arrow-flight | 8 | 4 | 6,450.753 | 51,606.022 | 0.594 | 0.577 | 0.822 | 0.945 |
| triton-grpc | 8 | 4 | 6,089.108 | 48,712.864 | 0.582 | 0.566 | 0.727 | 0.861 |
| mlserver-grpc | 8 | 4 | 4,893.738 | 39,149.901 | 0.768 | 0.756 | 0.847 | 1.031 |
| arrow-flight | 16 | 4 | 6,066.417 | 97,062.667 | 0.633 | 0.622 | 0.868 | 1.017 |
| triton-grpc | 16 | 4 | 5,420.813 | 86,733.012 | 0.625 | 0.601 | 0.768 | 1.031 |
| mlserver-grpc | 16 | 4 | 4,194.519 | 67,112.311 | 0.895 | 0.870 | 0.973 | 1.115 |
| arrow-flight | 32 | 4 | 5,914.159 | 189,253.086 | 0.650 | 0.639 | 0.873 | 1.034 |
| triton-grpc | 32 | 4 | 4,883.271 | 156,264.688 | 0.686 | 0.669 | 0.843 | 0.974 |
| mlserver-grpc | 32 | 4 | 3,355.041 | 107,361.309 | 1.131 | 1.118 | 1.233 | 1.393 |
| arrow-flight | 64 | 4 | 5,782.347 | 370,070.187 | 0.667 | 0.660 | 0.889 | 0.989 |
| triton-grpc | 64 | 4 | 3,875.774 | 248,049.517 | 0.889 | 0.855 | 1.144 | 1.683 |
| mlserver-grpc | 64 | 4 | 2,302.670 | 147,370.912 | 1.669 | 1.655 | 1.792 | 1.959 |
| arrow-flight | 128 | 4 | 5,525.279 | 707,235.719 | 0.700 | 0.691 | 0.915 | 1.038 |
| triton-grpc | 128 | 4 | 2,578.176 | 330,006.590 | 1.397 | 1.370 | 1.831 | 2.433 |
| mlserver-grpc | 128 | 4 | 1,391.529 | 178,115.765 | 2.782 | 2.799 | 2.932 | 3.008 |

## Paired Ratios

These are the paired ratios printed by `run_profiles.py`.

| batch | conc | target | target rps / Arrow | Arrow mean / target mean | Arrow p95 / target p95 |
| ---: | ---: | --- | ---: | ---: | ---: |
| 1 | 4 | mlserver-grpc | 0.892 | 0.906 | 1.087 |
| 1 | 4 | triton-grpc | 0.967 | 1.009 | 1.145 |
| 8 | 4 | mlserver-grpc | 0.766 | 0.778 | 0.997 |
| 8 | 4 | triton-grpc | 0.953 | 1.028 | 1.144 |
| 16 | 4 | mlserver-grpc | 0.690 | 0.705 | 0.867 |
| 16 | 4 | triton-grpc | 0.917 | 1.044 | 1.144 |
| 32 | 4 | mlserver-grpc | 0.566 | 0.572 | 0.711 |
| 32 | 4 | triton-grpc | 0.839 | 0.965 | 1.093 |
| 64 | 4 | mlserver-grpc | 0.392 | 0.394 | 0.493 |
| 64 | 4 | triton-grpc | 0.662 | 0.739 | 0.773 |
| 128 | 4 | mlserver-grpc | 0.257 | 0.257 | 0.310 |
| 128 | 4 | triton-grpc | 0.477 | 0.508 | 0.471 |

## Interpretation

- Arrow Flight has the highest request throughput at every batch size in this run.
- Triton has slightly lower mean and p95 latency at very small batches (`1`, `8`, `16`), even when Arrow has higher request throughput.
- Arrow Flight starts winning latency clearly from batch `32` onward, and the advantage grows at batch `64` and `128`.
- MLServer is consistently slower than both Iskander and Triton for this ONNX workload.
- This result is specific to local CPU execution, `complex-io`, random synthetic payloads, and concurrency `4`. Re-run in the deployment topology before making capacity decisions.
