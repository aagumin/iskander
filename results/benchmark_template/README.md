# Benchmark Result Templates

This directory defines the canonical output format for benchmark results recorded under [BENCHMARK.md](/Users/arsengumin/projects/iskander/BENCHMARK.md).

Files:

- `sut_inventory.csv`: one row per system under test configuration
- `runs.csv`: one row per measured run or repeated run
- `summary_template.md`: human-readable benchmark report template

Recommended workflow:

1. Copy this directory to a timestamped results directory.
2. Fill `sut_inventory.csv` before running the benchmark.
3. Append one row to `runs.csv` per measured run.
4. Write the narrative report from `summary_template.md`.
5. Keep raw client artifacts such as Locust summaries, profiler outputs, and server logs рядом with the copied result directory.

Suggested directory naming:

- `results/benchmarks/YYYY-MM-DD-matched-baseline/`
- `results/benchmarks/YYYY-MM-DD-arrow-native-streaming/`
- `results/benchmarks/YYYY-MM-DD-triton-scale-out/`

Do not mix Layer A matched-baseline runs and Layer B native-strength runs in the same result set.
