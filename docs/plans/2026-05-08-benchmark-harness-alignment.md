# Benchmark Harness Alignment Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Align the existing Locust benchmark harnesses with the repository benchmark methodology and result format so each run can emit standard metadata and append rows compatible with `results/benchmark_template/runs.csv`.

**Architecture:** Extend the shared high-resolution reporting layer with benchmark metadata, CSV-row serialization, and append-to-results support. Then wire the Arrow Flight, Iskander OIP, MLServer, and Triton Locust harnesses to accept the same benchmark CLI/env metadata and emit the same JSON/CSV outputs.

**Tech Stack:** Python, Locust, shared benchmark reporting utilities, pytest.

### Task 1: Add failing tests for standardized reporting output

**Files:**
- Modify: `benchmarks/locust_arrow_flight/tests/test_reporting.py`

**Step 1: Write failing tests**

Cover:
- benchmark metadata serialization into JSON
- CSV row serialization matching `results/benchmark_template/runs.csv`
- append helper that creates parent directories and writes headers

**Step 2: Run test to verify it fails**

Run: `uv run --with pytest --python 3.12 python -m pytest benchmarks/locust_arrow_flight/tests/test_reporting.py -q`

Expected: FAIL because the shared reporting layer does not support benchmark metadata or CSV export yet.

### Task 2: Implement shared benchmark reporting primitives

**Files:**
- Modify: `benchmarks/locust_arrow_flight/reporting.py`

**Step 1: Add benchmark metadata types**

Represent the fields needed by `results/benchmark_template/runs.csv`.

**Step 2: Add CSV-row and append helpers**

Write helpers that:
- merge benchmark metadata with the measured summary
- append standard rows to a CSV file
- create directories automatically

**Step 3: Run tests**

Run: `uv run --with pytest --python 3.12 python -m pytest benchmarks/locust_arrow_flight/tests/test_reporting.py -q`

Expected: PASS.

### Task 3: Wire all Locust harnesses to the standard metadata contract

**Files:**
- Modify: `benchmarks/locust_arrow_flight/locustfile.py`
- Modify: `benchmarks/locust_iskander_oip_grpc/locustfile.py`
- Modify: `benchmarks/locust_mlserver_grpc/locustfile.py`
- Modify: `benchmarks/locust_triton_grpc/locustfile.py`

**Step 1: Add shared CLI/env benchmark metadata arguments**

Support fields such as:
- `--benchmark-report-id`
- `--benchmark-layer`
- `--benchmark-phase`
- `--benchmark-repeat-index`
- `--benchmark-offered-rate-rps`
- `--benchmark-connection-count`
- `--benchmark-runs-csv`
- `--benchmark-valid-run`

**Step 2: Populate metadata from Locust and harness config**

At test stop, write:
- existing high-resolution JSON summary
- standard CSV row(s) for `runs.csv`

**Step 3: Keep request-specific context intact**

Do not break the existing high-resolution console summary or JSON output.

### Task 4: Update docs and verify all harnesses

**Files:**
- Modify: `benchmarks/locust_arrow_flight/README.md`
- Modify: `benchmarks/locust_iskander_oip_grpc/README.md`
- Modify: `benchmarks/locust_mlserver_grpc/README.md`
- Modify: `benchmarks/locust_triton_grpc/README.md`
- Modify: `BENCHMARK.md`

**Step 1: Document the new benchmark metadata flags**

Explain how to emit rows compatible with `results/benchmark_template/runs.csv`.

**Step 2: Verify**

Run:
- `uv run --with pytest --python 3.12 python -m pytest benchmarks/locust_arrow_flight/tests/test_reporting.py -q`
- `uv run --with pytest --with mlserver --python 3.12 python -m pytest benchmarks/locust_arrow_flight/tests/test_support.py benchmarks/locust_iskander_oip_grpc/tests/test_support.py benchmarks/locust_mlserver_grpc/tests/test_support.py benchmarks/locust_triton_grpc/tests/test_support.py -q`
- `uv run benchmarks/locust_arrow_flight/run_locust.py --list`
- `uv run benchmarks/locust_iskander_oip_grpc/run_locust.py --list`
- `uv run benchmarks/locust_mlserver_grpc/run_locust.py --list`
- `uv run benchmarks/locust_triton_grpc/run_locust.py --list`

Expected: PASS and each harness still exposes its Locust user class.
