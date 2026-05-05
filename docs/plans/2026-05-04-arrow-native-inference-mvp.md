# Arrow Native Inference MVP Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Build an experimental Rust workspace for an Arrow Flight inference server with schema validation, security limits, pluggable backends, and a complete mock backend.

**Architecture:** The core crate owns typed model contracts, validation, limits, errors, config, metrics, and the backend registry. Backend implementations live in a separate crate. The server crate handles Arrow Flight transport, request scheduling, timeout boundaries, tracing, and CLI wiring.

**Tech Stack:** Rust stable, Tokio, tonic, Apache Arrow, Arrow Flight, async-trait, tracing, thiserror, serde, toml, clap.

### Task 1: Core Tests

**Files:**
- Create: `tests/schema_validation.rs`
- Create: `tests/security_limits.rs`

**Steps:**
1. Write tests for required columns, unknown columns, dtype mismatch, row limits, byte limits, fixed-size lists, and config defaults.
2. Run `cargo test --tests` and verify the tests fail because the workspace is not implemented yet.
3. Implement `iskander-core` types and validators.
4. Re-run tests until the core tests pass.

### Task 2: Backend Tests

**Files:**
- Create: `tests/mock_backend.rs`

**Steps:**
1. Write tests for mock backend row count, score column, fixed-size embedding output, empty batches, and registry model-not-found behavior.
2. Run targeted tests and verify missing API failures.
3. Implement `iskander-backends` and registry support.
4. Re-run targeted tests until green.

### Task 3: Server Flow

**Files:**
- Create: `tests/flight_smoke.rs`
- Create: `crates/iskander-server/src/scheduler.rs`
- Create: `crates/iskander-server/src/flight.rs`

**Steps:**
1. Write a smoke test for scheduler-mediated inference.
2. Implement timeout-wrapped inference and typed error propagation.
3. Implement Arrow Flight service skeleton with DoExchange batch decode/encode.
4. Re-run tests and fix compile/runtime issues.

### Task 4: CLI, Docs, Examples

**Files:**
- Create README, docs, Python examples, and Rust examples listed in the prompt.

**Steps:**
1. Document positioning, architecture, memory model, schema contracts, backend interface, and security.
2. Add CLI config parsing and mock model bootstrap.
3. Run `cargo fmt`, `cargo test --workspace --all-features`, and `cargo test --workspace`.
