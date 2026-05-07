# Iskander Object Bootstrap Refactor Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Refactor `iskander-server` so the top-level runtime is an explicit `Iskander` object that composes config, backend registry, inference engine, and Arrow Flight server instead of scattering startup and wiring across free functions.

**Architecture:** Introduce a first-class `Iskander` façade in `iskander-server` as the composition root. Keep `flight.rs` as a thin Arrow Flight adapter, move scheduler/use-case logic into `iskander-core::application`, and demote bootstrap/config loading into narrow helper modules. `main.rs` should become a small CLI entrypoint that builds `Iskander` and calls `.serve()`.

**Tech Stack:** Rust, Tokio, tonic, `arrow-flight`, `ort`, `thiserror`, `tracing`, existing integration tests in `crates/iskander-server/tests`.

### Task 1: Freeze current server shape with bootstrap tests

**Files:**
- Modify: `crates/iskander-server/tests/shutdown.rs`
- Create: `crates/iskander-server/tests/bootstrap.rs`
- Reference: `crates/iskander-server/src/lib.rs`

**Step 1: Write the failing test**

Add a new test file that describes the target API:

```rust
#[tokio::test]
async fn iskander_can_be_built_from_config_without_serving() {
    let config = AppConfig::default();
    let iskander = Iskander::from_config(config, None, 1).await.unwrap();
    assert_eq!(iskander.bound_addr().ip().to_string(), "127.0.0.1");
}
```

Add a second test:

```rust
#[tokio::test]
async fn iskander_exposes_flight_service_before_serve() {
    let config = AppConfig::default();
    let iskander = Iskander::from_config(config, None, 1).await.unwrap();
    let _service = iskander.flight_service();
}
```

**Step 2: Run test to verify it fails**

Run:

```bash
cargo test -p iskander-server --test bootstrap --features onnx
```

Expected: FAIL with missing `Iskander` type / methods.

**Step 3: Add a shutdown contract test**

Add a failing test asserting that `Iskander::serve_with_shutdown(...)` exists and returns when the shutdown future resolves.

**Step 4: Run targeted tests again**

Run:

```bash
cargo test -p iskander-server --test bootstrap --features onnx
```

Expected: FAIL for missing API, not for unrelated compile errors.

**Step 5: Commit**

```bash
git add crates/iskander-server/tests/bootstrap.rs crates/iskander-server/tests/shutdown.rs
git commit -m "test: lock desired iskander bootstrap api"
```

### Task 2: Introduce `Iskander` as the composition root

**Files:**
- Create: `crates/iskander-server/src/iskander.rs`
- Modify: `crates/iskander-server/src/lib.rs`
- Modify: `crates/iskander-server/src/main.rs`
- Reference: `crates/iskander-server/src/flight.rs`

**Step 1: Write the minimal struct and constructor signatures**

Create:

```rust
pub struct Iskander {
    addr: SocketAddr,
    scheduler: Arc<InferenceEngine>,
    flight_service: InferenceFlightService,
}

impl Iskander {
    pub async fn from_config(
        config: AppConfig,
        profile_jsonl: Option<PathBuf>,
        profile_flush_every: usize,
    ) -> Result<Self, InferenceError> { ... }

    pub fn bound_addr(&self) -> SocketAddr { ... }

    pub fn flight_service(&self) -> InferenceFlightService { ... }
}
```

**Step 2: Implement only enough to satisfy the new constructor tests**

Use the existing code in `serve_config_with_registry_future(...)` as source material, but stop after building:
- metrics sink
- registry
- inference engine
- `InferenceFlightService`

Do not move serving logic yet.

**Step 3: Run tests**

Run:

```bash
cargo test -p iskander-server --test bootstrap --features onnx
```

Expected: constructor tests PASS, serve-related tests still FAIL.

**Step 4: Slim `main.rs`**

Change `main.rs` to the intended flow:

```rust
let config = ...;
let iskander = Iskander::from_config(config, args.profile_jsonl, args.profile_flush_every).await?;
iskander.serve().await?;
```

Leave exact serve body for the next task.

**Step 5: Commit**

```bash
git add crates/iskander-server/src/iskander.rs crates/iskander-server/src/lib.rs crates/iskander-server/src/main.rs
git commit -m "refactor: add top-level iskander composition object"
```

### Task 3: Move scheduler logic into `iskander-core::application`

**Files:**
- Create: `crates/iskander-core/src/application/inference.rs`
- Modify: `crates/iskander-core/src/application/mod.rs`
- Modify: `crates/iskander-core/src/lib.rs`
- Modify: `crates/iskander-server/src/scheduler.rs`
- Modify: `crates/iskander-server/src/flight.rs`
- Modify: `crates/iskander-server/src/iskander.rs`
- Test: `tests/architecture_boundaries.rs`

**Step 1: Write the failing architecture test**

Add a boundary test that the inference use-case type comes from core, not server:

```rust
#[test]
fn inference_engine_lives_in_core_application() {
    let _ = std::any::type_name::<iskander_core::application::InferenceEngine>();
}
```

**Step 2: Create `InferenceEngine` in core**

Move `BatchScheduler` logic almost verbatim into:

```rust
pub struct InferenceEngine { ... }
```

Keep:
- validator cache
- metrics recording
- timeout semantics
- `model_schema(...)`
- `infer(...)`

**Step 3: Make server use a type alias temporarily**

In `crates/iskander-server/src/scheduler.rs`, replace the current implementation with:

```rust
pub use iskander_core::application::InferenceEngine as BatchScheduler;
```

This keeps call sites stable while shrinking `server`.

**Step 4: Run tests**

Run:

```bash
cargo test -p iskander-server --features onnx
cargo test -p iskander-core
```

Expected: PASS after imports are fixed.

**Step 5: Commit**

```bash
git add crates/iskander-core/src/application/inference.rs crates/iskander-core/src/application/mod.rs crates/iskander-core/src/lib.rs crates/iskander-server/src/scheduler.rs crates/iskander-server/src/flight.rs crates/iskander-server/src/iskander.rs tests/architecture_boundaries.rs
git commit -m "refactor: move inference engine into core application"
```

### Task 4: Split bootstrap concerns out of `service.rs`

**Files:**
- Create: `crates/iskander-server/src/config.rs`
- Create: `crates/iskander-server/src/bootstrap.rs`
- Modify: `crates/iskander-server/src/service.rs`
- Modify: `crates/iskander-server/src/lib.rs`
- Test: `crates/iskander-server/src/service.rs` unit tests

**Step 1: Write the failing tests**

Add or move unit tests so they clearly target two separate responsibilities:
- `load_config(path)` in `config.rs`
- `build_registry(&AppConfig)` in `bootstrap.rs`

Expected public API:

```rust
pub fn load_config(path: impl AsRef<Path>) -> Result<AppConfig, InferenceError>;
pub fn build_registry(config: &AppConfig) -> Result<BackendRegistry, InferenceError>;
```

**Step 2: Move code without changing behavior**

- `service.rs` should stop being a mixed bootstrap module.
- Place TOML reading in `config.rs`.
- Place registry construction and schema override loading in `bootstrap.rs`.

If needed, leave:

```rust
pub use crate::bootstrap::build_registry;
pub use crate::config::load_config;
```

for one transition commit.

**Step 3: Run tests**

Run:

```bash
cargo test -p iskander-server service --features onnx
```

Expected: PASS with same schema override behavior as today.

**Step 4: Commit**

```bash
git add crates/iskander-server/src/config.rs crates/iskander-server/src/bootstrap.rs crates/iskander-server/src/service.rs crates/iskander-server/src/lib.rs
git commit -m "refactor: split config loading from runtime bootstrap"
```

### Task 5: Make `flight.rs` a thinner adapter over `InferenceEngine`

**Files:**
- Modify: `crates/iskander-server/src/flight.rs`
- Modify: `crates/iskander-server/tests/flight_streaming.rs`
- Reference: `arrow-flight/examples` usage pattern

**Step 1: Write a failing adapter-level test**

Add a test that constructs `InferenceFlightService` from a single trait-like dependency:

```rust
let engine = Arc::new(InferenceEngine::new(...));
let service = InferenceFlightService::new(engine);
```

The test should only care about:
- `get_schema`
- `do_exchange`

and not about config/bootstrap concerns.

**Step 2: Remove accidental bootstrap knowledge from `flight.rs`**

Ensure `flight.rs` depends only on:
- `InferenceEngine`
- Arrow Flight types
- `InferenceRequest` / `InferenceError`

It should not know about:
- profiling sink construction
- registry building
- TOML loading
- startup cancellation

**Step 3: Compare shape against Arrow examples**

Do a focused comparison with the official examples:
- keep `FlightService` implementation local and small
- keep wiring outside the adapter

Do not try to mimic example simplicity by deleting required validation/scheduler logic.

**Step 4: Run tests**

Run:

```bash
cargo test -p iskander-server --test flight_streaming --features onnx
```

Expected: PASS.

**Step 5: Commit**

```bash
git add crates/iskander-server/src/flight.rs crates/iskander-server/tests/flight_streaming.rs
git commit -m "refactor: thin arrow flight adapter over inference engine"
```

### Task 6: Move serve lifecycle onto `Iskander`

**Files:**
- Modify: `crates/iskander-server/src/iskander.rs`
- Modify: `crates/iskander-server/src/lib.rs`
- Modify: `crates/iskander-server/src/shutdown.rs`
- Modify: `crates/iskander-server/tests/shutdown.rs`

**Step 1: Write the failing serve test**

Extend bootstrap tests with:

```rust
#[tokio::test]
async fn iskander_serve_with_shutdown_exits_cleanly() {
    let (tx, rx) = tokio::sync::oneshot::channel::<()>();
    let iskander = Iskander::from_config(AppConfig::default(), None, 1).await.unwrap();
    let serve = tokio::spawn(async move { iskander.serve_with_shutdown(async { let _ = rx.await; }).await });
    tx.send(()).unwrap();
    assert!(serve.await.unwrap().is_ok());
}
```

**Step 2: Move the current `serve_config_with_registry(...)` body into `Iskander::serve_with_shutdown(...)`**

Public shape:

```rust
impl Iskander {
    pub async fn serve(self) -> Result<(), InferenceError>;
    pub async fn serve_with_shutdown<S>(self, shutdown: S) -> Result<(), InferenceError>
    where
        S: Future<Output = ()> + Send + 'static;
}
```

Keep:
- bounded graceful shutdown
- SIGINT/SIGTERM support in `shutdown.rs`

**Step 3: Reduce `lib.rs`**

`lib.rs` should mostly:
- declare modules
- re-export `Iskander`
- expose `default_env_filter()`

Avoid keeping multiple overlapping free-function bootstrap APIs.

**Step 4: Run tests**

Run:

```bash
cargo test -p iskander-server --test bootstrap --test shutdown --features onnx
```

Expected: PASS.

**Step 5: Commit**

```bash
git add crates/iskander-server/src/iskander.rs crates/iskander-server/src/lib.rs crates/iskander-server/src/shutdown.rs crates/iskander-server/tests/bootstrap.rs crates/iskander-server/tests/shutdown.rs
git commit -m "refactor: move server lifecycle onto iskander object"
```

### Task 7: Clean compatibility aliases and dead naming

**Files:**
- Modify: `crates/iskander-server/src/lib.rs`
- Delete: `crates/iskander-server/src/service.rs` if fully superseded
- Modify: `README.md`
- Modify: `docs/architecture.md`
- Modify: `docs/diagrams/startup.puml`
- Modify: `docs/diagrams/class_model.puml`

**Step 1: Write the failing docs expectation**

Add or update wording checks manually in docs review:
- README should describe `Iskander` as the top-level runtime object
- architecture docs should name `InferenceEngine` in core and `InferenceFlightService` as adapter

**Step 2: Remove compatibility shims once all call sites are migrated**

Delete any transitional:
- `serve_config(...)`
- `serve_config_with_shutdown(...)`
- `service.rs` catch-all naming
- `BatchScheduler` alias if you decide to expose only `InferenceEngine`

If compatibility matters short-term, keep one alias only and mark it deprecated in comments.

**Step 3: Run full verification**

Run:

```bash
cargo test -p iskander-server --features onnx
cargo test -p iskander-core
cargo check --workspace --features onnx
git diff --check
```

Expected:
- all tests PASS
- workspace compiles
- no trailing whitespace / patch formatting issues

**Step 4: Commit**

```bash
git add crates/iskander-server/src crates/iskander-core/src README.md docs/architecture.md docs/diagrams/startup.puml docs/diagrams/class_model.puml
git commit -m "refactor: simplify iskander server object model"
```

### Task 8: Optional follow-up after the structural refactor

**Files:**
- Modify: `crates/iskander-server/src/flight.rs`
- Modify: `crates/iskander-core/src/application/inference.rs`
- Modify: `docs/architecture.md`

**Step 1: Decide whether to keep request profiling in the engine or split it into middleware**

Recommendation: keep metrics/profiling in `InferenceEngine` for now. It is still use-case behavior, not transport behavior.

**Step 2: Decide whether `Iskander` owns `AppConfig` after construction**

Recommendation: do not store raw `AppConfig` in the runtime object unless it is needed for introspection. Keep the runtime object small:
- addr
- engine
- flight service

**Step 3: Document the stable mental model**

Target explanation in docs:

```text
Iskander
  = top-level runtime object
  = composition of config + backend registry + inference engine + Arrow Flight adapter
```

This is the shape the repo should converge on.
