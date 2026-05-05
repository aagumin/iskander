use std::{
    sync::{Arc, Mutex},
    time::Duration,
};

use arrow_array::{ArrayRef, FixedSizeListArray, Float32Array, RecordBatch};
use arrow_schema::{DataType, Field, Schema};
use async_trait::async_trait;
use iskander_core::{
    BackendKind, BackendRegistry, InferenceBackend, InferenceError, InferenceMetric,
    InferenceMetricErrorKind, InferenceOutcome, InferenceRequest, InferenceResponse, MetricsSink,
    ModelInputSpec, ModelOutputSpec, ModelSchema, SecurityLimits, TensorDType,
};
use iskander_server::BatchScheduler;

#[tokio::test]
async fn scheduler_times_out_backend_future_that_yields() {
    let scheduler = scheduler_for(SleepBackend::new("slow", Duration::from_millis(200)), 20);
    let err = scheduler
        .infer(InferenceRequest {
            model_name: "slow".to_string(),
            batch: input_batch(1),
            request_id: None,
            scheduler_wait_timeout_ms: None,
        })
        .await
        .expect_err("backend should time out");

    assert!(matches!(err, InferenceError::Limit(_)));
    assert!(err.to_string().contains("scheduler_wait_timeout_ms"));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 1)]
async fn scheduler_timeout_fires_while_backend_work_runs_on_blocking_pool() {
    let scheduler = scheduler_for(
        SpawnBlockingBackend::new("blocking", Duration::from_millis(200)),
        20,
    );
    let started = std::time::Instant::now();
    let err = scheduler
        .infer(InferenceRequest {
            model_name: "blocking".to_string(),
            batch: input_batch(1),
            request_id: None,
            scheduler_wait_timeout_ms: None,
        })
        .await
        .expect_err("blocking pool work should time out");

    assert!(matches!(err, InferenceError::Limit(_)));
    assert!(started.elapsed() < Duration::from_millis(150));
}

#[tokio::test]
async fn scheduler_records_metrics_on_backend_error_and_timeout() {
    let metrics = Arc::new(CapturingMetrics::default());
    let mut registry = BackendRegistry::new();
    registry
        .register(Arc::new(ErrorBackend::new("error")))
        .unwrap();
    registry
        .register(Arc::new(SleepBackend::new(
            "timeout",
            Duration::from_millis(200),
        )))
        .unwrap();
    let scheduler = BatchScheduler::with_metrics(
        Arc::new(registry),
        SecurityLimits {
            request_timeout_ms: 20,
            ..SecurityLimits::default()
        },
        metrics.clone(),
    );

    let _ = scheduler
        .infer(InferenceRequest {
            model_name: "error".to_string(),
            batch: input_batch(1),
            request_id: Some("backend-error".to_string()),
            scheduler_wait_timeout_ms: None,
        })
        .await
        .expect_err("backend error expected");
    let _ = scheduler
        .infer(InferenceRequest {
            model_name: "timeout".to_string(),
            batch: input_batch(1),
            request_id: Some("timeout".to_string()),
            scheduler_wait_timeout_ms: None,
        })
        .await
        .expect_err("timeout expected");

    let events = metrics.events();
    assert_eq!(events.len(), 2);
    assert_eq!(events[0].outcome, InferenceOutcome::Failure);
    assert_eq!(
        events[0].error_kind,
        Some(InferenceMetricErrorKind::Backend)
    );
    assert_eq!(events[1].outcome, InferenceOutcome::Failure);
    assert_eq!(
        events[1].error_kind,
        Some(InferenceMetricErrorKind::Timeout)
    );
}

fn scheduler_for(backend: impl InferenceBackend, timeout_ms: u64) -> BatchScheduler {
    let mut registry = BackendRegistry::new();
    registry.register(Arc::new(backend)).unwrap();
    BatchScheduler::new(
        Arc::new(registry),
        SecurityLimits {
            request_timeout_ms: timeout_ms,
            ..SecurityLimits::default()
        },
    )
}

fn input_batch(rows: usize) -> RecordBatch {
    let values = Arc::new(Float32Array::from(vec![1.0_f32; rows])) as ArrayRef;
    let features = Arc::new(
        FixedSizeListArray::try_new(
            Arc::new(Field::new("item", DataType::Float32, false)),
            1,
            values,
            None,
        )
        .unwrap(),
    ) as ArrayRef;
    RecordBatch::try_new(
        Arc::new(Schema::new(vec![Field::new(
            "features",
            DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, false)), 1),
            false,
        )])),
        vec![features],
    )
    .unwrap()
}

fn schema(model_name: &str) -> ModelSchema {
    ModelSchema {
        model_name: model_name.to_string(),
        version: None,
        inputs: vec![ModelInputSpec {
            name: "features".to_string(),
            dtype: TensorDType::F32,
            shape: vec![1],
            required: true,
        }],
        outputs: vec![ModelOutputSpec {
            name: "scores".to_string(),
            dtype: TensorDType::F32,
            shape: vec![1],
        }],
    }
}

struct SleepBackend {
    schema: ModelSchema,
    duration: Duration,
}

impl SleepBackend {
    fn new(model_name: &str, duration: Duration) -> Self {
        Self {
            schema: schema(model_name),
            duration,
        }
    }
}

#[async_trait]
impl InferenceBackend for SleepBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::Onnx
    }

    fn name(&self) -> &str {
        "sleep"
    }

    fn schema(&self) -> &ModelSchema {
        &self.schema
    }

    async fn infer(&self, request: InferenceRequest) -> Result<InferenceResponse, InferenceError> {
        tokio::time::sleep(self.duration).await;
        Ok(InferenceResponse {
            batch: request.batch,
            request_id: request.request_id,
        })
    }
}

struct SpawnBlockingBackend {
    schema: ModelSchema,
    duration: Duration,
}

impl SpawnBlockingBackend {
    fn new(model_name: &str, duration: Duration) -> Self {
        Self {
            schema: schema(model_name),
            duration,
        }
    }
}

#[async_trait]
impl InferenceBackend for SpawnBlockingBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::Onnx
    }

    fn name(&self) -> &str {
        "spawn-blocking"
    }

    fn schema(&self) -> &ModelSchema {
        &self.schema
    }

    async fn infer(&self, request: InferenceRequest) -> Result<InferenceResponse, InferenceError> {
        let duration = self.duration;
        tokio::task::spawn_blocking(move || std::thread::sleep(duration))
            .await
            .map_err(|err| InferenceError::Internal(err.to_string()))?;
        Ok(InferenceResponse {
            batch: request.batch,
            request_id: request.request_id,
        })
    }
}

struct ErrorBackend {
    schema: ModelSchema,
}

impl ErrorBackend {
    fn new(model_name: &str) -> Self {
        Self {
            schema: schema(model_name),
        }
    }
}

#[async_trait]
impl InferenceBackend for ErrorBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::Onnx
    }

    fn name(&self) -> &str {
        "error"
    }

    fn schema(&self) -> &ModelSchema {
        &self.schema
    }

    async fn infer(&self, _request: InferenceRequest) -> Result<InferenceResponse, InferenceError> {
        Err(InferenceError::Backend(
            "synthetic backend failure".to_string(),
        ))
    }
}

#[derive(Default)]
struct CapturingMetrics {
    events: Mutex<Vec<InferenceMetric>>,
}

impl CapturingMetrics {
    fn events(&self) -> Vec<InferenceMetric> {
        self.events.lock().unwrap().clone()
    }
}

impl MetricsSink for CapturingMetrics {
    fn record_inference(&self, event: InferenceMetric) {
        self.events.lock().unwrap().push(event);
    }
}
