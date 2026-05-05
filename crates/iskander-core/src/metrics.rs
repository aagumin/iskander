use serde::Serialize;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum InferenceOutcome {
    Success,
    Failure,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum InferenceMetricErrorKind {
    Schema,
    Limit,
    Backend,
    ModelNotFound,
    UnsupportedBackend,
    Internal,
    Timeout,
}

#[derive(Debug, Clone, Serialize)]
pub struct InferenceMetric {
    pub request_id: Option<String>,
    pub model_name: String,
    pub backend_name: String,
    pub batch_rows: usize,
    pub batch_columns: usize,
    pub estimated_batch_bytes: usize,
    pub validation_duration_ms: u64,
    pub validation_duration_us: u64,
    pub inference_duration_ms: u64,
    pub inference_duration_us: u64,
    pub outcome: InferenceOutcome,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error_kind: Option<InferenceMetricErrorKind>,
}

pub trait MetricsSink: Send + Sync + 'static {
    fn record_inference(&self, event: InferenceMetric);
}

#[derive(Debug, Default)]
pub struct NoopMetricsSink;

impl MetricsSink for NoopMetricsSink {
    fn record_inference(&self, _event: InferenceMetric) {}
}
