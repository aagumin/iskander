pub mod application;
pub mod domain;
pub mod ports;

pub use application::{
    AppConfig, BackendRegistry, CompiledSchemaValidator, InferenceEngine, ModelConfig,
    SchemaValidator, ServerConfig,
};
pub use domain::{
    estimate_record_batch_bytes, BackendKind, InferenceError, InferenceRequest, InferenceResponse,
    ModelInputSpec, ModelOutputSpec, ModelSchema, SecurityLimits, TensorDType,
};
pub use ports::{
    InferenceBackend, InferenceMetric, InferenceMetricErrorKind, InferenceOutcome, MetricsSink,
    NoopMetricsSink,
};
