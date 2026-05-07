use std::sync::Arc;

use async_trait::async_trait;
use iskander_core::{
    application::{BackendRegistry, CompiledSchemaValidator, InferenceEngine, SchemaValidator},
    domain::{
        BackendKind, InferenceError, InferenceRequest, InferenceResponse, ModelInputSpec,
        ModelOutputSpec, ModelSchema, SecurityLimits, TensorDType,
    },
    ports::{InferenceBackend, MetricsSink},
};

#[test]
fn core_exposes_hexagonal_boundary_modules() {
    let schema = ModelSchema {
        model_name: "boundary-test".to_string(),
        version: None,
        inputs: vec![ModelInputSpec {
            name: "features".to_string(),
            dtype: TensorDType::F32,
            shape: Vec::new(),
            required: true,
        }],
        outputs: vec![ModelOutputSpec {
            name: "scores".to_string(),
            dtype: TensorDType::F32,
            shape: Vec::new(),
        }],
    };

    let _validator = SchemaValidator::new(schema.clone(), SecurityLimits::default());
    let _compiled = CompiledSchemaValidator::new(schema.clone(), SecurityLimits::default());
    let mut registry = BackendRegistry::new();
    registry
        .register(Arc::new(BoundaryBackend { schema }))
        .unwrap();

    assert_eq!(registry.list_models(), vec!["boundary-test"]);
    assert_metrics_port(&NoopBoundaryMetrics);
    let _ = std::any::type_name::<InferenceEngine>();
}

struct BoundaryBackend {
    schema: ModelSchema,
}

#[async_trait]
impl InferenceBackend for BoundaryBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::Onnx
    }

    fn name(&self) -> &str {
        "boundary"
    }

    fn schema(&self) -> &ModelSchema {
        &self.schema
    }

    async fn infer(&self, _request: InferenceRequest) -> Result<InferenceResponse, InferenceError> {
        Err(InferenceError::Backend("not used".to_string()))
    }
}

struct NoopBoundaryMetrics;

impl MetricsSink for NoopBoundaryMetrics {
    fn record_inference(&self, _event: iskander_core::InferenceMetric) {}
}

fn assert_metrics_port(_sink: &dyn MetricsSink) {}
