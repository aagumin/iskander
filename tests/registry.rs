use std::sync::Arc;

use async_trait::async_trait;
use iskander_core::{
    BackendKind, BackendRegistry, InferenceBackend, InferenceError, InferenceRequest,
    InferenceResponse, ModelInputSpec, ModelOutputSpec, ModelSchema, TensorDType,
};

#[test]
fn registry_returns_model_not_found() {
    let registry = BackendRegistry::new();
    let err = match registry.get("missing-model") {
        Ok(_) => panic!("expected model lookup to fail"),
        Err(err) => err,
    };
    assert!(err.to_string().contains("model not found"));
}

#[test]
fn registry_rejects_duplicate_model_registration() {
    let mut registry = BackendRegistry::new();
    registry
        .register(Arc::new(TestBackend::new("duplicate-model")))
        .unwrap();
    let err = registry
        .register(Arc::new(TestBackend::new("duplicate-model")))
        .unwrap_err();

    assert!(matches!(err, InferenceError::Internal(_)));
    assert!(err.to_string().contains("duplicate model registration"));
}

struct TestBackend {
    schema: ModelSchema,
}

impl TestBackend {
    fn new(model_name: &str) -> Self {
        Self {
            schema: ModelSchema {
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
            },
        }
    }
}

#[async_trait]
impl InferenceBackend for TestBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::Onnx
    }

    fn name(&self) -> &str {
        "test"
    }

    fn schema(&self) -> &ModelSchema {
        &self.schema
    }

    async fn infer(&self, request: InferenceRequest) -> Result<InferenceResponse, InferenceError> {
        Ok(InferenceResponse {
            batch: request.batch,
            request_id: request.request_id,
        })
    }
}
