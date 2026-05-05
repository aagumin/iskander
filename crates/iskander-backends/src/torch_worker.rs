use async_trait::async_trait;
use iskander_core::{
    BackendKind, InferenceBackend, InferenceError, InferenceRequest, InferenceResponse, ModelSchema,
};

pub struct TorchWorkerBackend {
    schema: ModelSchema,
    endpoint: String,
}

impl TorchWorkerBackend {
    pub fn new(schema: ModelSchema, endpoint: impl Into<String>) -> Self {
        Self {
            schema,
            endpoint: endpoint.into(),
        }
    }
}

#[async_trait]
impl InferenceBackend for TorchWorkerBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::TorchWorker
    }

    fn name(&self) -> &str {
        "torch-worker"
    }

    fn schema(&self) -> &ModelSchema {
        &self.schema
    }

    async fn infer(&self, _request: InferenceRequest) -> Result<InferenceResponse, InferenceError> {
        let _ = &self.endpoint;
        Err(InferenceError::UnsupportedBackend(
            "torch worker transport is not implemented yet".to_string(),
        ))
    }
}
