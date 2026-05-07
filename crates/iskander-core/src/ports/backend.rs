use async_trait::async_trait;

use crate::domain::{
    BackendKind, InferenceError, InferenceRequest, InferenceResponse, ModelSchema,
};

#[async_trait]
pub trait InferenceBackend: Send + Sync + 'static {
    fn kind(&self) -> BackendKind;
    fn name(&self) -> &str;
    fn schema(&self) -> &ModelSchema;

    async fn infer(&self, request: InferenceRequest) -> Result<InferenceResponse, InferenceError>;
}
