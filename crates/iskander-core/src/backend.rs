use std::{collections::HashMap, sync::Arc};

use async_trait::async_trait;

use crate::{BackendKind, InferenceError, InferenceRequest, InferenceResponse, ModelSchema};

#[async_trait]
pub trait InferenceBackend: Send + Sync + 'static {
    fn kind(&self) -> BackendKind;
    fn name(&self) -> &str;
    fn schema(&self) -> &ModelSchema;

    async fn infer(&self, request: InferenceRequest) -> Result<InferenceResponse, InferenceError>;
}

#[derive(Default)]
pub struct BackendRegistry {
    backends: HashMap<String, Arc<dyn InferenceBackend>>,
}

impl BackendRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register(&mut self, backend: Arc<dyn InferenceBackend>) {
        self.backends
            .insert(backend.schema().model_name.clone(), backend);
    }

    pub fn get(&self, model_name: &str) -> Result<Arc<dyn InferenceBackend>, InferenceError> {
        self.backends
            .get(model_name)
            .cloned()
            .ok_or_else(|| InferenceError::ModelNotFound(model_name.to_string()))
    }

    pub fn list_models(&self) -> Vec<String> {
        let mut models = self.backends.keys().cloned().collect::<Vec<_>>();
        models.sort();
        models
    }

    pub fn is_empty(&self) -> bool {
        self.backends.is_empty()
    }
}
