use async_trait::async_trait;
use iskander_core::{
    BackendKind, InferenceBackend, InferenceError, InferenceRequest, InferenceResponse, ModelSchema,
};

#[derive(Debug, Clone)]
pub struct SafeTensorInfo {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<usize>,
}

#[derive(Debug, Clone, Default)]
pub struct SafeTensorArtifact {
    pub tensors: Vec<SafeTensorInfo>,
}

impl SafeTensorArtifact {
    #[cfg(feature = "safetensors")]
    pub fn load(path: impl AsRef<std::path::Path>) -> Result<Self, InferenceError> {
        let bytes = std::fs::read(path).map_err(|err| InferenceError::Backend(err.to_string()))?;
        let tensors = safetensors::SafeTensors::deserialize(&bytes)
            .map_err(|err| InferenceError::Backend(err.to_string()))?
            .tensors()
            .into_iter()
            .map(|(name, view)| SafeTensorInfo {
                name: name.to_string(),
                dtype: format!("{:?}", view.dtype()),
                shape: view.shape().to_vec(),
            })
            .collect();
        Ok(Self { tensors })
    }

    #[cfg(not(feature = "safetensors"))]
    pub fn load(_path: impl AsRef<std::path::Path>) -> Result<Self, InferenceError> {
        Err(InferenceError::UnsupportedBackend(
            "safetensors feature is disabled".to_string(),
        ))
    }
}

pub struct SafeTensorsBackend {
    schema: ModelSchema,
    artifact: SafeTensorArtifact,
}

impl SafeTensorsBackend {
    pub fn new(schema: ModelSchema, artifact: SafeTensorArtifact) -> Self {
        Self { schema, artifact }
    }

    pub fn artifact(&self) -> &SafeTensorArtifact {
        &self.artifact
    }
}

#[async_trait]
impl InferenceBackend for SafeTensorsBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::SafeTensors
    }

    fn name(&self) -> &str {
        "safetensors"
    }

    fn schema(&self) -> &ModelSchema {
        &self.schema
    }

    async fn infer(&self, _request: InferenceRequest) -> Result<InferenceResponse, InferenceError> {
        Err(InferenceError::UnsupportedBackend(
            "safetensors is an artifact loader, not a compute runtime".to_string(),
        ))
    }
}
