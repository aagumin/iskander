#[derive(thiserror::Error, Debug)]
pub enum InferenceError {
    #[error("schema validation failed: {0}")]
    Schema(String),
    #[error("security limit exceeded: {0}")]
    Limit(String),
    #[error("backend error: {0}")]
    Backend(String),
    #[error("model not found: {0}")]
    ModelNotFound(String),
    #[error("unsupported backend: {0}")]
    UnsupportedBackend(String),
    #[error("internal error: {0}")]
    Internal(String),
}
