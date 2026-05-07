use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SecurityLimits {
    pub max_batch_rows: usize,
    pub max_batch_bytes: usize,
    pub max_columns: usize,
    pub max_string_bytes: usize,
    pub max_nested_depth: usize,
    pub request_timeout_ms: u64,
}

impl Default for SecurityLimits {
    fn default() -> Self {
        Self {
            max_batch_rows: 65_536,
            max_batch_bytes: 128 * 1024 * 1024,
            max_columns: 512,
            max_string_bytes: 16 * 1024 * 1024,
            max_nested_depth: 8,
            request_timeout_ms: 30_000,
        }
    }
}
