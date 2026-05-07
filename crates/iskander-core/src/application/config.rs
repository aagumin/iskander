use serde::{Deserialize, Serialize};

use crate::domain::SecurityLimits;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ServerConfig {
    pub host: String,
    pub port: u16,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            host: "127.0.0.1".to_string(),
            port: 50051,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelConfig {
    pub name: String,
    pub backend: String,
    #[serde(default)]
    pub path: String,
    #[serde(default)]
    pub schema_path: Option<String>,
    #[serde(default)]
    pub execution_providers: Vec<String>,
    #[serde(default)]
    pub intra_threads: Option<usize>,
    #[serde(default)]
    pub inter_threads: Option<usize>,
    #[serde(default)]
    pub optimization_level: Option<String>,
    #[serde(default)]
    pub parallel_execution: Option<bool>,
    #[serde(default)]
    pub memory_pattern: Option<bool>,
    #[serde(default)]
    pub fixed_sequence_length: Option<i64>,
    #[serde(default, skip)]
    pub input_schema_ipc: Option<Vec<u8>>,
    #[serde(default, skip)]
    pub output_schema_ipc: Option<Vec<u8>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AppConfig {
    #[serde(default)]
    pub server: ServerConfig,
    #[serde(default)]
    pub security: SecurityLimits,
    #[serde(default)]
    pub models: Vec<ModelConfig>,
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            server: ServerConfig::default(),
            security: SecurityLimits::default(),
            models: Vec::new(),
        }
    }
}
