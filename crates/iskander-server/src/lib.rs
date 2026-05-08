pub mod bootstrap;
pub mod config;
pub mod flight;
pub mod iskander;
pub mod oip;
pub mod profiling;
pub mod shutdown;

pub use bootstrap::build_registry;
pub use config::load_config;
pub use iskander::Iskander;
pub use iskander_core::InferenceEngine;
use tracing_subscriber::EnvFilter;

pub fn default_env_filter() -> EnvFilter {
    EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"))
}
