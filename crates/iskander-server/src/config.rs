use std::{fs, path::Path};

use iskander_core::{AppConfig, InferenceError};

pub fn load_config(path: impl AsRef<Path>) -> Result<AppConfig, InferenceError> {
    let contents =
        fs::read_to_string(path).map_err(|err| InferenceError::Internal(err.to_string()))?;
    toml::from_str(&contents).map_err(|err| InferenceError::Internal(err.to_string()))
}
