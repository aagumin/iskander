use std::{fs, path::Path, sync::Arc};

use iskander_backends::MockBackend;
#[cfg(feature = "onnx")]
use iskander_backends::{OnnxBackend, OnnxBackendOptions, OnnxOptimizationLevel};
use iskander_core::{AppConfig, BackendKind, BackendRegistry, InferenceError};
#[cfg(any(feature = "onnx", test))]
use iskander_core::{ModelConfig, ModelSchema};

pub fn load_config(path: impl AsRef<Path>) -> Result<AppConfig, InferenceError> {
    let contents =
        fs::read_to_string(path).map_err(|err| InferenceError::Internal(err.to_string()))?;
    toml::from_str(&contents).map_err(|err| InferenceError::Internal(err.to_string()))
}

#[cfg(test)]
mod tests {
    use std::{fs, path::PathBuf};

    use iskander_core::TensorDType;

    use super::*;

    #[test]
    fn loads_explicit_model_arrow_schema_manifest() {
        let dir = unique_temp_dir("explicit-model-schema");
        fs::create_dir_all(&dir).unwrap();
        let manifest = dir.join("schema.arrow.toml");
        fs::write(
            &manifest,
            r#"
model_name = "dynamic-mlp"

[[inputs]]
name = "features"
dtype = "F32"
shape = [784]
required = true

[[outputs]]
name = "logits"
dtype = "F32"
shape = [10]
"#,
        )
        .unwrap();
        let model = ModelConfig {
            name: "dynamic-mlp".to_string(),
            backend: "onnx".to_string(),
            path: dir.join("model.onnx").to_string_lossy().to_string(),
            schema_path: Some(manifest.to_string_lossy().to_string()),
            execution_providers: Vec::new(),
            intra_threads: None,
            inter_threads: None,
            optimization_level: None,
            parallel_execution: None,
            memory_pattern: None,
            fixed_sequence_length: None,
        };

        let schema = load_model_arrow_schema(&model)
            .unwrap()
            .expect("schema manifest");

        assert_eq!(schema.model_name, "dynamic-mlp");
        assert_eq!(schema.inputs[0].dtype, TensorDType::F32);
        assert_eq!(schema.inputs[0].shape, vec![784]);
    }

    #[test]
    fn discovers_sidecar_model_arrow_schema_manifest() {
        let dir = unique_temp_dir("sidecar-model-schema");
        fs::create_dir_all(&dir).unwrap();
        let model_path = dir.join("dynamic-mlp.onnx");
        fs::write(
            model_path.with_extension("arrow.toml"),
            r#"
model_name = "dynamic-mlp"

[[inputs]]
name = "features"
dtype = "F32"
shape = [784]
required = true

[[outputs]]
name = "logits"
dtype = "F32"
shape = [10]
"#,
        )
        .unwrap();
        let model = ModelConfig {
            name: "dynamic-mlp".to_string(),
            backend: "onnx".to_string(),
            path: model_path.to_string_lossy().to_string(),
            schema_path: None,
            execution_providers: Vec::new(),
            intra_threads: None,
            inter_threads: None,
            optimization_level: None,
            parallel_execution: None,
            memory_pattern: None,
            fixed_sequence_length: None,
        };

        let schema = load_model_arrow_schema(&model)
            .unwrap()
            .expect("schema manifest");

        assert_eq!(schema.outputs[0].name, "logits");
    }

    fn unique_temp_dir(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!("iskander-{name}-{}", std::process::id()))
    }
}

pub fn build_registry(config: &AppConfig) -> Result<BackendRegistry, InferenceError> {
    let mut registry = BackendRegistry::new();
    for model in &config.models {
        let kind = model
            .backend
            .parse::<BackendKind>()
            .map_err(InferenceError::UnsupportedBackend)?;
        match kind {
            BackendKind::Mock => registry.register(Arc::new(MockBackend::new(&model.name))),
            BackendKind::Onnx => {
                #[cfg(feature = "onnx")]
                {
                    let mut options = OnnxBackendOptions::new(&model.path);
                    if !model.execution_providers.is_empty() {
                        options.execution_providers = model.execution_providers.clone();
                    }
                    options.intra_threads = model.intra_threads;
                    options.inter_threads = model.inter_threads;
                    if let Some(level) = &model.optimization_level {
                        options.optimization_level = level.parse::<OnnxOptimizationLevel>()?;
                    }
                    if let Some(parallel_execution) = model.parallel_execution {
                        options.parallel_execution = parallel_execution;
                    }
                    if let Some(memory_pattern) = model.memory_pattern {
                        options.memory_pattern = memory_pattern;
                    }
                    options.fixed_sequence_length = model.fixed_sequence_length;
                    options.schema_override = load_model_arrow_schema(model)?;
                    registry.register(Arc::new(OnnxBackend::from_options(&model.name, options)?));
                }
                #[cfg(not(feature = "onnx"))]
                {
                    return Err(InferenceError::UnsupportedBackend(
                        "onnx feature is disabled".to_string(),
                    ));
                }
            }
            BackendKind::SafeTensors => {
                return Err(InferenceError::UnsupportedBackend(
                    "safetensors is metadata/artifact support, not a runtime".to_string(),
                ));
            }
            BackendKind::TorchWorker => {
                return Err(InferenceError::UnsupportedBackend(
                    "torch-worker transport is not implemented yet".to_string(),
                ));
            }
        }
    }
    Ok(registry)
}

#[cfg(any(feature = "onnx", test))]
fn load_model_arrow_schema(model: &ModelConfig) -> Result<Option<ModelSchema>, InferenceError> {
    let Some(path) = explicit_or_sidecar_schema_path(model) else {
        return Ok(None);
    };
    let contents = fs::read_to_string(&path).map_err(|err| {
        InferenceError::Internal(format!(
            "failed to read model Arrow schema manifest {}: {err}",
            path.display()
        ))
    })?;
    let mut schema = ModelSchema::from_manifest_toml(&contents)?;
    if schema.model_name.is_empty() {
        schema.model_name = model.name.clone();
    }
    Ok(Some(schema))
}

#[cfg(any(feature = "onnx", test))]
fn explicit_or_sidecar_schema_path(model: &ModelConfig) -> Option<std::path::PathBuf> {
    if let Some(schema_path) = &model.schema_path {
        return Some(schema_path.into());
    }

    let sidecar = Path::new(&model.path).with_extension("arrow.toml");
    sidecar.exists().then_some(sidecar)
}
