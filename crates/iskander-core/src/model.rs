use serde::{Deserialize, Serialize};
use std::sync::Arc;

use arrow_schema::{DataType, Field, Schema};

use crate::InferenceError;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum BackendKind {
    Mock,
    Onnx,
    SafeTensors,
    TorchWorker,
}

impl std::fmt::Display for BackendKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Mock => f.write_str("mock"),
            Self::Onnx => f.write_str("onnx"),
            Self::SafeTensors => f.write_str("safetensors"),
            Self::TorchWorker => f.write_str("torch-worker"),
        }
    }
}

impl std::str::FromStr for BackendKind {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "mock" => Ok(Self::Mock),
            "onnx" => Ok(Self::Onnx),
            "safetensors" => Ok(Self::SafeTensors),
            "torch-worker" | "torch_worker" => Ok(Self::TorchWorker),
            other => Err(format!("unknown backend kind: {other}")),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TensorDType {
    F32,
    F64,
    I32,
    I64,
    U8,
    Bool,
    Utf8,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelInputSpec {
    pub name: String,
    pub dtype: TensorDType,
    pub shape: Vec<i64>,
    pub required: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelOutputSpec {
    pub name: String,
    pub dtype: TensorDType,
    pub shape: Vec<i64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelSchema {
    pub model_name: String,
    pub version: Option<String>,
    pub inputs: Vec<ModelInputSpec>,
    pub outputs: Vec<ModelOutputSpec>,
}

impl ModelSchema {
    pub fn from_manifest_toml(contents: &str) -> Result<Self, InferenceError> {
        toml::from_str(contents).map_err(|err| {
            InferenceError::Schema(format!("invalid model Arrow schema manifest: {err}"))
        })
    }

    pub fn input_arrow_schema(&self) -> Schema {
        Schema::new(
            self.inputs
                .iter()
                .map(|input| {
                    Field::new(
                        &input.name,
                        tensor_arrow_data_type(input.dtype, &input.shape),
                        !input.required,
                    )
                })
                .collect::<Vec<_>>(),
        )
    }

    pub fn output_arrow_schema(&self) -> Schema {
        Schema::new(
            self.outputs
                .iter()
                .map(|output| {
                    Field::new(
                        &output.name,
                        tensor_arrow_data_type(output.dtype, &output.shape),
                        false,
                    )
                })
                .collect::<Vec<_>>(),
        )
    }
}

fn tensor_arrow_data_type(dtype: TensorDType, shape: &[i64]) -> DataType {
    let scalar = scalar_arrow_data_type(dtype);
    if shape.is_empty() {
        return scalar;
    }

    let width = shape
        .iter()
        .try_fold(1_i64, |acc, dim| {
            if *dim > 0 {
                acc.checked_mul(*dim)
            } else {
                None
            }
        })
        .and_then(|width| i32::try_from(width).ok())
        .unwrap_or(0);
    DataType::FixedSizeList(Arc::new(Field::new("item", scalar, true)), width)
}

fn scalar_arrow_data_type(dtype: TensorDType) -> DataType {
    match dtype {
        TensorDType::F32 => DataType::Float32,
        TensorDType::F64 => DataType::Float64,
        TensorDType::I32 => DataType::Int32,
        TensorDType::I64 => DataType::Int64,
        TensorDType::U8 => DataType::UInt8,
        TensorDType::Bool => DataType::Boolean,
        TensorDType::Utf8 => DataType::Utf8,
    }
}

#[cfg(test)]
mod tests {
    use arrow_schema::DataType;

    use super::*;

    #[test]
    fn parses_model_schema_manifest_toml() {
        let manifest = r#"
model_name = "dynamic-mlp"
version = "1"

[[inputs]]
name = "features"
dtype = "F32"
shape = [784]
required = true

[[outputs]]
name = "logits"
dtype = "F32"
shape = [10]
"#;

        let schema = ModelSchema::from_manifest_toml(manifest).expect("manifest parses");

        assert_eq!(schema.model_name, "dynamic-mlp");
        assert_eq!(schema.inputs[0].name, "features");
        assert_eq!(schema.inputs[0].dtype, TensorDType::F32);
        assert_eq!(schema.inputs[0].shape, vec![784]);
        assert_eq!(schema.outputs[0].name, "logits");
        assert_eq!(schema.outputs[0].shape, vec![10]);
    }

    #[test]
    fn builds_arrow_input_and_output_schemas_from_contract() {
        let schema = ModelSchema {
            model_name: "dynamic-mlp".to_string(),
            version: Some("1".to_string()),
            inputs: vec![ModelInputSpec {
                name: "features".to_string(),
                dtype: TensorDType::F32,
                shape: vec![784],
                required: true,
            }],
            outputs: vec![ModelOutputSpec {
                name: "logits".to_string(),
                dtype: TensorDType::F32,
                shape: vec![10],
            }],
        };

        assert_eq!(
            schema.input_arrow_schema().field(0).data_type(),
            &DataType::FixedSizeList(
                std::sync::Arc::new(arrow_schema::Field::new("item", DataType::Float32, true)),
                784
            )
        );
        assert_eq!(
            schema.output_arrow_schema().field(0).data_type(),
            &DataType::FixedSizeList(
                std::sync::Arc::new(arrow_schema::Field::new("item", DataType::Float32, true)),
                10
            )
        );
    }
}
