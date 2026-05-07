use serde::{Deserialize, Serialize};
use std::sync::Arc;

use arrow_schema::{DataType, Field, Schema};

use crate::domain::InferenceError;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum BackendKind {
    Onnx,
    SafeTensors,
    TorchWorker,
}

impl std::fmt::Display for BackendKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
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

    pub fn input_arrow_schema(&self) -> Result<Schema, InferenceError> {
        let fields = self
            .inputs
            .iter()
            .map(|input| {
                Ok(Field::new(
                    &input.name,
                    tensor_arrow_data_type(input.dtype, &input.shape).map_err(|err| {
                        InferenceError::Schema(format!(
                            "invalid input shape for {}: {err}",
                            input.name
                        ))
                    })?,
                    !input.required,
                ))
            })
            .collect::<Result<Vec<_>, InferenceError>>()?;
        Ok(Schema::new(fields))
    }

    pub fn output_arrow_schema(&self) -> Result<Schema, InferenceError> {
        let fields = self
            .outputs
            .iter()
            .map(|output| {
                Ok(Field::new(
                    &output.name,
                    tensor_arrow_data_type(output.dtype, &output.shape).map_err(|err| {
                        InferenceError::Schema(format!(
                            "invalid output shape for {}: {err}",
                            output.name
                        ))
                    })?,
                    false,
                ))
            })
            .collect::<Result<Vec<_>, InferenceError>>()?;
        Ok(Schema::new(fields))
    }

    pub fn from_arrow_schemas(
        model_name: impl Into<String>,
        version: Option<String>,
        input_schema: &Schema,
        output_schema: &Schema,
    ) -> Result<Self, InferenceError> {
        let inputs = input_schema
            .fields()
            .iter()
            .map(|field| {
                let (dtype, shape) = tensor_spec_from_arrow_field(field)?;
                Ok(ModelInputSpec {
                    name: field.name().clone(),
                    dtype,
                    shape,
                    required: required_from_arrow_field(field),
                })
            })
            .collect::<Result<Vec<_>, InferenceError>>()?;
        let outputs = output_schema
            .fields()
            .iter()
            .map(|field| {
                let (dtype, shape) = tensor_spec_from_arrow_field(field)?;
                Ok(ModelOutputSpec {
                    name: field.name().clone(),
                    dtype,
                    shape,
                })
            })
            .collect::<Result<Vec<_>, InferenceError>>()?;

        Ok(Self {
            model_name: model_name.into(),
            version,
            inputs,
            outputs,
        })
    }
}

fn tensor_spec_from_arrow_field(field: &Field) -> Result<(TensorDType, Vec<i64>), InferenceError> {
    let (dtype, default_shape) = match field.data_type() {
        DataType::FixedSizeList(child, width) => (
            tensor_dtype_from_arrow_data_type(child.data_type()).ok_or_else(|| {
                InferenceError::Schema(format!(
                    "unsupported fixed-size list child type for field {}: {:?}",
                    field.name(),
                    child.data_type()
                ))
            })?,
            vec![i64::from(*width)],
        ),
        data_type => (
            tensor_dtype_from_arrow_data_type(data_type).ok_or_else(|| {
                InferenceError::Schema(format!(
                    "unsupported Arrow data type for field {}: {data_type:?}",
                    field.name()
                ))
            })?,
            Vec::new(),
        ),
    };

    let shape = field
        .metadata()
        .get("iskander.tensor.shape")
        .map(|value| parse_tensor_shape(value, field.name()))
        .transpose()?
        .unwrap_or(default_shape);
    if !shape.is_empty() {
        tensor_arrow_data_type(dtype, &shape).map_err(|err| {
            InferenceError::Schema(format!("invalid tensor shape for {}: {err}", field.name()))
        })?;
    }

    Ok((dtype, shape))
}

fn tensor_dtype_from_arrow_data_type(data_type: &DataType) -> Option<TensorDType> {
    match data_type {
        DataType::Float32 => Some(TensorDType::F32),
        DataType::Float64 => Some(TensorDType::F64),
        DataType::Int32 => Some(TensorDType::I32),
        DataType::Int64 => Some(TensorDType::I64),
        DataType::UInt8 => Some(TensorDType::U8),
        DataType::Boolean => Some(TensorDType::Bool),
        DataType::Utf8 | DataType::LargeUtf8 => Some(TensorDType::Utf8),
        _ => None,
    }
}

fn required_from_arrow_field(field: &Field) -> bool {
    field
        .metadata()
        .get("iskander.tensor.required")
        .and_then(|value| value.parse::<bool>().ok())
        .unwrap_or_else(|| !field.is_nullable())
}

fn parse_tensor_shape(value: &str, field_name: &str) -> Result<Vec<i64>, InferenceError> {
    let trimmed = value.trim();
    let Some(inner) = trimmed
        .strip_prefix('[')
        .and_then(|value| value.strip_suffix(']'))
    else {
        return Err(InferenceError::Schema(format!(
            "field {field_name} has invalid iskander.tensor.shape metadata: {value}"
        )));
    };
    if inner.trim().is_empty() {
        return Ok(Vec::new());
    }

    inner
        .split(',')
        .map(|part| {
            let dim = part.trim().parse::<i64>().map_err(|err| {
                InferenceError::Schema(format!(
                    "field {field_name} has invalid tensor dimension {part:?}: {err}"
                ))
            })?;
            if dim > 0 {
                Ok(dim)
            } else {
                Err(InferenceError::Schema(format!(
                    "field {field_name} tensor dimensions must be positive, got {dim}"
                )))
            }
        })
        .collect()
}

fn tensor_arrow_data_type(dtype: TensorDType, shape: &[i64]) -> Result<DataType, String> {
    let scalar = scalar_arrow_data_type(dtype);
    if shape.is_empty() {
        return Ok(scalar);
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
        .ok_or_else(|| format!("shape must contain only positive fixed dimensions: {shape:?}"))?;
    Ok(DataType::FixedSizeList(
        Arc::new(Field::new("item", scalar, true)),
        width,
    ))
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
            schema.input_arrow_schema().unwrap().field(0).data_type(),
            &DataType::FixedSizeList(
                std::sync::Arc::new(arrow_schema::Field::new("item", DataType::Float32, true)),
                784
            )
        );
        assert_eq!(
            schema.output_arrow_schema().unwrap().field(0).data_type(),
            &DataType::FixedSizeList(
                std::sync::Arc::new(arrow_schema::Field::new("item", DataType::Float32, true)),
                10
            )
        );
    }

    #[test]
    fn rejects_dynamic_or_invalid_shapes_when_building_arrow_schema() {
        let schema = ModelSchema {
            model_name: "invalid".to_string(),
            version: None,
            inputs: vec![
                ModelInputSpec {
                    name: "dynamic".to_string(),
                    dtype: TensorDType::F32,
                    shape: vec![-1],
                    required: true,
                },
                ModelInputSpec {
                    name: "zero_width".to_string(),
                    dtype: TensorDType::F32,
                    shape: vec![0],
                    required: true,
                },
            ],
            outputs: vec![ModelOutputSpec {
                name: "too_wide".to_string(),
                dtype: TensorDType::F32,
                shape: vec![i64::from(i32::MAX) + 1],
            }],
        };

        assert!(schema.input_arrow_schema().is_err());
        assert!(schema.output_arrow_schema().is_err());
    }
}
