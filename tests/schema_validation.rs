use std::sync::Arc;

use arrow_array::{ArrayRef, Float32Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema};
use iskander_core::{
    CompiledSchemaValidator, ModelInputSpec, ModelOutputSpec, ModelSchema, SchemaValidator,
    SecurityLimits, TensorDType,
};

fn model_schema() -> ModelSchema {
    ModelSchema {
        model_name: "mock-embeddings".to_string(),
        version: Some("test".to_string()),
        inputs: vec![
            ModelInputSpec {
                name: "id".to_string(),
                dtype: TensorDType::Utf8,
                shape: vec![],
                required: true,
            },
            ModelInputSpec {
                name: "feature_1".to_string(),
                dtype: TensorDType::F32,
                shape: vec![],
                required: false,
            },
        ],
        outputs: vec![ModelOutputSpec {
            name: "score".to_string(),
            dtype: TensorDType::F32,
            shape: vec![],
        }],
    }
}

fn batch(fields: Vec<Field>, columns: Vec<ArrayRef>) -> RecordBatch {
    RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).unwrap()
}

#[test]
fn schema_validation_accepts_matching_batch() {
    let validator = SchemaValidator::new(model_schema(), SecurityLimits::default());
    let batch = batch(
        vec![
            Field::new("id", DataType::Utf8, false),
            Field::new("feature_1", DataType::Float32, true),
        ],
        vec![
            Arc::new(StringArray::from(vec!["a", "b"])),
            Arc::new(Float32Array::from(vec![1.0, 2.0])),
        ],
    );

    validator.validate(&batch).unwrap();
}

#[test]
fn schema_validation_rejects_missing_required_column() {
    let validator = SchemaValidator::new(model_schema(), SecurityLimits::default());
    let batch = batch(
        vec![Field::new("feature_1", DataType::Float32, true)],
        vec![Arc::new(Float32Array::from(vec![1.0]))],
    );

    let err = validator.validate(&batch).unwrap_err();
    assert!(err.to_string().contains("missing required column"));
}

#[test]
fn schema_validation_rejects_unknown_column() {
    let validator = SchemaValidator::new(model_schema(), SecurityLimits::default());
    let batch = batch(
        vec![
            Field::new("id", DataType::Utf8, false),
            Field::new("unexpected", DataType::Float32, true),
        ],
        vec![
            Arc::new(StringArray::from(vec!["a"])),
            Arc::new(Float32Array::from(vec![1.0])),
        ],
    );

    let err = validator.validate(&batch).unwrap_err();
    assert!(err.to_string().contains("unknown column"));
}

#[test]
fn schema_validation_rejects_wrong_dtype() {
    let validator = SchemaValidator::new(model_schema(), SecurityLimits::default());
    let batch = batch(
        vec![Field::new("id", DataType::Float32, false)],
        vec![Arc::new(Float32Array::from(vec![1.0]))],
    );

    let err = validator.validate(&batch).unwrap_err();
    assert!(err.to_string().contains("expected Utf8"));
}

#[test]
fn compiled_schema_validator_reuses_contract_plan() {
    let validator = CompiledSchemaValidator::new(model_schema(), SecurityLimits::default());
    let batch = batch(
        vec![
            Field::new("id", DataType::Utf8, false),
            Field::new("feature_1", DataType::Float32, true),
        ],
        vec![
            Arc::new(StringArray::from(vec!["a", "b"])),
            Arc::new(Float32Array::from(vec![1.0, 2.0])),
        ],
    );

    validator.validate(&batch).unwrap();
}
