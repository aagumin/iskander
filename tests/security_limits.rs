use std::sync::Arc;

use arrow_array::{ArrayRef, FixedSizeListArray, Float32Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema};
use iskander_core::{
    AppConfig, ModelInputSpec, ModelSchema, SchemaValidator, SecurityLimits, TensorDType,
};

fn batch(fields: Vec<Field>, columns: Vec<ArrayRef>) -> RecordBatch {
    RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).unwrap()
}

fn id_schema() -> ModelSchema {
    ModelSchema {
        model_name: "mock-embeddings".to_string(),
        version: None,
        inputs: vec![ModelInputSpec {
            name: "id".to_string(),
            dtype: TensorDType::Utf8,
            shape: vec![],
            required: true,
        }],
        outputs: vec![],
    }
}

#[test]
fn security_limits_reject_oversized_batch_rows() {
    let limits = SecurityLimits {
        max_batch_rows: 1,
        ..SecurityLimits::default()
    };
    let validator = SchemaValidator::new(id_schema(), limits);
    let batch = batch(
        vec![Field::new("id", DataType::Utf8, false)],
        vec![Arc::new(StringArray::from(vec!["a", "b"]))],
    );

    let err = validator.validate(&batch).unwrap_err();
    assert!(err.to_string().contains("max_batch_rows"));
}

#[test]
fn security_limits_reject_oversized_batch_bytes() {
    let limits = SecurityLimits {
        max_batch_bytes: 1,
        ..SecurityLimits::default()
    };
    let validator = SchemaValidator::new(id_schema(), limits);
    let batch = batch(
        vec![Field::new("id", DataType::Utf8, false)],
        vec![Arc::new(StringArray::from(vec!["long-value"]))],
    );

    let err = validator.validate(&batch).unwrap_err();
    assert!(err.to_string().contains("max_batch_bytes"));
}

#[test]
fn schema_validation_accepts_fixed_size_list_dimensions() {
    let schema = ModelSchema {
        model_name: "embedding-input".to_string(),
        version: None,
        inputs: vec![ModelInputSpec {
            name: "embedding".to_string(),
            dtype: TensorDType::F32,
            shape: vec![4],
            required: true,
        }],
        outputs: vec![],
    };
    let values = Arc::new(Float32Array::from(vec![1.0, 2.0, 3.0, 4.0])) as ArrayRef;
    let embedding = Arc::new(
        FixedSizeListArray::try_new(
            Arc::new(Field::new("item", DataType::Float32, true)),
            4,
            values,
            None,
        )
        .unwrap(),
    ) as ArrayRef;
    let batch = batch(
        vec![Field::new(
            "embedding",
            DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), 4),
            false,
        )],
        vec![embedding],
    );

    SchemaValidator::new(schema, SecurityLimits::default())
        .validate(&batch)
        .unwrap();
}

#[test]
fn schema_validation_accepts_flattened_fixed_size_list_for_multidimensional_tensor() {
    let schema = ModelSchema {
        model_name: "mnist-12".to_string(),
        version: None,
        inputs: vec![ModelInputSpec {
            name: "Input3".to_string(),
            dtype: TensorDType::F32,
            shape: vec![1, 28, 28],
            required: true,
        }],
        outputs: vec![],
    };
    let values = Arc::new(Float32Array::from(vec![0.0_f32; 784])) as ArrayRef;
    let image = Arc::new(
        FixedSizeListArray::try_new(
            Arc::new(Field::new("item", DataType::Float32, true)),
            784,
            values,
            None,
        )
        .unwrap(),
    ) as ArrayRef;
    let batch = batch(
        vec![Field::new(
            "Input3",
            DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), 784),
            false,
        )],
        vec![image],
    );

    SchemaValidator::new(schema, SecurityLimits::default())
        .validate(&batch)
        .unwrap();
}

#[test]
fn config_defaults_are_sane() {
    let config = AppConfig::default();
    assert_eq!(config.server.host, "127.0.0.1");
    assert_eq!(config.server.port, 50051);
    assert!(config.security.max_batch_rows > 0);
    assert!(config.security.request_timeout_ms > 0);
}
