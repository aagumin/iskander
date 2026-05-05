use std::sync::Arc;

use arrow_array::{Array, ArrayRef, FixedSizeListArray, Float32Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema};
use iskander_backends::MockBackend;
use iskander_core::{BackendRegistry, InferenceBackend, InferenceRequest};

fn input_batch() -> RecordBatch {
    RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("id", DataType::Utf8, false),
            Field::new("feature_1", DataType::Float32, true),
            Field::new("feature_2", DataType::Float32, true),
        ])),
        vec![
            Arc::new(StringArray::from(vec!["a", "b"])) as ArrayRef,
            Arc::new(Float32Array::from(vec![1.0, 2.0])) as ArrayRef,
            Arc::new(Float32Array::from(vec![3.0, 4.0])) as ArrayRef,
        ],
    )
    .unwrap()
}

#[tokio::test]
async fn mock_backend_returns_score_and_fixed_size_embedding() {
    let backend = MockBackend::new("mock-embeddings");
    let response = backend
        .infer(InferenceRequest {
            model_name: "mock-embeddings".to_string(),
            batch: input_batch(),
            request_id: Some("req-1".to_string()),
        })
        .await
        .unwrap();

    assert_eq!(response.batch.num_rows(), 2);
    assert!(response.batch.schema().field_with_name("score").is_ok());
    let embedding = response
        .batch
        .column_by_name("embedding")
        .unwrap()
        .as_any()
        .downcast_ref::<FixedSizeListArray>()
        .unwrap();
    assert_eq!(embedding.value_length(), 8);

    let score = response
        .batch
        .column_by_name("score")
        .unwrap()
        .as_any()
        .downcast_ref::<Float32Array>()
        .unwrap();
    assert_eq!(score.value(0), 4.0);
    assert_eq!(score.value(1), 6.0);
}

#[tokio::test]
async fn mock_backend_handles_empty_batch() {
    let backend = MockBackend::new("mock-embeddings");
    let batch = RecordBatch::new_empty(Arc::new(Schema::new(vec![
        Field::new("id", DataType::Utf8, false),
        Field::new("feature_1", DataType::Float32, true),
    ])));

    let response = backend
        .infer(InferenceRequest {
            model_name: "mock-embeddings".to_string(),
            batch,
            request_id: None,
        })
        .await
        .unwrap();

    assert_eq!(response.batch.num_rows(), 0);
}

#[test]
fn registry_returns_model_not_found() {
    let registry = BackendRegistry::new();
    let err = match registry.get("missing-model") {
        Ok(_) => panic!("expected model lookup to fail"),
        Err(err) => err,
    };
    assert!(err.to_string().contains("model not found"));
}
