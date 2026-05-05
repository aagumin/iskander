use std::sync::Arc;

use arrow_array::{ArrayRef, Float32Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema};
use iskander_backends::MockBackend;
use iskander_core::{BackendRegistry, InferenceRequest, SecurityLimits};
use iskander_server::BatchScheduler;

#[tokio::test]
async fn scheduler_validates_and_runs_mock_backend() {
    let mut registry = BackendRegistry::new();
    registry.register(Arc::new(MockBackend::new("mock-embeddings")));
    let scheduler = BatchScheduler::new(Arc::new(registry), SecurityLimits::default());
    let batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("id", DataType::Utf8, false),
            Field::new("feature_1", DataType::Float32, true),
        ])),
        vec![
            Arc::new(StringArray::from(vec!["a"])) as ArrayRef,
            Arc::new(Float32Array::from(vec![2.5])) as ArrayRef,
        ],
    )
    .unwrap();

    let response = scheduler
        .infer(InferenceRequest {
            model_name: "mock-embeddings".to_string(),
            batch,
            request_id: Some("smoke".to_string()),
        })
        .await
        .unwrap();

    assert_eq!(response.batch.num_rows(), 1);
    assert!(response.batch.column_by_name("embedding").is_some());
}
