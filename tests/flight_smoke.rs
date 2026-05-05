use std::sync::Arc;

use arrow_array::{ArrayRef, Float32Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema};
use async_trait::async_trait;
use iskander_core::{
    BackendKind, BackendRegistry, InferenceBackend, InferenceError, InferenceRequest,
    InferenceResponse, ModelInputSpec, ModelOutputSpec, ModelSchema, SecurityLimits, TensorDType,
};
use iskander_server::BatchScheduler;

#[tokio::test]
async fn scheduler_validates_and_runs_backend() {
    let mut registry = BackendRegistry::new();
    registry
        .register(Arc::new(TestBackend::new("test-model")))
        .unwrap();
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
            model_name: "test-model".to_string(),
            batch,
            request_id: Some("smoke".to_string()),
            scheduler_wait_timeout_ms: None,
        })
        .await
        .unwrap();

    assert_eq!(response.batch.num_rows(), 1);
    assert!(response.batch.column_by_name("score").is_some());
}

struct TestBackend {
    schema: ModelSchema,
}

impl TestBackend {
    fn new(model_name: &str) -> Self {
        Self {
            schema: ModelSchema {
                model_name: model_name.to_string(),
                version: None,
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
            },
        }
    }
}

#[async_trait]
impl InferenceBackend for TestBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::Onnx
    }

    fn name(&self) -> &str {
        "test"
    }

    fn schema(&self) -> &ModelSchema {
        &self.schema
    }

    async fn infer(&self, request: InferenceRequest) -> Result<InferenceResponse, InferenceError> {
        let rows = request.batch.num_rows();
        let ids = request
            .batch
            .column_by_name("id")
            .ok_or_else(|| InferenceError::Schema("missing id".to_string()))?
            .clone();
        let scores = Arc::new(Float32Array::from(vec![1.0; rows])) as ArrayRef;
        let batch = RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("id", DataType::Utf8, false),
                Field::new("score", DataType::Float32, false),
            ])),
            vec![ids, scores],
        )
        .map_err(|err| InferenceError::Backend(err.to_string()))?;
        Ok(InferenceResponse {
            batch,
            request_id: request.request_id,
        })
    }
}
