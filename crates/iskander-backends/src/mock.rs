use std::sync::Arc;

use arrow_array::{Array, ArrayRef, FixedSizeListArray, Float32Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema};
use async_trait::async_trait;
use iskander_core::{
    BackendKind, InferenceBackend, InferenceError, InferenceRequest, InferenceResponse,
    ModelInputSpec, ModelOutputSpec, ModelSchema, TensorDType,
};

pub struct MockBackend {
    schema: ModelSchema,
}

impl MockBackend {
    pub fn new(model_name: impl Into<String>) -> Self {
        let model_name = model_name.into();
        Self {
            schema: ModelSchema {
                model_name,
                version: Some("mock-v1".to_string()),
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
                    ModelInputSpec {
                        name: "feature_2".to_string(),
                        dtype: TensorDType::F32,
                        shape: vec![],
                        required: false,
                    },
                ],
                outputs: vec![
                    ModelOutputSpec {
                        name: "id".to_string(),
                        dtype: TensorDType::Utf8,
                        shape: vec![],
                    },
                    ModelOutputSpec {
                        name: "score".to_string(),
                        dtype: TensorDType::F32,
                        shape: vec![],
                    },
                    ModelOutputSpec {
                        name: "embedding".to_string(),
                        dtype: TensorDType::F32,
                        shape: vec![8],
                    },
                ],
            },
        }
    }
}

#[async_trait]
impl InferenceBackend for MockBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::Mock
    }

    fn name(&self) -> &str {
        "mock"
    }

    fn schema(&self) -> &ModelSchema {
        &self.schema
    }

    async fn infer(&self, request: InferenceRequest) -> Result<InferenceResponse, InferenceError> {
        let input = request.batch;
        let rows = input.num_rows();
        let ids = input
            .column_by_name("id")
            .ok_or_else(|| InferenceError::Backend("missing id column".to_string()))?
            .as_any()
            .downcast_ref::<StringArray>()
            .ok_or_else(|| InferenceError::Backend("id column must be utf8".to_string()))?;

        let mut out_ids = Vec::with_capacity(rows);
        let mut scores = Vec::with_capacity(rows);
        let mut embeddings = Vec::with_capacity(rows * 8);
        let feature_columns = input
            .schema()
            .fields()
            .iter()
            .enumerate()
            .filter(|(_, field)| field.name().starts_with("feature_"))
            .filter_map(|(idx, _)| input.column(idx).as_any().downcast_ref::<Float32Array>())
            .collect::<Vec<_>>();

        for row in 0..rows {
            out_ids.push(ids.value(row).to_string());
            let feature_sum = feature_columns
                .iter()
                .map(|array| {
                    if array.is_null(row) {
                        0.0
                    } else {
                        array.value(row)
                    }
                })
                .sum::<f32>();
            let score = if feature_columns.is_empty() {
                row as f32
            } else {
                feature_sum
            };
            scores.push(score);
            for dim in 0..8 {
                embeddings.push((row as f32 + dim as f32) / 8.0);
            }
        }

        let id_array = Arc::new(StringArray::from(out_ids)) as ArrayRef;
        let score_array = Arc::new(Float32Array::from(scores)) as ArrayRef;
        let values = Arc::new(Float32Array::from(embeddings)) as ArrayRef;
        let embedding_array = Arc::new(
            FixedSizeListArray::try_new(
                Arc::new(Field::new("item", DataType::Float32, true)),
                8,
                values,
                None,
            )
            .map_err(|err| InferenceError::Backend(err.to_string()))?,
        ) as ArrayRef;

        let output_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Utf8, false),
            Field::new("score", DataType::Float32, false),
            Field::new(
                "embedding",
                DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), 8),
                false,
            ),
        ]));
        let batch =
            RecordBatch::try_new(output_schema, vec![id_array, score_array, embedding_array])
                .map_err(|err| InferenceError::Backend(err.to_string()))?;

        Ok(InferenceResponse {
            batch,
            request_id: request.request_id,
        })
    }
}
