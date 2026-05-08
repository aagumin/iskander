use std::sync::Arc;

use arrow_array::{ArrayRef, FixedSizeListArray, Float32Array, Int64Array, RecordBatch};
use arrow_schema::{DataType, Field, Schema};
use async_trait::async_trait;
use iskander_core::{
    BackendKind, BackendRegistry, InferenceBackend, InferenceEngine, InferenceError,
    InferenceRequest, InferenceResponse, ModelInputSpec, ModelOutputSpec, ModelSchema,
    SecurityLimits, TensorDType,
};
use iskander_server::oip::{
    proto::{self, grpc_inference_service_server::GrpcInferenceServiceServer},
    InferenceOipService,
};
use tokio::sync::oneshot;
use tonic::transport::Server;
use tonic::{Code, Request};

const MODEL: &str = "movielens-two-tower";

#[tokio::test]
async fn server_live_and_ready_report_true() {
    use proto::grpc_inference_service_server::GrpcInferenceService;

    let service = InferenceOipService::new(test_scheduler());

    let live = service
        .server_live(Request::new(proto::ServerLiveRequest {}))
        .await
        .expect("server live")
        .into_inner();
    let ready = service
        .server_ready(Request::new(proto::ServerReadyRequest {}))
        .await
        .expect("server ready")
        .into_inner();

    assert!(live.live);
    assert!(ready.ready);
}

#[tokio::test]
async fn model_ready_and_metadata_follow_registry_state() {
    use proto::grpc_inference_service_server::GrpcInferenceService;

    let service = InferenceOipService::new(test_scheduler());

    let ready = service
        .model_ready(Request::new(proto::ModelReadyRequest {
            name: MODEL.to_string(),
            version: String::new(),
        }))
        .await
        .expect("model ready")
        .into_inner();
    assert!(ready.ready);

    let metadata = service
        .model_metadata(Request::new(proto::ModelMetadataRequest {
            name: MODEL.to_string(),
            version: String::new(),
        }))
        .await
        .expect("metadata")
        .into_inner();

    assert_eq!(metadata.name, MODEL);
    assert_eq!(metadata.platform, "iskander-onnx");
    assert_eq!(metadata.inputs.len(), 2);
    assert_eq!(metadata.inputs[0].name, "user_id");
    assert_eq!(metadata.inputs[0].datatype, "INT64");
    assert_eq!(metadata.inputs[0].shape, vec![-1]);
    assert_eq!(metadata.outputs.len(), 3);
    assert_eq!(metadata.outputs[0].name, "score");
    assert_eq!(metadata.outputs[0].shape, vec![-1, 1]);
    assert_eq!(metadata.outputs[1].name, "user_embedding");
    assert_eq!(metadata.outputs[1].shape, vec![-1, 2]);
}

#[tokio::test]
async fn model_ready_returns_not_found_for_unknown_model() {
    use proto::grpc_inference_service_server::GrpcInferenceService;

    let service = InferenceOipService::new(test_scheduler());

    let err = service
        .model_metadata(Request::new(proto::ModelMetadataRequest {
            name: "unknown-model".to_string(),
            version: String::new(),
        }))
        .await
        .expect_err("unknown model should fail");

    assert_eq!(err.code(), Code::NotFound);
}

#[tokio::test]
async fn model_infer_converts_int64_inputs_and_fp32_outputs() {
    use proto::grpc_inference_service_server::GrpcInferenceService;

    let service = InferenceOipService::new(test_scheduler());

    let response = service
        .model_infer(Request::new(proto::ModelInferRequest {
            model_name: MODEL.to_string(),
            model_version: String::new(),
            id: "req-1".to_string(),
            parameters: Default::default(),
            inputs: vec![
                infer_input("user_id", &[42, 7]),
                infer_input("movie_id", &[10, 999]),
            ],
            outputs: vec![],
            raw_input_contents: vec![],
        }))
        .await
        .expect("infer")
        .into_inner();

    assert_eq!(response.model_name, MODEL);
    assert_eq!(response.id, "req-1");
    assert_eq!(response.outputs.len(), 3);
    assert_eq!(response.outputs[0].name, "score");
    assert_eq!(response.outputs[0].datatype, "FP32");
    assert_eq!(response.outputs[0].shape, vec![2, 1]);
    assert_eq!(
        response.outputs[0].contents.as_ref().unwrap().fp32_contents,
        vec![1.0, 2.0]
    );
    assert_eq!(response.outputs[1].name, "user_embedding");
    assert_eq!(response.outputs[1].shape, vec![2, 2]);
    assert_eq!(
        response.outputs[1].contents.as_ref().unwrap().fp32_contents,
        vec![0.5, 1.5, 2.5, 3.5]
    );
}

#[tokio::test]
async fn model_infer_rejects_invalid_datatype() {
    use proto::grpc_inference_service_server::GrpcInferenceService;

    let service = InferenceOipService::new(test_scheduler());

    let err = service
        .model_infer(Request::new(proto::ModelInferRequest {
            model_name: MODEL.to_string(),
            model_version: String::new(),
            id: String::new(),
            parameters: Default::default(),
            inputs: vec![
                proto::model_infer_request::InferInputTensor {
                    name: "user_id".to_string(),
                    datatype: "FP32".to_string(),
                    shape: vec![1],
                    parameters: Default::default(),
                    contents: Some(proto::InferTensorContents {
                        fp32_contents: vec![1.0],
                        ..Default::default()
                    }),
                },
                infer_input("movie_id", &[10]),
            ],
            outputs: vec![],
            raw_input_contents: vec![],
        }))
        .await
        .expect_err("invalid datatype should fail");

    assert_eq!(err.code(), Code::InvalidArgument);
}

#[tokio::test]
async fn grpc_inference_service_server_serves_and_shuts_down() {
    let addr = "127.0.0.1:0".parse().expect("socket addr");
    let (tx, rx) = oneshot::channel::<()>();
    let service = InferenceOipService::new(test_scheduler());

    let server = tokio::spawn(async move {
        Server::builder()
            .add_service(GrpcInferenceServiceServer::new(service))
            .serve_with_shutdown(addr, async move {
                let _ = rx.await;
            })
            .await
    });

    tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    let _ = tx.send(());
    let result = tokio::time::timeout(std::time::Duration::from_secs(2), server)
        .await
        .expect("server should exit")
        .expect("join should succeed");
    result.expect("OIP server should return ok");
}

fn infer_input(name: &str, values: &[i64]) -> proto::model_infer_request::InferInputTensor {
    proto::model_infer_request::InferInputTensor {
        name: name.to_string(),
        datatype: "INT64".to_string(),
        shape: vec![values.len() as i64],
        parameters: Default::default(),
        contents: Some(proto::InferTensorContents {
            int64_contents: values.to_vec(),
            ..Default::default()
        }),
    }
}

fn test_scheduler() -> Arc<InferenceEngine> {
    let mut registry = BackendRegistry::new();
    registry
        .register(Arc::new(TestBackend::new(MODEL)))
        .expect("register backend");
    Arc::new(InferenceEngine::new(
        Arc::new(registry),
        SecurityLimits::default(),
    ))
}

struct TestBackend {
    schema: ModelSchema,
}

impl TestBackend {
    fn new(model_name: &str) -> Self {
        Self {
            schema: ModelSchema {
                model_name: model_name.to_string(),
                version: Some("1".to_string()),
                inputs: vec![
                    ModelInputSpec {
                        name: "user_id".to_string(),
                        dtype: TensorDType::I64,
                        shape: vec![],
                        required: true,
                    },
                    ModelInputSpec {
                        name: "movie_id".to_string(),
                        dtype: TensorDType::I64,
                        shape: vec![],
                        required: true,
                    },
                ],
                outputs: vec![
                    ModelOutputSpec {
                        name: "score".to_string(),
                        dtype: TensorDType::F32,
                        shape: vec![1],
                    },
                    ModelOutputSpec {
                        name: "user_embedding".to_string(),
                        dtype: TensorDType::F32,
                        shape: vec![2],
                    },
                    ModelOutputSpec {
                        name: "movie_embedding".to_string(),
                        dtype: TensorDType::F32,
                        shape: vec![2],
                    },
                ],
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
        let score_values = Arc::new(Float32Array::from_iter_values(
            (0..rows).map(|index| (index + 1) as f32),
        )) as ArrayRef;
        let score = Arc::new(
            FixedSizeListArray::try_new(
                Arc::new(Field::new("item", DataType::Float32, false)),
                1,
                score_values,
                None,
            )
            .map_err(|err| InferenceError::Backend(err.to_string()))?,
        ) as ArrayRef;
        let user_embedding_values =
            Arc::new(Float32Array::from(vec![0.5_f32, 1.5, 2.5, 3.5])) as ArrayRef;
        let movie_embedding_values =
            Arc::new(Float32Array::from(vec![10.0_f32, 11.0, 12.0, 13.0])) as ArrayRef;
        let user_embedding = Arc::new(
            FixedSizeListArray::try_new(
                Arc::new(Field::new("item", DataType::Float32, false)),
                2,
                user_embedding_values,
                None,
            )
            .map_err(|err| InferenceError::Backend(err.to_string()))?,
        ) as ArrayRef;
        let movie_embedding = Arc::new(
            FixedSizeListArray::try_new(
                Arc::new(Field::new("item", DataType::Float32, false)),
                2,
                movie_embedding_values,
                None,
            )
            .map_err(|err| InferenceError::Backend(err.to_string()))?,
        ) as ArrayRef;
        let batch = RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new(
                    "score",
                    DataType::FixedSizeList(
                        Arc::new(Field::new("item", DataType::Float32, false)),
                        1,
                    ),
                    false,
                ),
                Field::new(
                    "user_embedding",
                    DataType::FixedSizeList(
                        Arc::new(Field::new("item", DataType::Float32, false)),
                        2,
                    ),
                    false,
                ),
                Field::new(
                    "movie_embedding",
                    DataType::FixedSizeList(
                        Arc::new(Field::new("item", DataType::Float32, false)),
                        2,
                    ),
                    false,
                ),
            ])),
            vec![score, user_embedding, movie_embedding],
        )
        .map_err(|err| InferenceError::Backend(err.to_string()))?;

        let user_ids = request
            .batch
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .expect("user_id int64");
        let movie_ids = request
            .batch
            .column(1)
            .as_any()
            .downcast_ref::<Int64Array>()
            .expect("movie_id int64");
        assert_eq!(user_ids.values(), &[42, 7]);
        assert_eq!(movie_ids.values(), &[10, 999]);

        Ok(InferenceResponse {
            batch,
            request_id: request.request_id,
        })
    }
}
