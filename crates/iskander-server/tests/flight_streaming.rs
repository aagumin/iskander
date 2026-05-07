use std::sync::{
    atomic::AtomicU64,
    Arc,
};

use arrow_array::{ArrayRef, Float32Array, RecordBatch, StringArray};
use arrow_flight::{
    decode::{DecodedPayload, FlightDataDecoder},
    encode::FlightDataEncoderBuilder,
    error::FlightError,
    flight_service_server::FlightService,
    FlightData, FlightDescriptor,
};
use arrow_schema::{DataType, Field, Schema};
use async_trait::async_trait;
use futures::{StreamExt, TryStreamExt};
use iskander_core::{
    BackendKind, BackendRegistry, InferenceBackend, InferenceEngine, InferenceError,
    InferenceRequest, InferenceResponse, ModelInputSpec, ModelOutputSpec, ModelSchema,
    SecurityLimits, TensorDType,
};
use iskander_server::flight::exchange_response_stream;
use tonic::{Code, Request};

const MODEL: &str = "test-model";

#[tokio::test]
async fn do_exchange_streams_multiple_batches_with_one_output_schema() {
    let scheduler = test_scheduler();
    let batch1 = input_batch("a", 1.0);
    let batch2 = input_batch("b", 2.0);
    let input = encode_input(MODEL, vec![batch1, batch2]).await;

    let output =
        exchange_response_stream(
            futures::stream::iter(input.into_iter().map(Ok)),
            scheduler,
            Arc::new(AtomicU64::new(1)),
        )
            .try_collect::<Vec<_>>()
            .await
            .expect("exchange succeeds");

    let mut decoder = FlightDataDecoder::new(futures::stream::iter(output.into_iter().map(Ok)));
    let mut schemas = 0;
    let mut rows = Vec::new();
    while let Some(item) = decoder.next().await {
        match item.expect("decode output").payload {
            DecodedPayload::Schema(_) => schemas += 1,
            DecodedPayload::RecordBatch(batch) => rows.push(batch.num_rows()),
            DecodedPayload::None => {}
        }
    }

    assert_eq!(schemas, 1);
    assert_eq!(rows, vec![1, 1]);
}

#[tokio::test]
async fn do_exchange_accepts_descriptor_only_prelude_from_pyarrow() {
    let scheduler = test_scheduler();
    let batch = input_batch("a", 1.0);
    let mut input = vec![descriptor_only(MODEL)];
    input.extend(encode_input_without_descriptor(vec![batch]).await);

    let output =
        exchange_response_stream(
            futures::stream::iter(input.into_iter().map(Ok)),
            scheduler,
            Arc::new(AtomicU64::new(1)),
        )
            .try_collect::<Vec<_>>()
            .await
            .expect("exchange succeeds");

    assert_eq!(decoded_output_rows(output).await, vec![1]);
}

#[tokio::test]
async fn do_exchange_accepts_repeated_same_descriptor_in_stream() {
    let scheduler = test_scheduler();
    let mut input = vec![descriptor_only(MODEL), descriptor_only(MODEL)];
    input.extend(encode_input_without_descriptor(vec![input_batch("a", 1.0)]).await);

    let output =
        exchange_response_stream(
            futures::stream::iter(input.into_iter().map(Ok)),
            scheduler,
            Arc::new(AtomicU64::new(1)),
        )
            .try_collect::<Vec<_>>()
            .await
            .expect("exchange succeeds");

    assert_eq!(decoded_output_rows(output).await, vec![1]);
}

#[tokio::test]
async fn do_exchange_rejects_stream_without_descriptor() {
    let scheduler = test_scheduler();
    let input = encode_input_without_descriptor(vec![input_batch("a", 1.0)]).await;

    let err = exchange_response_stream(
        futures::stream::iter(input.into_iter().map(Ok)),
        scheduler,
        Arc::new(AtomicU64::new(1)),
    )
        .try_collect::<Vec<_>>()
        .await
        .expect_err("missing descriptor should fail");

    assert_eq!(err.code(), Code::InvalidArgument);
    assert!(err
        .message()
        .contains("FlightDescriptor path must include model name"));
}

#[tokio::test]
async fn do_exchange_rejects_changed_model_descriptor_in_stream() {
    let scheduler = test_scheduler();
    let mut input = vec![descriptor_only(MODEL), descriptor_only("other-model")];
    input.extend(encode_input_without_descriptor(vec![input_batch("a", 1.0)]).await);

    let err = exchange_response_stream(
        futures::stream::iter(input.into_iter().map(Ok)),
        scheduler,
        Arc::new(AtomicU64::new(1)),
    )
        .try_collect::<Vec<_>>()
        .await
        .expect_err("changed descriptor should fail");

    assert_eq!(err.code(), Code::InvalidArgument);
    assert!(err.message().contains("model descriptor changed"));
}

#[tokio::test]
async fn get_schema_returns_model_input_and_output_arrow_schemas() {
    let scheduler = test_scheduler();
    let service = iskander_server::flight::InferenceFlightService::new(scheduler);

    let input = service
        .get_schema(Request::new(FlightDescriptor::new_path(vec![
            MODEL.to_string(),
            "input".to_string(),
        ])))
        .await
        .expect("input schema")
        .into_inner();
    let output = service
        .get_schema(Request::new(FlightDescriptor::new_path(vec![
            MODEL.to_string(),
            "output".to_string(),
        ])))
        .await
        .expect("output schema")
        .into_inner();

    let input_schema = arrow_schema::Schema::try_from(input).expect("decode input schema");
    let output_schema = arrow_schema::Schema::try_from(output).expect("decode output schema");

    assert!(input_schema.field_with_name("id").is_ok());
    assert!(output_schema.field_with_name("score").is_ok());
}

#[tokio::test]
async fn get_schema_rejects_invalid_selector() {
    let scheduler = test_scheduler();
    let service = iskander_server::flight::InferenceFlightService::new(scheduler);

    let err = service
        .get_schema(Request::new(FlightDescriptor::new_path(vec![
            MODEL.to_string(),
            "bad".to_string(),
        ])))
        .await
        .expect_err("invalid selector should fail");

    assert_eq!(err.code(), Code::InvalidArgument);
}

#[tokio::test]
async fn get_schema_returns_not_found_for_unknown_model() {
    let scheduler = test_scheduler();
    let service = iskander_server::flight::InferenceFlightService::new(scheduler);

    let err = service
        .get_schema(Request::new(FlightDescriptor::new_path(vec![
            "unknown-model".to_string(),
            "output".to_string(),
        ])))
        .await
        .expect_err("unknown model should fail");

    assert_eq!(err.code(), Code::NotFound);
}

fn test_scheduler() -> Arc<InferenceEngine> {
    let mut registry = BackendRegistry::new();
    registry
        .register(Arc::new(TestBackend::new(MODEL)))
        .unwrap();
    Arc::new(InferenceEngine::new(
        Arc::new(registry),
        SecurityLimits::default(),
    ))
}

fn input_batch(id: &str, feature: f32) -> RecordBatch {
    RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("id", DataType::Utf8, false),
            Field::new("feature_1", DataType::Float32, true),
        ])),
        vec![
            Arc::new(StringArray::from(vec![id])) as ArrayRef,
            Arc::new(Float32Array::from(vec![feature])) as ArrayRef,
        ],
    )
    .expect("input batch")
}

fn descriptor_only(model: &str) -> FlightData {
    FlightData {
        flight_descriptor: Some(FlightDescriptor::new_path(vec![model.to_string()])),
        ..Default::default()
    }
}

async fn encode_input(model: &str, batches: Vec<RecordBatch>) -> Vec<FlightData> {
    FlightDataEncoderBuilder::new()
        .with_schema(batches[0].schema())
        .with_flight_descriptor(Some(FlightDescriptor::new_path(vec![model.to_string()])))
        .build(futures::stream::iter(
            batches.into_iter().map(Ok::<_, FlightError>),
        ))
        .try_collect::<Vec<_>>()
        .await
        .expect("encode input")
}

async fn encode_input_without_descriptor(batches: Vec<RecordBatch>) -> Vec<FlightData> {
    FlightDataEncoderBuilder::new()
        .with_schema(batches[0].schema())
        .build(futures::stream::iter(
            batches.into_iter().map(Ok::<_, FlightError>),
        ))
        .try_collect::<Vec<_>>()
        .await
        .expect("encode input")
}

async fn decoded_output_rows(output: Vec<FlightData>) -> Vec<usize> {
    let mut decoder = FlightDataDecoder::new(futures::stream::iter(output.into_iter().map(Ok)));
    let mut rows = Vec::new();
    while let Some(item) = decoder.next().await {
        if let DecodedPayload::RecordBatch(batch) = item.expect("decode output").payload {
            rows.push(batch.num_rows());
        }
    }
    rows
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
        let scores = Arc::new(Float32Array::from(vec![1.0; rows])) as ArrayRef;
        let batch = RecordBatch::try_new(
            Arc::new(Schema::new(vec![Field::new(
                "score",
                DataType::Float32,
                false,
            )])),
            vec![scores],
        )
        .map_err(|err| InferenceError::Backend(err.to_string()))?;
        Ok(InferenceResponse {
            batch,
            request_id: request.request_id,
        })
    }
}
