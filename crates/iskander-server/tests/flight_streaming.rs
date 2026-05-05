use std::sync::Arc;

use arrow_array::{ArrayRef, Float32Array, RecordBatch, StringArray};
use arrow_flight::{
    decode::{DecodedPayload, FlightDataDecoder},
    encode::FlightDataEncoderBuilder,
    error::FlightError,
    flight_service_server::FlightService,
    FlightData, FlightDescriptor,
};
use arrow_schema::{DataType, Field, Schema};
use futures::{StreamExt, TryStreamExt};
use iskander_backends::MockBackend;
use iskander_core::{BackendRegistry, SecurityLimits};
use iskander_server::{flight::exchange_response_stream, BatchScheduler};
use tonic::Request;

#[tokio::test]
async fn do_exchange_streams_multiple_batches_with_one_output_schema() {
    let scheduler = mock_scheduler();
    let batch1 = input_batch("a", 1.0);
    let batch2 = input_batch("b", 2.0);
    let input = encode_input(vec![batch1, batch2]).await;

    let output =
        exchange_response_stream(futures::stream::iter(input.into_iter().map(Ok)), scheduler)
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
    let scheduler = mock_scheduler();
    let batch = input_batch("a", 1.0);
    let mut input = vec![FlightData {
        flight_descriptor: Some(FlightDescriptor::new_path(vec![
            "mock-embeddings".to_string()
        ])),
        ..Default::default()
    }];
    input.extend(encode_input_without_descriptor(vec![batch]).await);

    let output =
        exchange_response_stream(futures::stream::iter(input.into_iter().map(Ok)), scheduler)
            .try_collect::<Vec<_>>()
            .await
            .expect("exchange succeeds");

    let mut decoder = FlightDataDecoder::new(futures::stream::iter(output.into_iter().map(Ok)));
    let mut rows = Vec::new();
    while let Some(item) = decoder.next().await {
        if let DecodedPayload::RecordBatch(batch) = item.expect("decode output").payload {
            rows.push(batch.num_rows());
        }
    }

    assert_eq!(rows, vec![1]);
}

#[tokio::test]
async fn get_schema_returns_model_input_and_output_arrow_schemas() {
    let scheduler = mock_scheduler();
    let service = iskander_server::flight::InferenceFlightService::new(scheduler);

    let input = service
        .get_schema(Request::new(FlightDescriptor::new_path(vec![
            "mock-embeddings".to_string(),
            "input".to_string(),
        ])))
        .await
        .expect("input schema")
        .into_inner();
    let output = service
        .get_schema(Request::new(FlightDescriptor::new_path(vec![
            "mock-embeddings".to_string(),
            "output".to_string(),
        ])))
        .await
        .expect("output schema")
        .into_inner();

    let input_schema = arrow_schema::Schema::try_from(input).expect("decode input schema");
    let output_schema = arrow_schema::Schema::try_from(output).expect("decode output schema");

    assert!(input_schema.field_with_name("id").is_ok());
    assert!(output_schema.field_with_name("embedding").is_ok());
}

fn mock_scheduler() -> Arc<BatchScheduler> {
    let mut registry = BackendRegistry::new();
    registry.register(Arc::new(MockBackend::new("mock-embeddings")));
    Arc::new(BatchScheduler::new(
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

async fn encode_input(batches: Vec<RecordBatch>) -> Vec<FlightData> {
    FlightDataEncoderBuilder::new()
        .with_schema(batches[0].schema())
        .with_flight_descriptor(Some(FlightDescriptor::new_path(vec![
            "mock-embeddings".to_string()
        ])))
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
