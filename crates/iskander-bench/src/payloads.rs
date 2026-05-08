use std::sync::Arc;

use arrow_array::{ArrayRef, Int64Array, RecordBatch};
use arrow_flight::{
    encode::FlightDataEncoderBuilder, error::FlightError, FlightData, FlightDescriptor,
};
use arrow_schema::{DataType, Field, Schema};
use futures::TryStreamExt;
use iskander_server::oip::proto;

pub fn build_movielens_batch(batch_size: usize) -> RecordBatch {
    let schema = Arc::new(Schema::new(vec![
        Field::new("user_id", DataType::Int64, false),
        Field::new("movie_id", DataType::Int64, false),
    ]));
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int64Array::from(cycle_values(
                [42, 100, 7, 305],
                batch_size,
            ))) as ArrayRef,
            Arc::new(Int64Array::from(cycle_values(
                [10, 150, 42, 999],
                batch_size,
            ))) as ArrayRef,
        ],
    )
    .expect("movielens benchmark batch should be valid")
}

pub async fn encode_flight_request(
    model_name: &str,
    batch: RecordBatch,
) -> Result<Vec<FlightData>, FlightError> {
    FlightDataEncoderBuilder::new()
        .with_schema(batch.schema())
        .with_flight_descriptor(Some(FlightDescriptor::new_path(vec![
            model_name.to_string()
        ])))
        .build(futures::stream::iter([Ok::<_, FlightError>(batch)]))
        .try_collect()
        .await
}

pub fn build_oip_request(
    model_name: &str,
    batch_size: usize,
    request_id: String,
) -> proto::ModelInferRequest {
    proto::ModelInferRequest {
        model_name: model_name.to_string(),
        model_version: String::new(),
        id: request_id,
        parameters: Default::default(),
        inputs: vec![
            infer_input("user_id", cycle_values([42, 100, 7, 305], batch_size)),
            infer_input("movie_id", cycle_values([10, 150, 42, 999], batch_size)),
        ],
        outputs: vec![],
        raw_input_contents: vec![],
    }
}

fn infer_input(name: &str, values: Vec<i64>) -> proto::model_infer_request::InferInputTensor {
    proto::model_infer_request::InferInputTensor {
        name: name.to_string(),
        datatype: "INT64".to_string(),
        shape: vec![values.len() as i64],
        parameters: Default::default(),
        contents: Some(proto::InferTensorContents {
            int64_contents: values,
            ..Default::default()
        }),
    }
}

fn cycle_values<const N: usize>(values: [i64; N], batch_size: usize) -> Vec<i64> {
    (0..batch_size).map(|index| values[index % N]).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn movielens_batch_uses_expected_pattern() {
        let batch = build_movielens_batch(5);
        let user_ids = batch
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        let movie_ids = batch
            .column(1)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();

        assert_eq!(user_ids.values(), &[42, 100, 7, 305, 42]);
        assert_eq!(movie_ids.values(), &[10, 150, 42, 999, 10]);
    }
}
