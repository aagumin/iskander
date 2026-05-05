use std::sync::Arc;

use arrow_array::{ArrayRef, Float32Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema};

fn main() {
    let batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("entity_id", DataType::Utf8, false),
            Field::new("feature_1", DataType::Float32, true),
            Field::new("feature_2", DataType::Float32, true),
        ])),
        vec![
            Arc::new(StringArray::from(vec!["acct-1", "acct-2"])) as ArrayRef,
            Arc::new(Float32Array::from(vec![0.5, 0.7])) as ArrayRef,
            Arc::new(Float32Array::from(vec![10.0, 20.0])) as ArrayRef,
        ],
    )
    .unwrap();

    println!("send {} rows to tabular-scoring over Arrow Flight", batch.num_rows());
}
