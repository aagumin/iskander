use std::sync::Arc;

use arrow_array::{ArrayRef, Float32Array, RecordBatch, StringArray, StructArray};
use arrow_schema::{DataType, Field, Fields, Schema};

fn main() {
    let user_features = StructArray::new(
        Fields::from(vec![Field::new("affinity", DataType::Float32, true)]),
        vec![Arc::new(Float32Array::from(vec![0.1, 0.2])) as ArrayRef],
        None,
    );
    let item_features = StructArray::new(
        Fields::from(vec![Field::new("quality", DataType::Float32, true)]),
        vec![Arc::new(Float32Array::from(vec![9.0, 4.0])) as ArrayRef],
        None,
    );
    let batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("user_id", DataType::Utf8, false),
            Field::new("item_id", DataType::Utf8, false),
            Field::new(
                "user_features",
                DataType::Struct(Fields::from(vec![Field::new(
                    "affinity",
                    DataType::Float32,
                    true,
                )])),
                true,
            ),
            Field::new(
                "item_features",
                DataType::Struct(Fields::from(vec![Field::new(
                    "quality",
                    DataType::Float32,
                    true,
                )])),
                true,
            ),
        ])),
        vec![
            Arc::new(StringArray::from(vec!["u1", "u1"])) as ArrayRef,
            Arc::new(StringArray::from(vec!["i1", "i2"])) as ArrayRef,
            Arc::new(user_features) as ArrayRef,
            Arc::new(item_features) as ArrayRef,
        ],
    )
    .unwrap();

    println!("send {} rows to recommendation-rerank over Arrow Flight", batch.num_rows());
}
