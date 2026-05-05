use std::sync::Arc;

use arrow_array::{ArrayRef, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema};

fn main() {
    let batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("id", DataType::Utf8, false),
            Field::new("text", DataType::Utf8, false),
        ])),
        vec![
            Arc::new(StringArray::from(vec!["doc-1", "doc-2"])) as ArrayRef,
            Arc::new(StringArray::from(vec!["hello world", "arrow native inference"])) as ArrayRef,
        ],
    )
    .unwrap();

    println!("send {} rows to text-embeddings over Arrow Flight", batch.num_rows());
}
