use arrow_array::RecordBatch;

#[derive(Debug)]
pub struct InferenceRequest {
    pub model_name: String,
    pub batch: RecordBatch,
    pub request_id: Option<String>,
    pub scheduler_wait_timeout_ms: Option<u64>,
}

#[derive(Debug)]
pub struct InferenceResponse {
    pub batch: RecordBatch,
    pub request_id: Option<String>,
}

pub fn estimate_record_batch_bytes(batch: &RecordBatch) -> usize {
    batch
        .columns()
        .iter()
        .map(|column| column.get_array_memory_size())
        .sum()
}
