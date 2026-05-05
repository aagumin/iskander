use std::{
    fs,
    time::{SystemTime, UNIX_EPOCH},
};

use iskander_core::{InferenceMetric, InferenceMetricErrorKind, InferenceOutcome, MetricsSink};
use iskander_server::profiling::JsonlMetricsSink;

#[test]
fn jsonl_metrics_sink_writes_inference_events() {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("system time before epoch")
        .as_nanos();
    let path = std::env::temp_dir().join(format!("iskander-profile-{now}.jsonl"));
    let sink = JsonlMetricsSink::new(&path).expect("create profiler sink");

    sink.record_inference(InferenceMetric {
        request_id: Some("req-1".to_string()),
        model_name: "dynamic-mlp".to_string(),
        backend_name: "dynamic-mlp".to_string(),
        batch_rows: 16,
        batch_columns: 1,
        estimated_batch_bytes: 62_720,
        validation_duration_ms: 1,
        validation_duration_us: 1_200,
        inference_duration_ms: 2,
        inference_duration_us: 2_300,
        outcome: InferenceOutcome::Success,
        error_kind: None,
    });

    drop(sink);
    let jsonl = fs::read_to_string(&path).expect("read profiler jsonl");
    let _ = fs::remove_file(&path);

    assert!(jsonl.contains(r#""event":"inference""#));
    assert!(jsonl.contains(r#""model_name":"dynamic-mlp""#));
    assert!(jsonl.contains(r#""batch_rows":16"#));
    assert!(jsonl.contains(r#""validation_duration_ms":1"#));
    assert!(jsonl.contains(r#""validation_duration_us":1200"#));
    assert!(jsonl.contains(r#""inference_duration_ms":2"#));
    assert!(jsonl.contains(r#""inference_duration_us":2300"#));
    assert!(jsonl.contains(r#""outcome":"success""#));
}

#[test]
fn jsonl_metrics_sink_flushes_event_without_drop() {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("system time before epoch")
        .as_nanos();
    let path = std::env::temp_dir().join(format!("iskander-profile-flush-{now}.jsonl"));
    let sink = JsonlMetricsSink::new(&path).expect("create profiler sink");

    sink.record_inference(InferenceMetric {
        request_id: None,
        model_name: "dynamic-mlp".to_string(),
        backend_name: "onnx".to_string(),
        batch_rows: 1,
        batch_columns: 1,
        estimated_batch_bytes: 3336,
        validation_duration_ms: 0,
        validation_duration_us: 120,
        inference_duration_ms: 0,
        inference_duration_us: 240,
        outcome: InferenceOutcome::Failure,
        error_kind: Some(InferenceMetricErrorKind::Backend),
    });

    let jsonl = fs::read_to_string(&path).expect("read profiler jsonl before drop");
    drop(sink);
    let _ = fs::remove_file(&path);

    assert!(jsonl.ends_with('\n'));
    assert!(jsonl.contains(r#""model_name":"dynamic-mlp""#));
    assert!(jsonl.contains(r#""outcome":"failure""#));
    assert!(jsonl.contains(r#""error_kind":"backend""#));
}

#[test]
fn jsonl_metrics_sink_can_buffer_flushes() {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("system time before epoch")
        .as_nanos();
    let path = std::env::temp_dir().join(format!("iskander-profile-buffered-{now}.jsonl"));
    let sink = JsonlMetricsSink::with_flush_every(&path, 2).expect("create profiler sink");

    sink.record_inference(test_metric("req-1"));
    let before_flush = fs::read_to_string(&path).expect("read profiler jsonl before threshold");
    assert_eq!(before_flush, "");

    sink.record_inference(test_metric("req-2"));
    let after_flush = fs::read_to_string(&path).expect("read profiler jsonl after threshold");
    drop(sink);
    let _ = fs::remove_file(&path);

    assert!(after_flush.contains(r#""request_id":"req-1""#));
    assert!(after_flush.contains(r#""request_id":"req-2""#));
}

#[test]
fn jsonl_metrics_sink_creates_parent_directory() {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("system time before epoch")
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("iskander-profile-dir-{now}"));
    let path = dir.join("profile.jsonl");

    let sink = JsonlMetricsSink::new(&path).expect("create profiler sink with missing parent");
    drop(sink);

    assert!(path.exists());
    let _ = fs::remove_file(&path);
    let _ = fs::remove_dir(&dir);
}

fn test_metric(request_id: &str) -> InferenceMetric {
    InferenceMetric {
        request_id: Some(request_id.to_string()),
        model_name: "dynamic-mlp".to_string(),
        backend_name: "onnx".to_string(),
        batch_rows: 1,
        batch_columns: 1,
        estimated_batch_bytes: 3336,
        validation_duration_ms: 0,
        validation_duration_us: 120,
        inference_duration_ms: 0,
        inference_duration_us: 240,
        outcome: InferenceOutcome::Success,
        error_kind: None,
    }
}
