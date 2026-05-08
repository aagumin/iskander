use std::sync::Arc;

use arrow_array::{ArrayRef, FixedSizeListArray, Float32Array, Int64Array, RecordBatch};
use arrow_flight::flight_service_server::FlightServiceServer;
use arrow_schema::{DataType, Field, Schema};
use async_trait::async_trait;
use iskander_bench::{run_benchmark, BenchmarkConfig, Transport};
use iskander_core::{
    BackendKind, BackendRegistry, InferenceBackend, InferenceEngine, InferenceError,
    InferenceRequest, InferenceResponse, ModelInputSpec, ModelOutputSpec, ModelSchema,
    SecurityLimits, TensorDType,
};
use iskander_server::{
    flight::InferenceFlightService,
    oip::{proto::grpc_inference_service_server::GrpcInferenceServiceServer, InferenceOipService},
};
use tokio::sync::oneshot;
use tokio_stream::wrappers::TcpListenerStream;
use tonic::transport::Server;

const MODEL: &str = "movielens-two-tower";

#[tokio::test]
async fn benchmark_runner_smoke_for_flight() {
    let addr = spawn_flight_server().await;
    let result = run_benchmark(base_config(Transport::Flight, addr))
        .await
        .expect("flight benchmark should succeed");

    assert!(result.summary.total_requests > 0);
    assert_eq!(result.summary.failed_requests, 0);
    assert_eq!(result.row.sut_id, "iskander-flight");
}

#[tokio::test]
async fn benchmark_runner_smoke_for_oip() {
    let addr = spawn_oip_server().await;
    let result = run_benchmark(base_config(Transport::Oip, addr))
        .await
        .expect("oip benchmark should succeed");

    assert!(result.summary.total_requests > 0);
    assert_eq!(result.summary.failed_requests, 0);
    assert_eq!(result.row.sut_id, "iskander-oip");
}

fn base_config(transport: Transport, addr: String) -> BenchmarkConfig {
    BenchmarkConfig {
        transport,
        endpoint: format!("http://{addr}"),
        model_name: MODEL.to_string(),
        batch_size: 16,
        connections: 2,
        offered_rate_rps: 20.0,
        warmup_seconds: 0,
        measure_seconds: 1,
        request_timeout_ms: 5_000,
        summary_json: None,
        benchmark_runs_csv: None,
        benchmark_report_id: "test".to_string(),
        benchmark_run_id: None,
        benchmark_layer: "matched-baseline".to_string(),
        benchmark_phase: "rate-sweep".to_string(),
        benchmark_repeat_index: 1,
        benchmark_server_cpu_percent: None,
        benchmark_server_rss_mib: None,
        benchmark_client_cpu_percent: None,
        benchmark_client_limited: false,
        benchmark_invalid_run: false,
        benchmark_notes: String::new(),
        sut_id: None,
        sut_name: None,
    }
}

async fn spawn_flight_server() -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind flight listener");
    let addr = listener.local_addr().expect("flight local addr");
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
    tokio::spawn(async move {
        Server::builder()
            .add_service(FlightServiceServer::new(InferenceFlightService::new(
                test_scheduler(),
            )))
            .serve_with_incoming_shutdown(TcpListenerStream::new(listener), async move {
                let _ = shutdown_rx.await;
            })
            .await
            .expect("flight server");
    });
    std::mem::forget(shutdown_tx);
    addr.to_string()
}

async fn spawn_oip_server() -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind oip listener");
    let addr = listener.local_addr().expect("oip local addr");
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
    tokio::spawn(async move {
        Server::builder()
            .add_service(GrpcInferenceServiceServer::new(InferenceOipService::new(
                test_scheduler(),
            )))
            .serve_with_incoming_shutdown(TcpListenerStream::new(listener), async move {
                let _ = shutdown_rx.await;
            })
            .await
            .expect("oip server");
    });
    std::mem::forget(shutdown_tx);
    addr.to_string()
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
        let user_ids = request
            .batch
            .column_by_name("user_id")
            .expect("user_id")
            .as_any()
            .downcast_ref::<Int64Array>()
            .expect("user_id int64");
        let rows = user_ids.len();

        let scores = Arc::new(Float32Array::from_iter_values(
            (0..rows).map(|idx| idx as f32 + 1.0),
        )) as ArrayRef;
        let user_values = Arc::new(Float32Array::from_iter_values(
            (0..rows * 2).map(|idx| idx as f32 + 0.5),
        )) as ArrayRef;
        let movie_values = Arc::new(Float32Array::from_iter_values(
            (0..rows * 2).map(|idx| idx as f32 + 10.5),
        )) as ArrayRef;

        let output = RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("score", DataType::Float32, false),
                Field::new(
                    "user_embedding",
                    DataType::FixedSizeList(
                        Arc::new(Field::new("item", DataType::Float32, true)),
                        2,
                    ),
                    false,
                ),
                Field::new(
                    "movie_embedding",
                    DataType::FixedSizeList(
                        Arc::new(Field::new("item", DataType::Float32, true)),
                        2,
                    ),
                    false,
                ),
            ])),
            vec![
                scores,
                Arc::new(
                    FixedSizeListArray::try_new(
                        Arc::new(Field::new("item", DataType::Float32, true)),
                        2,
                        user_values,
                        None,
                    )
                    .expect("user embedding"),
                ) as ArrayRef,
                Arc::new(
                    FixedSizeListArray::try_new(
                        Arc::new(Field::new("item", DataType::Float32, true)),
                        2,
                        movie_values,
                        None,
                    )
                    .expect("movie embedding"),
                ) as ArrayRef,
            ],
        )
        .expect("output batch");

        Ok(InferenceResponse {
            batch: output,
            request_id: request.request_id,
        })
    }
}
