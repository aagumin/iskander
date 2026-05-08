use std::time::{Duration, Instant};

use tokio::sync::mpsc;

use crate::{
    cli::{BenchmarkConfig, Transport},
    clients::{
        default_sut_identity, request_label, request_type_label, ClientError, TransportClient,
    },
    output::{
        append_run_row_csv, percentile, write_summary_json, BenchmarkRow, BenchmarkSummary,
        LatencySummary, TransferTotals,
    },
    payloads::build_movielens_batch,
};

#[derive(Debug, thiserror::Error)]
pub enum BenchmarkError {
    #[error("benchmark configuration is invalid: {0}")]
    InvalidConfig(String),
    #[error("benchmark transport setup failed: {0}")]
    Client(#[from] ClientError),
    #[error("benchmark io failed: {0}")]
    Io(#[from] std::io::Error),
    #[error("benchmark worker task failed: {0}")]
    Join(#[from] tokio::task::JoinError),
}

#[derive(Debug, Clone)]
pub struct BenchmarkRunResult {
    pub summary: BenchmarkSummary,
    pub row: BenchmarkRow,
}

#[derive(Debug, Clone, Copy)]
pub struct TransportCallResult {
    pub rows: usize,
    pub request_bytes: usize,
    pub response_bytes: usize,
}

#[derive(Debug)]
struct WorkItem {
    request_id: u64,
    measured: bool,
}

#[derive(Debug)]
struct Sample {
    measured: bool,
    latency_us: u64,
    rows: u64,
    request_bytes: u64,
    response_bytes: u64,
    failed: bool,
}

#[derive(Debug, Default)]
struct SampleCollector {
    latencies_us: Vec<u64>,
    total_requests: u64,
    failed_requests: u64,
    dropped_requests: u64,
    total_rows: u64,
    total_request_bytes: u64,
    total_response_bytes: u64,
}

pub async fn run_benchmark(config: BenchmarkConfig) -> Result<BenchmarkRunResult, BenchmarkError> {
    validate_config(&config)?;

    let batch = build_movielens_batch(config.batch_size);
    let request_name = request_label(config.transport, &config.model_name, config.batch_size);
    let request_type = request_type_label(config.transport).to_string();
    let (default_sut_id, default_sut_name) = default_sut_identity(config.transport);
    let sut_id = config
        .sut_id
        .clone()
        .unwrap_or_else(|| default_sut_id.to_string());
    let sut_name = config
        .sut_name
        .clone()
        .unwrap_or_else(|| default_sut_name.to_string());
    let client_limited_hint = config.benchmark_client_limited;

    let (sample_tx, mut sample_rx) = mpsc::unbounded_channel::<Sample>();
    let mut work_txs = Vec::with_capacity(config.connections);
    let mut worker_handles = Vec::with_capacity(config.connections);
    for _ in 0..config.connections {
        let (work_tx, mut work_rx) = mpsc::channel::<WorkItem>(1024);
        let mut client = TransportClient::connect(
            config.transport,
            &config.endpoint,
            &config.model_name,
            &batch,
            config.request_timeout_ms,
        )
        .await?;
        let sample_tx = sample_tx.clone();
        let worker = tokio::spawn(async move {
            while let Some(item) = work_rx.recv().await {
                let started = Instant::now();
                let result = client.send(item.request_id).await;
                let latency_us = started.elapsed().as_micros() as u64;
                match result {
                    Ok(call) => {
                        let _ = sample_tx.send(Sample {
                            measured: item.measured,
                            latency_us,
                            rows: call.rows as u64,
                            request_bytes: call.request_bytes as u64,
                            response_bytes: call.response_bytes as u64,
                            failed: false,
                        });
                    }
                    Err(_) => {
                        let _ = sample_tx.send(Sample {
                            measured: item.measured,
                            latency_us,
                            rows: 0,
                            request_bytes: 0,
                            response_bytes: 0,
                            failed: true,
                        });
                    }
                }
            }
        });
        work_txs.push(work_tx);
        worker_handles.push(worker);
    }
    drop(sample_tx);

    let total_start = Instant::now();
    let warmup_dropped = drive_phase(
        &work_txs,
        config.offered_rate_rps,
        Duration::from_secs(config.warmup_seconds),
        false,
        0,
    )
    .await;
    let measured_dropped = drive_phase(
        &work_txs,
        config.offered_rate_rps,
        Duration::from_secs(config.measure_seconds),
        true,
        ((config.offered_rate_rps * config.warmup_seconds as f64).ceil() as u64) + 1,
    )
    .await;
    let total_duration = total_start.elapsed().as_secs_f64();

    drop(work_txs);
    for handle in worker_handles {
        handle.await?;
    }

    let mut collector = SampleCollector::default();
    collector.dropped_requests = warmup_dropped + measured_dropped;
    while let Some(sample) = sample_rx.recv().await {
        if !sample.measured {
            continue;
        }
        collector.total_requests += 1;
        collector.failed_requests += u64::from(sample.failed);
        collector.total_rows += sample.rows;
        collector.total_request_bytes += sample.request_bytes;
        collector.total_response_bytes += sample.response_bytes;
        collector.latencies_us.push(sample.latency_us);
    }

    collector.latencies_us.sort_unstable();
    let duration_seconds = config.measure_seconds as f64;
    let summary = build_summary(&collector, duration_seconds, request_type, request_name);
    let row = build_row(
        &config,
        &collector,
        &summary,
        total_duration,
        sut_id,
        sut_name,
        client_limited_hint,
    );

    if let Some(path) = &config.summary_json {
        write_summary_json(path, &summary)?;
    }
    if let Some(path) = &config.benchmark_runs_csv {
        append_run_row_csv(path, &row)?;
    }

    Ok(BenchmarkRunResult { summary, row })
}

async fn drive_phase(
    work_txs: &[mpsc::Sender<WorkItem>],
    offered_rate_rps: f64,
    phase_duration: Duration,
    measured: bool,
    request_id_start: u64,
) -> u64 {
    if phase_duration.is_zero() {
        return 0;
    }

    let start = tokio::time::Instant::now();
    let deadline = start + phase_duration;
    let mut index = 0u64;
    let mut dropped = 0u64;
    loop {
        let scheduled = start + Duration::from_secs_f64(index as f64 / offered_rate_rps);
        if scheduled >= deadline {
            break;
        }
        tokio::time::sleep_until(scheduled).await;

        let sender = &work_txs[(index as usize) % work_txs.len()];
        let item = WorkItem {
            request_id: request_id_start + index,
            measured,
        };
        if sender.try_send(item).is_err() {
            dropped += 1;
        }
        index += 1;
    }
    dropped
}

fn build_summary(
    collector: &SampleCollector,
    duration_seconds: f64,
    request_type: String,
    name: String,
) -> BenchmarkSummary {
    let avg = if collector.latencies_us.is_empty() {
        0.0
    } else {
        collector.latencies_us.iter().sum::<u64>() as f64 / collector.latencies_us.len() as f64
    };
    let safe_duration = duration_seconds.max(1e-9);

    BenchmarkSummary {
        request_type,
        name,
        total_requests: collector.total_requests,
        failed_requests: collector.failed_requests,
        dropped_requests: collector.dropped_requests,
        duration_seconds,
        latency_us: LatencySummary {
            min: collector.latencies_us.first().copied().unwrap_or_default(),
            p50: percentile(&collector.latencies_us, 0.50),
            p95: percentile(&collector.latencies_us, 0.95),
            p99: percentile(&collector.latencies_us, 0.99),
            p999: percentile(&collector.latencies_us, 0.999),
            max: collector.latencies_us.last().copied().unwrap_or_default(),
            avg: avg,
        },
        rows_per_sec: collector.total_rows as f64 / safe_duration,
        req_per_sec: collector.total_requests as f64 / safe_duration,
        request_bytes_per_sec: collector.total_request_bytes as f64 / safe_duration,
        response_bytes_per_sec: collector.total_response_bytes as f64 / safe_duration,
        totals: TransferTotals {
            rows: collector.total_rows,
            request_bytes: collector.total_request_bytes,
            response_bytes: collector.total_response_bytes,
        },
    }
}

fn build_row(
    config: &BenchmarkConfig,
    collector: &SampleCollector,
    summary: &BenchmarkSummary,
    _total_duration: f64,
    sut_id: String,
    sut_name: String,
    client_limited_hint: bool,
) -> BenchmarkRow {
    let run_id = config.benchmark_run_id.clone().unwrap_or_else(|| {
        format!(
            "{}-{}-{}-r{}",
            config.benchmark_report_id,
            sut_id,
            config.benchmark_phase,
            config.benchmark_repeat_index
        )
    });
    let notes = if collector.dropped_requests > 0 {
        if config.benchmark_notes.is_empty() {
            format!("dispatch_dropped={}", collector.dropped_requests)
        } else {
            format!(
                "{}, dispatch_dropped={}",
                config.benchmark_notes, collector.dropped_requests
            )
        }
    } else {
        config.benchmark_notes.clone()
    };

    BenchmarkRow {
        run_id,
        report_id: config.benchmark_report_id.clone(),
        layer: config.benchmark_layer.clone(),
        transport_mode: "protocol-parity".to_string(),
        sut_id,
        sut_name,
        model_name: config.model_name.clone(),
        batch_size: config.batch_size,
        phase: config.benchmark_phase.clone(),
        repeat_index: config.benchmark_repeat_index,
        offered_rate_rps: config.offered_rate_rps,
        achieved_rate_rps: summary.req_per_sec,
        achieved_rows_per_sec: summary.rows_per_sec,
        connection_count: config.connections,
        warmup_seconds: config.warmup_seconds,
        measure_seconds: config.measure_seconds,
        request_count: summary.total_requests,
        error_count: collector.failed_requests,
        error_rate: if summary.total_requests == 0 {
            0.0
        } else {
            collector.failed_requests as f64 / summary.total_requests as f64
        },
        p50_latency_us: summary.latency_us.p50,
        p95_latency_us: summary.latency_us.p95,
        p99_latency_us: summary.latency_us.p99,
        p99_9_latency_us: summary.latency_us.p999,
        max_latency_us: summary.latency_us.max,
        avg_latency_us: summary.latency_us.avg,
        server_cpu_percent: config.benchmark_server_cpu_percent,
        server_rss_mib: config.benchmark_server_rss_mib,
        client_cpu_percent: config.benchmark_client_cpu_percent,
        request_bytes_per_sec: summary.request_bytes_per_sec,
        response_bytes_per_sec: summary.response_bytes_per_sec,
        client_limited: client_limited_hint || collector.dropped_requests > 0,
        valid_run: !config.benchmark_invalid_run && collector.dropped_requests == 0,
        notes,
    }
}

fn validate_config(config: &BenchmarkConfig) -> Result<(), BenchmarkError> {
    if config.connections == 0 {
        return Err(BenchmarkError::InvalidConfig(
            "connections must be >= 1".to_string(),
        ));
    }
    if config.batch_size == 0 {
        return Err(BenchmarkError::InvalidConfig(
            "batch size must be >= 1".to_string(),
        ));
    }
    if config.offered_rate_rps <= 0.0 {
        return Err(BenchmarkError::InvalidConfig(
            "offered-rate-rps must be > 0".to_string(),
        ));
    }
    if config.measure_seconds == 0 {
        return Err(BenchmarkError::InvalidConfig(
            "measure-seconds must be >= 1".to_string(),
        ));
    }
    match config.transport {
        Transport::Flight | Transport::Oip => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::BenchmarkConfig;

    fn config() -> BenchmarkConfig {
        BenchmarkConfig {
            transport: Transport::Flight,
            endpoint: "http://127.0.0.1:50051".to_string(),
            model_name: "movielens-two-tower".to_string(),
            batch_size: 128,
            connections: 2,
            offered_rate_rps: 10.0,
            warmup_seconds: 0,
            measure_seconds: 1,
            request_timeout_ms: 30_000,
            summary_json: None,
            benchmark_runs_csv: None,
            benchmark_report_id: "report".to_string(),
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

    #[test]
    fn row_marks_dispatch_drops_as_client_limited() {
        let summary = BenchmarkSummary {
            request_type: "arrow-flight".to_string(),
            name: "do_exchange:test".to_string(),
            total_requests: 10,
            failed_requests: 0,
            dropped_requests: 2,
            duration_seconds: 1.0,
            latency_us: LatencySummary {
                min: 1,
                p50: 2,
                p95: 3,
                p99: 4,
                p999: 5,
                max: 6,
                avg: 2.5,
            },
            rows_per_sec: 1280.0,
            req_per_sec: 10.0,
            request_bytes_per_sec: 100.0,
            response_bytes_per_sec: 200.0,
            totals: TransferTotals {
                rows: 1280,
                request_bytes: 100,
                response_bytes: 200,
            },
        };
        let collector = SampleCollector {
            dropped_requests: 2,
            ..Default::default()
        };
        let row = build_row(
            &config(),
            &collector,
            &summary,
            1.0,
            "iskander-flight".to_string(),
            "Iskander Flight".to_string(),
            false,
        );
        assert!(row.client_limited);
        assert!(!row.valid_run);
    }
}
