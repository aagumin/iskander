use std::{
    fs::{self, OpenOptions},
    path::Path,
};

use csv::WriterBuilder;
use serde::Serialize;

pub const RUN_CSV_COLUMNS: &[&str] = &[
    "run_id",
    "report_id",
    "layer",
    "transport_mode",
    "sut_id",
    "sut_name",
    "model_name",
    "batch_size",
    "phase",
    "repeat_index",
    "offered_rate_rps",
    "achieved_rate_rps",
    "achieved_rows_per_sec",
    "connection_count",
    "warmup_seconds",
    "measure_seconds",
    "request_count",
    "error_count",
    "error_rate",
    "p50_latency_us",
    "p95_latency_us",
    "p99_latency_us",
    "p99_9_latency_us",
    "max_latency_us",
    "avg_latency_us",
    "server_cpu_percent",
    "server_rss_mib",
    "client_cpu_percent",
    "request_bytes_per_sec",
    "response_bytes_per_sec",
    "client_limited",
    "valid_run",
    "notes",
];

#[derive(Debug, Clone, Serialize)]
pub struct LatencySummary {
    pub min: u64,
    pub p50: u64,
    pub p95: u64,
    pub p99: u64,
    pub p999: u64,
    pub max: u64,
    pub avg: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct BenchmarkSummary {
    pub request_type: String,
    pub name: String,
    pub total_requests: u64,
    pub failed_requests: u64,
    pub dropped_requests: u64,
    pub duration_seconds: f64,
    pub latency_us: LatencySummary,
    pub rows_per_sec: f64,
    pub req_per_sec: f64,
    pub request_bytes_per_sec: f64,
    pub response_bytes_per_sec: f64,
    pub totals: TransferTotals,
}

#[derive(Debug, Clone, Serialize)]
pub struct TransferTotals {
    pub rows: u64,
    pub request_bytes: u64,
    pub response_bytes: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct BenchmarkRow {
    pub run_id: String,
    pub report_id: String,
    pub layer: String,
    pub transport_mode: String,
    pub sut_id: String,
    pub sut_name: String,
    pub model_name: String,
    pub batch_size: usize,
    pub phase: String,
    pub repeat_index: usize,
    pub offered_rate_rps: f64,
    pub achieved_rate_rps: f64,
    pub achieved_rows_per_sec: f64,
    pub connection_count: usize,
    pub warmup_seconds: u64,
    pub measure_seconds: u64,
    pub request_count: u64,
    pub error_count: u64,
    pub error_rate: f64,
    pub p50_latency_us: u64,
    pub p95_latency_us: u64,
    pub p99_latency_us: u64,
    pub p99_9_latency_us: u64,
    pub max_latency_us: u64,
    pub avg_latency_us: f64,
    pub server_cpu_percent: Option<f64>,
    pub server_rss_mib: Option<f64>,
    pub client_cpu_percent: Option<f64>,
    pub request_bytes_per_sec: f64,
    pub response_bytes_per_sec: f64,
    pub client_limited: bool,
    pub valid_run: bool,
    pub notes: String,
}

pub fn percentile(sorted_values: &[u64], percent: f64) -> u64 {
    if sorted_values.is_empty() {
        return 0;
    }
    let rank = ((sorted_values.len() as f64) * percent).ceil() as usize;
    sorted_values[rank.saturating_sub(1).min(sorted_values.len() - 1)]
}

pub fn write_summary_json(path: &Path, summary: &BenchmarkSummary) -> Result<(), std::io::Error> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let payload = serde_json::to_vec_pretty(summary)?;
    fs::write(path, payload)
}

pub fn append_run_row_csv(path: &Path, row: &BenchmarkRow) -> Result<(), std::io::Error> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }

    let file_exists = path.exists();
    let writer = OpenOptions::new().create(true).append(true).open(path)?;
    let mut csv = WriterBuilder::new().has_headers(false).from_writer(writer);

    if !file_exists {
        csv.write_record(RUN_CSV_COLUMNS)?;
    }

    csv.serialize(row)?;
    csv.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn percentile_matches_expected_rank() {
        let values = vec![10, 20, 30, 40, 50];
        assert_eq!(percentile(&values, 0.50), 30);
        assert_eq!(percentile(&values, 0.95), 50);
    }
}
