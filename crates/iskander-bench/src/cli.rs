use std::path::PathBuf;

use clap::{Parser, ValueEnum};

#[derive(Copy, Clone, Debug, Eq, PartialEq, ValueEnum)]
pub enum Transport {
    Flight,
    Oip,
}

#[derive(Debug, Clone, Parser)]
#[command(
    name = "iskander-bench",
    about = "Open-loop load generator for Iskander Flight and OIP benchmarks."
)]
pub struct BenchmarkArgs {
    #[arg(long, value_enum)]
    pub transport: Transport,

    #[arg(long, env = "ISKANDER_BENCH_ENDPOINT")]
    pub endpoint: String,

    #[arg(
        long,
        env = "ISKANDER_BENCH_MODEL_NAME",
        default_value = "movielens-two-tower"
    )]
    pub model_name: String,

    #[arg(long, env = "ISKANDER_BENCH_BATCH_SIZE", default_value_t = 128)]
    pub batch_size: usize,

    #[arg(long, env = "ISKANDER_BENCH_CONNECTIONS", default_value_t = 20)]
    pub connections: usize,

    #[arg(long, env = "ISKANDER_BENCH_OFFERED_RATE_RPS")]
    pub offered_rate_rps: f64,

    #[arg(long, env = "ISKANDER_BENCH_WARMUP_SECONDS", default_value_t = 30)]
    pub warmup_seconds: u64,

    #[arg(long, env = "ISKANDER_BENCH_MEASURE_SECONDS", default_value_t = 90)]
    pub measure_seconds: u64,

    #[arg(
        long,
        env = "ISKANDER_BENCH_REQUEST_TIMEOUT_MS",
        default_value_t = 30_000
    )]
    pub request_timeout_ms: u64,

    #[arg(long, env = "ISKANDER_SUMMARY_JSON")]
    pub summary_json: Option<PathBuf>,

    #[arg(long, env = "BENCHMARK_RUNS_CSV")]
    pub benchmark_runs_csv: Option<PathBuf>,

    #[arg(long, env = "BENCHMARK_REPORT_ID", default_value = "adhoc")]
    pub benchmark_report_id: String,

    #[arg(long, env = "BENCHMARK_RUN_ID")]
    pub benchmark_run_id: Option<String>,

    #[arg(long, env = "BENCHMARK_LAYER", default_value = "matched-baseline")]
    pub benchmark_layer: String,

    #[arg(long, env = "BENCHMARK_PHASE", default_value = "exploratory")]
    pub benchmark_phase: String,

    #[arg(long, env = "BENCHMARK_REPEAT_INDEX", default_value_t = 1)]
    pub benchmark_repeat_index: usize,

    #[arg(long, env = "BENCHMARK_SERVER_CPU_PERCENT")]
    pub benchmark_server_cpu_percent: Option<f64>,

    #[arg(long, env = "BENCHMARK_SERVER_RSS_MIB")]
    pub benchmark_server_rss_mib: Option<f64>,

    #[arg(long, env = "BENCHMARK_CLIENT_CPU_PERCENT")]
    pub benchmark_client_cpu_percent: Option<f64>,

    #[arg(long, env = "BENCHMARK_CLIENT_LIMITED", default_value_t = false)]
    pub benchmark_client_limited: bool,

    #[arg(long, env = "BENCHMARK_INVALID_RUN", default_value_t = false)]
    pub benchmark_invalid_run: bool,

    #[arg(long, env = "BENCHMARK_NOTES", default_value = "")]
    pub benchmark_notes: String,

    #[arg(long, env = "ISKANDER_BENCH_SUT_ID")]
    pub sut_id: Option<String>,

    #[arg(long, env = "ISKANDER_BENCH_SUT_NAME")]
    pub sut_name: Option<String>,
}

#[derive(Debug, Clone)]
pub struct BenchmarkConfig {
    pub transport: Transport,
    pub endpoint: String,
    pub model_name: String,
    pub batch_size: usize,
    pub connections: usize,
    pub offered_rate_rps: f64,
    pub warmup_seconds: u64,
    pub measure_seconds: u64,
    pub request_timeout_ms: u64,
    pub summary_json: Option<PathBuf>,
    pub benchmark_runs_csv: Option<PathBuf>,
    pub benchmark_report_id: String,
    pub benchmark_run_id: Option<String>,
    pub benchmark_layer: String,
    pub benchmark_phase: String,
    pub benchmark_repeat_index: usize,
    pub benchmark_server_cpu_percent: Option<f64>,
    pub benchmark_server_rss_mib: Option<f64>,
    pub benchmark_client_cpu_percent: Option<f64>,
    pub benchmark_client_limited: bool,
    pub benchmark_invalid_run: bool,
    pub benchmark_notes: String,
    pub sut_id: Option<String>,
    pub sut_name: Option<String>,
}

impl BenchmarkArgs {
    pub fn into_config(self) -> BenchmarkConfig {
        BenchmarkConfig {
            transport: self.transport,
            endpoint: normalize_endpoint(self.transport, &self.endpoint),
            model_name: self.model_name,
            batch_size: self.batch_size,
            connections: self.connections,
            offered_rate_rps: self.offered_rate_rps,
            warmup_seconds: self.warmup_seconds,
            measure_seconds: self.measure_seconds,
            request_timeout_ms: self.request_timeout_ms,
            summary_json: self.summary_json,
            benchmark_runs_csv: self.benchmark_runs_csv,
            benchmark_report_id: self.benchmark_report_id,
            benchmark_run_id: self.benchmark_run_id,
            benchmark_layer: self.benchmark_layer,
            benchmark_phase: self.benchmark_phase,
            benchmark_repeat_index: self.benchmark_repeat_index,
            benchmark_server_cpu_percent: self.benchmark_server_cpu_percent,
            benchmark_server_rss_mib: self.benchmark_server_rss_mib,
            benchmark_client_cpu_percent: self.benchmark_client_cpu_percent,
            benchmark_client_limited: self.benchmark_client_limited,
            benchmark_invalid_run: self.benchmark_invalid_run,
            benchmark_notes: self.benchmark_notes,
            sut_id: self.sut_id,
            sut_name: self.sut_name,
        }
    }
}

fn normalize_endpoint(transport: Transport, endpoint: &str) -> String {
    let trimmed = endpoint.trim();
    if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
        return trimmed.to_string();
    }
    if trimmed.starts_with("grpc://") {
        return format!("http://{}", &trimmed["grpc://".len()..]);
    }
    match transport {
        Transport::Flight | Transport::Oip => format!("http://{trimmed}"),
    }
}
