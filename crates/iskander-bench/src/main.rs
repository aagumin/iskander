use clap::Parser;
use iskander_bench::{run_benchmark, BenchmarkArgs};
use tracing::info;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .init();

    let args = BenchmarkArgs::parse();
    let result = run_benchmark(args.into_config()).await?;
    let summary = result.summary;

    info!("High-resolution benchmark summary");
    info!("Request: {} {}", summary.request_type, summary.name);
    info!(
        "Requests: {} total, {} failed, {} dropped, duration={:.3}s",
        summary.total_requests,
        summary.failed_requests,
        summary.dropped_requests,
        summary.duration_seconds
    );
    info!(
        "Latency (us): min={} p50={} p95={} p99={} p99.9={} max={} avg={:.2}",
        summary.latency_us.min,
        summary.latency_us.p50,
        summary.latency_us.p95,
        summary.latency_us.p99,
        summary.latency_us.p999,
        summary.latency_us.max,
        summary.latency_us.avg
    );
    info!(
        "Throughput: {:.2} req/s, {:.2} rows/s",
        summary.req_per_sec, summary.rows_per_sec
    );
    info!(
        "Bandwidth: request={:.6} MiB/s, response={:.6} MiB/s",
        summary.request_bytes_per_sec / (1024.0 * 1024.0),
        summary.response_bytes_per_sec / (1024.0 * 1024.0)
    );

    Ok(())
}
