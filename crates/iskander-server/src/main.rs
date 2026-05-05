use std::{net::SocketAddr, path::PathBuf, sync::Arc};

use arrow_flight::flight_service_server::FlightServiceServer;
use clap::Parser;
use iskander_core::{AppConfig, NoopMetricsSink};
use iskander_server::{
    build_registry, flight::InferenceFlightService, load_config, profiling::JsonlMetricsSink,
    shutdown::shutdown_signal, BatchScheduler,
};
use tonic::transport::Server;
use tracing::{info, warn};

#[derive(Debug, Parser)]
#[command(name = "iskander-server")]
struct Args {
    #[arg(long)]
    config: Option<String>,
    #[arg(long, env = "ISKANDER_PROFILE_JSONL")]
    profile_jsonl: Option<PathBuf>,
    #[arg(long, env = "ISKANDER_PROFILE_FLUSH_EVERY", default_value_t = 1)]
    profile_flush_every: usize,
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .init();

    let args = Args::parse();
    let config = match args.config {
        Some(path) => load_config(path)?,
        None => AppConfig::default(),
    };
    let registry = Arc::new(build_registry(&config)?);
    let metrics = match &args.profile_jsonl {
        Some(path) => {
            info!(
                path = %path.display(),
                flush_every = args.profile_flush_every,
                "writing inference profile events"
            );
            Arc::new(JsonlMetricsSink::with_flush_every(
                path,
                args.profile_flush_every,
            )?) as Arc<dyn iskander_core::MetricsSink>
        }
        None => Arc::new(NoopMetricsSink) as Arc<dyn iskander_core::MetricsSink>,
    };
    if args.profile_jsonl.is_some() {
        warn!("JSONL profiling is enabled and adds file I/O on the request path");
    }
    let scheduler = Arc::new(BatchScheduler::with_metrics(
        registry,
        config.security.clone(),
        metrics,
    ));
    let addr: SocketAddr = format!("{}:{}", config.server.host, config.server.port).parse()?;
    let service = InferenceFlightService::new(scheduler);

    info!(%addr, "starting Iskander Arrow Flight inference ML server");
    Server::builder()
        .add_service(FlightServiceServer::new(service))
        .serve_with_shutdown(addr, shutdown_signal())
        .await?;
    Ok(())
}
