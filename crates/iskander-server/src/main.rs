use std::{path::PathBuf, time::Duration};

use clap::Parser;
use iskander_core::AppConfig;
use iskander_server::{default_env_filter, load_config, Iskander};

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

fn main() -> Result<(), Box<dyn std::error::Error>> {
    tracing_subscriber::fmt()
        .with_env_filter(default_env_filter())
        .init();

    let args = Args::parse();
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;
    let result = runtime.block_on(async {
        let config = match args.config {
            Some(path) => load_config(path),
            None => Ok(AppConfig::default()),
        }?;
        let iskander = Iskander::from_config(config, args.profile_jsonl, args.profile_flush_every)
            .await?;
        iskander.serve().await
    });
    runtime.shutdown_timeout(Duration::from_secs(1));
    result?;
    Ok(())
}
