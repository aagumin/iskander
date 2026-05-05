use clap::Parser;

#[derive(Debug, Parser)]
#[command(name = "iskander-client")]
struct Args {
    #[arg(long, default_value = iskander_client::DEFAULT_ENDPOINT)]
    endpoint: String,
}

fn main() {
    let args = Args::parse();
    println!("Arrow Flight client skeleton for {}", args.endpoint);
}
