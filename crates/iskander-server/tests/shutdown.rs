use std::time::Duration;

use iskander_core::{AppConfig, ServerConfig};
use iskander_server::Iskander;

#[tokio::test]
async fn iskander_serve_with_shutdown_returns_when_external_shutdown_fires() {
    let config = AppConfig {
        server: ServerConfig {
            host: "127.0.0.1".to_string(),
            port: free_port(),
        },
        ..AppConfig::default()
    };

    let iskander = Iskander::from_config(config, None, 1).await.unwrap();
    let result = tokio::time::timeout(
        Duration::from_secs(2),
        iskander.serve_with_shutdown(async {
            tokio::time::sleep(Duration::from_millis(50)).await;
        }),
    )
    .await
    .expect("server should stop after external shutdown");

    result.expect("server shutdown should be graceful");
}

#[tokio::test]
async fn iskander_serve_with_shutdown_returns_when_shutdown_fires_before_request_handling() {
    let config = AppConfig {
        server: ServerConfig {
            host: "127.0.0.1".to_string(),
            port: free_port(),
        },
        ..AppConfig::default()
    };

    let iskander = Iskander::from_config(config, None, 1).await.unwrap();
    let result = tokio::time::timeout(
        Duration::from_secs(2),
        iskander.serve_with_shutdown(async {}),
    )
    .await
    .expect("server should stop when shutdown fires")
    .expect("shutdown should be graceful");

    assert_eq!(result, ());
}

fn free_port() -> u16 {
    std::net::TcpListener::bind(("127.0.0.1", 0))
        .expect("test should bind a free local port")
        .local_addr()
        .expect("test listener should have local addr")
        .port()
}
