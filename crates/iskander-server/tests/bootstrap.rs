use std::time::Duration;

use iskander_core::{AppConfig, ServerConfig};
use iskander_server::Iskander;

#[tokio::test]
async fn iskander_can_be_built_from_config_without_serving() {
    let config = AppConfig {
        server: ServerConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
        },
        ..AppConfig::default()
    };

    let iskander = Iskander::from_config(config, None, 1).await.unwrap();
    assert_eq!(iskander.bound_addr().ip().to_string(), "127.0.0.1");
}

#[tokio::test]
async fn iskander_exposes_flight_service_before_serve() {
    let config = AppConfig {
        server: ServerConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
        },
        ..AppConfig::default()
    };

    let iskander = Iskander::from_config(config, None, 1).await.unwrap();
    let _service = iskander.flight_service();
}

#[tokio::test]
async fn iskander_serve_with_shutdown_exits_cleanly() {
    let config = AppConfig {
        server: ServerConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
        },
        ..AppConfig::default()
    };
    let (tx, rx) = tokio::sync::oneshot::channel::<()>();

    let iskander = Iskander::from_config(config, None, 1).await.unwrap();
    let serve = tokio::spawn(async move {
        iskander
            .serve_with_shutdown(async move {
                let _ = rx.await;
            })
            .await
    });

    tokio::time::sleep(Duration::from_millis(50)).await;
    tx.send(()).unwrap();

    let result = tokio::time::timeout(Duration::from_secs(2), serve)
        .await
        .expect("serve_with_shutdown should exit")
        .expect("join should succeed");
    result.expect("serve_with_shutdown should return ok");
}
