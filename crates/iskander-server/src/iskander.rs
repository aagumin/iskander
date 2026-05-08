use std::{future::Future, net::SocketAddr, path::PathBuf, sync::Arc, time::Duration};

use arrow_flight::flight_service_server::FlightServiceServer;
use iskander_core::{
    AppConfig, BackendRegistry, InferenceEngine, InferenceError, MetricsSink, NoopMetricsSink,
};
use tokio::sync::watch;
use tonic::transport::Server;
use tracing::{info, warn};

use crate::{
    flight::InferenceFlightService,
    oip::{proto::grpc_inference_service_server::GrpcInferenceServiceServer, InferenceOipService},
    profiling::JsonlMetricsSink,
};

const GRACEFUL_SHUTDOWN_TIMEOUT_SECS: u64 = 5;

pub struct Iskander {
    addr: SocketAddr,
    scheduler: Arc<InferenceEngine>,
    flight_service: InferenceFlightService,
    oip_service: InferenceOipService,
}

impl Iskander {
    pub async fn from_config(
        config: AppConfig,
        profile_jsonl: Option<PathBuf>,
        profile_flush_every: usize,
    ) -> Result<Self, InferenceError> {
        let registry_config = config.clone();
        let registry = tokio::task::spawn_blocking(move || crate::build_registry(&registry_config))
            .await
            .map_err(|err| {
                InferenceError::Internal(format!("registry build task failed: {err}"))
            })??;
        Self::from_config_with_registry(
            config,
            Arc::new(registry),
            profile_jsonl,
            profile_flush_every,
        )
    }

    pub fn from_config_with_registry(
        config: AppConfig,
        registry: Arc<BackendRegistry>,
        profile_jsonl: Option<PathBuf>,
        profile_flush_every: usize,
    ) -> Result<Self, InferenceError> {
        let metrics = match &profile_jsonl {
            Some(path) => {
                info!(
                    path = %path.display(),
                    flush_every = profile_flush_every,
                    "writing inference profile events"
                );
                Arc::new(
                    JsonlMetricsSink::with_flush_every(path, profile_flush_every).map_err(
                        |err| {
                            InferenceError::Internal(format!(
                                "failed to initialize JSONL profile sink {}: {err}",
                                path.display()
                            ))
                        },
                    )?,
                ) as Arc<dyn MetricsSink>
            }
            None => Arc::new(NoopMetricsSink) as Arc<dyn MetricsSink>,
        };
        if profile_jsonl.is_some() {
            warn!("JSONL profiling is enabled and adds file I/O on the request path");
        }

        let scheduler = Arc::new(InferenceEngine::with_metrics(
            registry,
            config.security.clone(),
            metrics,
        ));
        let addr: SocketAddr = format!("{}:{}", config.server.host, config.server.port)
            .parse()
            .map_err(|err| InferenceError::Internal(format!("invalid server address: {err}")))?;
        let flight_service = InferenceFlightService::new(Arc::clone(&scheduler));
        let oip_service = InferenceOipService::new(Arc::clone(&scheduler));

        Ok(Self {
            addr,
            scheduler,
            flight_service,
            oip_service,
        })
    }

    pub fn bound_addr(&self) -> SocketAddr {
        self.addr
    }

    pub fn flight_service(&self) -> &InferenceFlightService {
        &self.flight_service
    }

    pub fn scheduler(&self) -> Arc<InferenceEngine> {
        Arc::clone(&self.scheduler)
    }

    pub async fn serve(self) -> Result<(), InferenceError> {
        self.serve_with_shutdown(crate::shutdown::shutdown_signal())
            .await
    }

    pub async fn serve_with_shutdown<S>(self, shutdown: S) -> Result<(), InferenceError>
    where
        S: Future<Output = ()> + Send + 'static,
    {
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        tokio::spawn(async move {
            shutdown.await;
            let _ = shutdown_tx.send(true);
        });
        self.serve_with_shutdown_watch(shutdown_rx).await
    }

    pub(crate) async fn serve_with_shutdown_watch(
        self,
        mut shutdown_rx: watch::Receiver<bool>,
    ) -> Result<(), InferenceError> {
        info!(%self.addr, "starting Iskander Arrow Flight inference ML server");
        let mut server_shutdown_rx = shutdown_rx.clone();
        let mut server_task = tokio::spawn(async move {
            Server::builder()
                .add_service(FlightServiceServer::new(self.flight_service))
                .add_service(GrpcInferenceServiceServer::new(self.oip_service))
                .serve_with_shutdown(self.addr, async move {
                    if *server_shutdown_rx.borrow() {
                        return;
                    }
                    let _ = server_shutdown_rx.changed().await;
                })
                .await
        });

        tokio::select! {
            result = &mut server_task => {
                let result = result.map_err(|err| {
                    InferenceError::Internal(format!("Flight server task failed: {err}"))
                })?;
                result.map_err(|err| {
                    InferenceError::Internal(format!("Flight server error: {err:?}"))
                })?;
            }
            changed = shutdown_rx.changed() => {
                if changed.is_ok() && *shutdown_rx.borrow() {
                    info!(
                        timeout_secs = GRACEFUL_SHUTDOWN_TIMEOUT_SECS,
                        "waiting for graceful Flight server shutdown"
                    );
                    match tokio::time::timeout(
                        Duration::from_secs(GRACEFUL_SHUTDOWN_TIMEOUT_SECS),
                        &mut server_task,
                    )
                    .await
                    {
                        Ok(result) => {
                            let result = result.map_err(|err| {
                                InferenceError::Internal(format!("Flight server task failed: {err}"))
                            })?;
                            result.map_err(|err| {
                                InferenceError::Internal(format!("Flight server error: {err:?}"))
                            })?;
                        }
                        Err(_) => {
                            warn!(
                                timeout_secs = GRACEFUL_SHUTDOWN_TIMEOUT_SECS,
                                "graceful Flight server shutdown timed out; aborting server task"
                            );
                            server_task.abort();
                            let _ = server_task.await;
                        }
                    }
                }
            }
        }
        info!("Iskander Arrow Flight server stopped");
        Ok(())
    }
}
