use std::{
    collections::HashMap,
    sync::{Arc, RwLock},
    time::{Duration, Instant},
};

use tokio::time::timeout;
use tracing::{debug, info_span, warn, Instrument};

use crate::{
    application::CompiledSchemaValidator,
    domain::{
        estimate_record_batch_bytes, BackendKind, InferenceError, InferenceRequest,
        InferenceResponse, ModelSchema, SecurityLimits,
    },
    ports::{
        InferenceMetric, InferenceMetricErrorKind, InferenceOutcome, MetricsSink, NoopMetricsSink,
    },
    BackendRegistry,
};

pub struct InferenceEngine {
    backend_registry: Arc<BackendRegistry>,
    limits: SecurityLimits,
    metrics: Arc<dyn MetricsSink>,
    validators: RwLock<HashMap<String, Arc<CompiledSchemaValidator>>>,
}

impl InferenceEngine {
    pub fn new(backend_registry: Arc<BackendRegistry>, limits: SecurityLimits) -> Self {
        Self {
            backend_registry,
            limits,
            metrics: Arc::new(NoopMetricsSink),
            validators: RwLock::new(HashMap::new()),
        }
    }

    pub fn with_metrics(
        backend_registry: Arc<BackendRegistry>,
        limits: SecurityLimits,
        metrics: Arc<dyn MetricsSink>,
    ) -> Self {
        Self {
            backend_registry,
            limits,
            metrics,
            validators: RwLock::new(HashMap::new()),
        }
    }

    pub async fn infer(
        &self,
        mut request: InferenceRequest,
    ) -> Result<InferenceResponse, InferenceError> {
        let model_name = request.model_name.clone();
        let request_id = request.request_id.clone();
        let batch_rows = request.batch.num_rows();
        let batch_columns = request.batch.num_columns();
        let estimated_batch_bytes = estimate_record_batch_bytes(&request.batch);
        let backend = match self.backend_registry.get(&model_name) {
            Ok(backend) => backend,
            Err(error) => {
                self.record_metric(MetricParts {
                    request_id,
                    model_name,
                    backend_name: String::new(),
                    batch_rows,
                    batch_columns,
                    estimated_batch_bytes,
                    validation_elapsed: Duration::ZERO,
                    inference_elapsed: Duration::ZERO,
                    outcome: InferenceOutcome::Failure,
                    error_kind: Some(metric_error_kind(&error)),
                });
                return Err(error);
            }
        };
        let backend_name = backend.name().to_string();

        let span = info_span!(
            "inference_request",
            request_id = request_id.as_deref().unwrap_or(""),
            model_name = %model_name,
            backend_name = %backend_name,
            batch_rows,
            batch_columns,
            estimated_batch_bytes
        );

        async move {
            let validation_started = Instant::now();
            let validator = self.validator_for(&model_name, backend.schema().clone())?;
            if let Err(error) = validator.validate(&request.batch) {
                self.record_metric(MetricParts {
                    request_id,
                    model_name,
                    backend_name,
                    batch_rows,
                    batch_columns,
                    estimated_batch_bytes,
                    validation_elapsed: validation_started.elapsed(),
                    inference_elapsed: Duration::ZERO,
                    outcome: InferenceOutcome::Failure,
                    error_kind: Some(metric_error_kind(&error)),
                });
                return Err(error);
            }
            let validation_elapsed = validation_started.elapsed();
            debug!(
                request_id = request_id.as_deref().unwrap_or(""),
                model_name = %model_name,
                backend_name = %backend_name,
                validation_us = validation_elapsed.as_micros() as u64,
                "validated inference request"
            );

            let inference_started = Instant::now();
            request.scheduler_wait_timeout_ms = Some(self.limits.request_timeout_ms);
            let result = timeout(
                Duration::from_millis(self.limits.request_timeout_ms),
                backend.infer(request),
            )
            .await
            .map_err(|_| {
                InferenceError::Limit(format!(
                    "scheduler_wait_timeout_ms exceeded: {}",
                    self.limits.request_timeout_ms
                ))
            });
            let inference_elapsed = inference_started.elapsed();
            match result {
                Ok(Ok(response)) => {
                    debug!(
                        request_id = request_id.as_deref().unwrap_or(""),
                        model_name = %model_name,
                        backend_name = %backend_name,
                        inference_us = inference_elapsed.as_micros() as u64,
                        "completed backend inference"
                    );
                    self.record_metric(MetricParts {
                        request_id,
                        model_name,
                        backend_name,
                        batch_rows,
                        batch_columns,
                        estimated_batch_bytes,
                        validation_elapsed,
                        inference_elapsed,
                        outcome: InferenceOutcome::Success,
                        error_kind: None,
                    });
                    Ok(response)
                }
                Ok(Err(error)) => {
                    warn!(
                        request_id = request_id.as_deref().unwrap_or(""),
                        model_name = %model_name,
                        backend_name = %backend_name,
                        inference_us = inference_elapsed.as_micros() as u64,
                        %error,
                        "backend inference failed"
                    );
                    self.record_metric(MetricParts {
                        request_id,
                        model_name,
                        backend_name,
                        batch_rows,
                        batch_columns,
                        estimated_batch_bytes,
                        validation_elapsed,
                        inference_elapsed,
                        outcome: InferenceOutcome::Failure,
                        error_kind: Some(metric_error_kind(&error)),
                    });
                    Err(error)
                }
                Err(error) => {
                    warn!(
                        request_id = request_id.as_deref().unwrap_or(""),
                        model_name = %model_name,
                        backend_name = %backend_name,
                        inference_us = inference_elapsed.as_micros() as u64,
                        timeout_ms = self.limits.request_timeout_ms,
                        %error,
                        "backend inference timed out in scheduler"
                    );
                    self.record_metric(MetricParts {
                        request_id,
                        model_name,
                        backend_name,
                        batch_rows,
                        batch_columns,
                        estimated_batch_bytes,
                        validation_elapsed,
                        inference_elapsed,
                        outcome: InferenceOutcome::Failure,
                        error_kind: Some(InferenceMetricErrorKind::Timeout),
                    });
                    Err(error)
                }
            }
        }
        .instrument(span)
        .await
    }

    pub fn model_schema(&self, model_name: &str) -> Result<ModelSchema, InferenceError> {
        Ok(self.backend_registry.get(model_name)?.schema().clone())
    }

    pub fn backend_kind(&self, model_name: &str) -> Result<BackendKind, InferenceError> {
        Ok(self.backend_registry.get(model_name)?.kind())
    }

    fn validator_for(
        &self,
        model_name: &str,
        schema: ModelSchema,
    ) -> Result<Arc<CompiledSchemaValidator>, InferenceError> {
        if let Some(validator) = self
            .validators
            .read()
            .map_err(|_| InferenceError::Internal("validator cache lock poisoned".to_string()))?
            .get(model_name)
            .cloned()
        {
            return Ok(validator);
        }

        let validator = Arc::new(CompiledSchemaValidator::new(schema, self.limits.clone()));
        let mut validators = self
            .validators
            .write()
            .map_err(|_| InferenceError::Internal("validator cache lock poisoned".to_string()))?;
        Ok(validators
            .entry(model_name.to_string())
            .or_insert_with(|| Arc::clone(&validator))
            .clone())
    }

    fn record_metric(&self, parts: MetricParts) {
        self.metrics.record_inference(InferenceMetric {
            request_id: parts.request_id,
            model_name: parts.model_name,
            backend_name: parts.backend_name,
            batch_rows: parts.batch_rows,
            batch_columns: parts.batch_columns,
            estimated_batch_bytes: parts.estimated_batch_bytes,
            validation_duration_ms: parts.validation_elapsed.as_millis() as u64,
            validation_duration_us: parts.validation_elapsed.as_micros() as u64,
            inference_duration_ms: parts.inference_elapsed.as_millis() as u64,
            inference_duration_us: parts.inference_elapsed.as_micros() as u64,
            outcome: parts.outcome,
            error_kind: parts.error_kind,
        });
    }
}

struct MetricParts {
    request_id: Option<String>,
    model_name: String,
    backend_name: String,
    batch_rows: usize,
    batch_columns: usize,
    estimated_batch_bytes: usize,
    validation_elapsed: Duration,
    inference_elapsed: Duration,
    outcome: InferenceOutcome,
    error_kind: Option<InferenceMetricErrorKind>,
}

fn metric_error_kind(error: &InferenceError) -> InferenceMetricErrorKind {
    match error {
        InferenceError::Schema(_) => InferenceMetricErrorKind::Schema,
        InferenceError::Limit(message) if message.contains("scheduler_wait_timeout_ms") => {
            InferenceMetricErrorKind::Timeout
        }
        InferenceError::Limit(_) => InferenceMetricErrorKind::Limit,
        InferenceError::Backend(_) => InferenceMetricErrorKind::Backend,
        InferenceError::ModelNotFound(_) => InferenceMetricErrorKind::ModelNotFound,
        InferenceError::UnsupportedBackend(_) => InferenceMetricErrorKind::UnsupportedBackend,
        InferenceError::Internal(_) => InferenceMetricErrorKind::Internal,
    }
}
