use std::{
    collections::HashMap,
    sync::{Arc, RwLock},
    time::{Duration, Instant},
};

use iskander_core::{
    estimate_record_batch_bytes, BackendRegistry, CompiledSchemaValidator, InferenceError,
    InferenceMetric, InferenceRequest, InferenceResponse, MetricsSink, ModelSchema,
    NoopMetricsSink, SecurityLimits,
};
use tokio::time::timeout;
use tracing::{info_span, Instrument};

pub struct BatchScheduler {
    backend_registry: Arc<BackendRegistry>,
    limits: SecurityLimits,
    metrics: Arc<dyn MetricsSink>,
    validators: RwLock<HashMap<String, Arc<CompiledSchemaValidator>>>,
}

impl BatchScheduler {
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
        request: InferenceRequest,
    ) -> Result<InferenceResponse, InferenceError> {
        let model_name = request.model_name.clone();
        let request_id = request.request_id.clone();
        let backend = self.backend_registry.get(&model_name)?;
        let backend_name = backend.name().to_string();
        let batch_rows = request.batch.num_rows();
        let batch_columns = request.batch.num_columns();
        let estimated_batch_bytes = estimate_record_batch_bytes(&request.batch);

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
            validator.validate(&request.batch)?;
            let validation_elapsed = validation_started.elapsed();
            let validation_duration_ms = validation_elapsed.as_millis() as u64;
            let validation_duration_us = validation_elapsed.as_micros() as u64;

            let inference_started = Instant::now();
            let result = timeout(
                Duration::from_millis(self.limits.request_timeout_ms),
                backend.infer(request),
            )
            .await
            .map_err(|_| {
                InferenceError::Limit(format!(
                    "request_timeout_ms exceeded: {}",
                    self.limits.request_timeout_ms
                ))
            })??;
            let inference_elapsed = inference_started.elapsed();
            let inference_duration_ms = inference_elapsed.as_millis() as u64;
            let inference_duration_us = inference_elapsed.as_micros() as u64;

            self.metrics.record_inference(InferenceMetric {
                request_id,
                model_name,
                backend_name,
                batch_rows,
                batch_columns,
                estimated_batch_bytes,
                validation_duration_ms,
                validation_duration_us,
                inference_duration_ms,
                inference_duration_us,
            });

            Ok(result)
        }
        .instrument(span)
        .await
    }

    pub fn model_schema(&self, model_name: &str) -> Result<ModelSchema, InferenceError> {
        Ok(self.backend_registry.get(model_name)?.schema().clone())
    }

    fn validator_for(
        &self,
        model_name: &str,
        schema: iskander_core::ModelSchema,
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
}
