#[cfg(feature = "onnx")]
use std::{
    path::Path,
    sync::{mpsc, Arc, Mutex},
    time::Duration,
};

#[cfg(feature = "onnx")]
use arrow_array::{Array, ArrayRef, FixedSizeListArray, Float32Array, Int64Array, RecordBatch};
#[cfg(feature = "onnx")]
use arrow_schema::{DataType, Field, Schema};
use async_trait::async_trait;
use iskander_core::{
    BackendKind, InferenceBackend, InferenceError, InferenceRequest, InferenceResponse, ModelSchema,
};
#[cfg(feature = "onnx")]
use iskander_core::{ModelInputSpec, ModelOutputSpec, TensorDType};

#[derive(Debug, Clone)]
pub struct OnnxBackendOptions {
    pub model_path: String,
    pub execution_providers: Vec<String>,
    pub intra_threads: Option<usize>,
    pub inter_threads: Option<usize>,
    pub optimization_level: OnnxOptimizationLevel,
    pub parallel_execution: bool,
    pub memory_pattern: bool,
    pub fixed_sequence_length: Option<i64>,
    pub schema_override: Option<ModelSchema>,
}

impl OnnxBackendOptions {
    pub fn new(model_path: impl Into<String>) -> Self {
        Self {
            model_path: model_path.into(),
            execution_providers: vec!["cpu".to_string()],
            intra_threads: None,
            inter_threads: None,
            optimization_level: OnnxOptimizationLevel::Level3,
            parallel_execution: false,
            memory_pattern: true,
            fixed_sequence_length: None,
            schema_override: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OnnxOptimizationLevel {
    Disable,
    Level1,
    Level2,
    Level3,
}

impl std::str::FromStr for OnnxOptimizationLevel {
    type Err = InferenceError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.to_ascii_lowercase().as_str() {
            "disable" | "disabled" | "none" => Ok(Self::Disable),
            "level1" | "1" | "basic" => Ok(Self::Level1),
            "level2" | "2" | "extended" => Ok(Self::Level2),
            "level3" | "3" | "all" => Ok(Self::Level3),
            other => Err(InferenceError::UnsupportedBackend(format!(
                "unsupported ONNX optimization_level: {other}"
            ))),
        }
    }
}

pub struct OnnxBackend {
    schema: ModelSchema,
    #[cfg(feature = "onnx")]
    plan: OnnxExecutionPlan,
    #[cfg(feature = "onnx")]
    session: Arc<Mutex<ort::session::Session>>,
}

impl OnnxBackend {
    #[cfg(feature = "onnx")]
    pub fn from_options(
        model_name: impl Into<String>,
        options: OnnxBackendOptions,
    ) -> Result<Self, InferenceError> {
        let model_name = model_name.into();
        let mut builder = ort::session::Session::builder().map_backend_err()?;

        builder = builder
            .with_optimization_level(options.optimization_level.into())
            .map_backend_err()?;
        builder = builder
            .with_parallel_execution(options.parallel_execution)
            .map_backend_err()?;
        builder = builder
            .with_memory_pattern(options.memory_pattern)
            .map_backend_err()?;

        if let Some(threads) = options.intra_threads {
            builder = builder.with_intra_threads(threads).map_backend_err()?;
        }
        if let Some(threads) = options.inter_threads {
            builder = builder.with_inter_threads(threads).map_backend_err()?;
        }

        let execution_providers = execution_providers(&options.execution_providers)?;
        if !execution_providers.is_empty() {
            builder = builder
                .with_execution_providers(execution_providers)
                .map_backend_err()?;
        }

        let session = builder
            .commit_from_file(Path::new(&options.model_path))
            .map_backend_err()?;
        let schema = options.schema_override.unwrap_or(model_schema_from_session(
            &model_name,
            &session,
            options.fixed_sequence_length,
        )?);

        let plan = OnnxExecutionPlan::compile(&schema)?;

        Ok(Self {
            schema,
            plan,
            session: Arc::new(Mutex::new(session)),
        })
    }

    #[cfg(not(feature = "onnx"))]
    pub fn from_options(
        _model_name: impl Into<String>,
        _options: OnnxBackendOptions,
    ) -> Result<Self, InferenceError> {
        Err(InferenceError::UnsupportedBackend(
            "onnx feature is disabled".to_string(),
        ))
    }

    pub fn new(schema: ModelSchema, model_path: impl Into<String>) -> Result<Self, InferenceError> {
        Self::from_options(
            schema.model_name.clone(),
            OnnxBackendOptions::new(model_path),
        )
    }
}

#[async_trait]
impl InferenceBackend for OnnxBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::Onnx
    }

    fn name(&self) -> &str {
        "onnx"
    }

    fn schema(&self) -> &ModelSchema {
        &self.schema
    }

    #[cfg(feature = "onnx")]
    async fn infer(&self, request: InferenceRequest) -> Result<InferenceResponse, InferenceError> {
        let plan = self.plan.clone();
        let session = Arc::clone(&self.session);
        tokio::task::spawn_blocking(move || infer_blocking(plan, session, request))
            .await
            .map_err(|err| InferenceError::Internal(format!("ONNX blocking task failed: {err}")))?
    }

    #[cfg(not(feature = "onnx"))]
    async fn infer(&self, _request: InferenceRequest) -> Result<InferenceResponse, InferenceError> {
        Err(InferenceError::UnsupportedBackend(
            "onnx feature is disabled".to_string(),
        ))
    }
}

#[cfg(feature = "onnx")]
fn infer_blocking(
    plan: OnnxExecutionPlan,
    session: Arc<Mutex<ort::session::Session>>,
    request: InferenceRequest,
) -> Result<InferenceResponse, InferenceError> {
    let prepared = record_batch_to_onnx_inputs_with_plan(&plan.inputs, &request.batch)?;
    let _borrowed_input_bytes = prepared.borrowed_input_bytes;
    let _copied_input_bytes = prepared.copied_input_bytes;
    let mut session = session
        .lock()
        .map_err(|err| InferenceError::Internal(format!("ONNX session lock poisoned: {err}")))?;
    let mut binding = session.create_binding().map_backend_err()?;
    for (name, value) in &prepared.inputs {
        binding
            .bind_input(name.as_str(), &**value)
            .map_backend_err()?;
    }
    let output_plans = output_buffer_plans_from_plan(&plan.outputs, request.batch.num_rows())?;
    let _preallocated_output_bytes = output_plans
        .iter()
        .map(|plan| plan.element_count * std::mem::size_of::<f32>())
        .sum::<usize>();
    bind_preallocated_outputs(&mut binding, &output_plans)?;
    let run_options = Arc::new(ort::session::RunOptions::new().map_backend_err()?);
    let _timeout_guard = request
        .scheduler_wait_timeout_ms
        .map(|timeout_ms| OrtRunTimeoutGuard::start(timeout_ms, Arc::clone(&run_options)));
    let outputs = session
        .run_binding_with_options(&binding, &run_options)
        .map_backend_err()?;
    let batch = onnx_outputs_to_record_batch_with_plan(&plan, request.batch.num_rows(), &outputs)?;

    Ok(InferenceResponse {
        batch,
        request_id: request.request_id,
    })
}

#[cfg(feature = "onnx")]
struct OrtRunTimeoutGuard {
    cancel: mpsc::Sender<()>,
}

#[cfg(feature = "onnx")]
impl OrtRunTimeoutGuard {
    fn start(timeout_ms: u64, run_options: Arc<ort::session::RunOptions>) -> Self {
        let (cancel, cancelled) = mpsc::channel();
        std::thread::spawn(move || {
            if cancelled
                .recv_timeout(Duration::from_millis(timeout_ms))
                .is_err()
            {
                let _ = run_options.terminate();
            }
        });
        Self { cancel }
    }
}

#[cfg(feature = "onnx")]
impl Drop for OrtRunTimeoutGuard {
    fn drop(&mut self) {
        let _ = self.cancel.send(());
    }
}

#[cfg(feature = "onnx")]
fn model_schema_from_session(
    model_name: &str,
    session: &ort::session::Session,
    fixed_sequence_length: Option<i64>,
) -> Result<ModelSchema, InferenceError> {
    model_schema_from_outlets(
        model_name,
        session.inputs(),
        session.outputs(),
        fixed_sequence_length,
    )
}

#[cfg(feature = "onnx")]
pub fn infer_model_schema_from_file(
    model_name: &str,
    model_path: &Path,
    fixed_sequence_length: Option<i64>,
) -> Result<ModelSchema, InferenceError> {
    let session = ort::session::Session::builder()
        .map_backend_err()?
        .commit_from_file(model_path)
        .map_backend_err()?;
    model_schema_from_session(model_name, &session, fixed_sequence_length)
}

#[cfg(feature = "onnx")]
fn model_schema_from_outlets(
    model_name: &str,
    inputs: &[ort::value::Outlet],
    outputs: &[ort::value::Outlet],
    fixed_sequence_length: Option<i64>,
) -> Result<ModelSchema, InferenceError> {
    let inputs = inputs
        .iter()
        .map(|outlet| input_spec_from_outlet(outlet, fixed_sequence_length))
        .collect::<Result<Vec<_>, _>>()?;
    let outputs = outputs
        .iter()
        .map(|outlet| output_spec_from_outlet(outlet, fixed_sequence_length))
        .collect::<Result<Vec<_>, _>>()?;

    Ok(ModelSchema {
        model_name: model_name.to_string(),
        version: None,
        inputs,
        outputs,
    })
}

#[cfg(feature = "onnx")]
fn input_spec_from_outlet(
    outlet: &ort::value::Outlet,
    fixed_sequence_length: Option<i64>,
) -> Result<ModelInputSpec, InferenceError> {
    let (dtype, shape) = dtype_and_shape(outlet.dtype())?;
    Ok(ModelInputSpec {
        name: outlet.name().to_string(),
        dtype,
        shape: arrow_column_shape(&shape, fixed_sequence_length)?,
        required: true,
    })
}

#[cfg(feature = "onnx")]
fn output_spec_from_outlet(
    outlet: &ort::value::Outlet,
    fixed_sequence_length: Option<i64>,
) -> Result<ModelOutputSpec, InferenceError> {
    let (dtype, shape) = dtype_and_shape(outlet.dtype())?;
    Ok(ModelOutputSpec {
        name: outlet.name().to_string(),
        dtype,
        shape: arrow_column_shape(&shape, fixed_sequence_length)?,
    })
}

#[cfg(feature = "onnx")]
fn dtype_and_shape(
    value_type: &ort::value::ValueType,
) -> Result<(TensorDType, Vec<i64>), InferenceError> {
    match value_type {
        ort::value::ValueType::Tensor { ty, shape, .. } => {
            let dtype = match ty {
                ort::value::TensorElementType::Float32 => TensorDType::F32,
                ort::value::TensorElementType::Int64 => TensorDType::I64,
                other => {
                    return Err(InferenceError::UnsupportedBackend(format!(
                        "ONNX tensor dtype {other:?} is not supported yet; current backend supports Float32 and Int64"
                    )));
                }
            };
            Ok((dtype, shape.iter().copied().collect()))
        }
        other => Err(InferenceError::UnsupportedBackend(format!(
            "ONNX value type {other:?} is not supported; only tensors are supported"
        ))),
    }
}

#[cfg(feature = "onnx")]
fn arrow_column_shape(
    onnx_shape: &[i64],
    fixed_sequence_length: Option<i64>,
) -> Result<Vec<i64>, InferenceError> {
    if onnx_shape.len() <= 1 {
        return Ok(Vec::new());
    } else {
        onnx_shape[1..]
            .iter()
            .map(|dim| match *dim {
                fixed if fixed > 0 => Ok(fixed),
                dynamic if dynamic < 0 => fixed_sequence_length.ok_or_else(|| {
                    InferenceError::UnsupportedBackend(format!(
                        "dynamic ONNX dimension {dynamic} requires fixed_sequence_length for Arrow fixed-size list schema"
                    ))
                }),
                invalid => Err(InferenceError::UnsupportedBackend(format!(
                    "invalid ONNX dimension {invalid}; Arrow schema requires positive fixed dimensions"
                ))),
            })
            .collect()
    }
}

#[cfg(feature = "onnx")]
struct PreparedOnnxInputs<'a> {
    inputs: Vec<(String, ort::session::SessionInputValue<'a>)>,
    borrowed_input_bytes: usize,
    copied_input_bytes: usize,
}

#[cfg(feature = "onnx")]
#[derive(Debug, Clone)]
struct OnnxExecutionPlan {
    inputs: Vec<OnnxInputPlan>,
    outputs: Vec<OnnxOutputPlan>,
    output_schema: std::sync::Arc<Schema>,
}

#[cfg(feature = "onnx")]
impl OnnxExecutionPlan {
    fn compile(schema: &ModelSchema) -> Result<Self, InferenceError> {
        let inputs = schema
            .inputs
            .iter()
            .cloned()
            .enumerate()
            .map(|(preferred_column_index, spec)| {
                OnnxInputPlan::compile(spec, preferred_column_index)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let outputs = schema
            .outputs
            .iter()
            .map(OnnxOutputPlan::compile)
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            inputs,
            outputs,
            output_schema: std::sync::Arc::new(schema.output_arrow_schema()?),
        })
    }
}

#[cfg(feature = "onnx")]
#[derive(Debug, Clone)]
struct OnnxInputPlan {
    name: String,
    dtype: TensorDType,
    preferred_column_index: usize,
    spec: ModelInputSpec,
}

#[cfg(feature = "onnx")]
impl OnnxInputPlan {
    fn compile(
        spec: ModelInputSpec,
        preferred_column_index: usize,
    ) -> Result<Self, InferenceError> {
        if !spec.shape.is_empty() && fixed_size_width(&spec.shape).is_none() {
            return Err(InferenceError::Backend(format!(
                "invalid ONNX input shape for {}: {:?}",
                spec.name, spec.shape
            )));
        }
        Ok(Self {
            name: spec.name.clone(),
            dtype: spec.dtype,
            preferred_column_index,
            spec,
        })
    }
}

#[cfg(feature = "onnx")]
#[derive(Debug, Clone)]
struct OnnxOutputPlan {
    name: String,
    spec: ModelOutputSpec,
    per_row_elements: usize,
}

#[cfg(feature = "onnx")]
impl OnnxOutputPlan {
    fn compile(spec: &ModelOutputSpec) -> Result<Self, InferenceError> {
        if spec.dtype != TensorDType::F32 {
            return Err(InferenceError::UnsupportedBackend(format!(
                "ONNX output dtype {:?} is not supported yet",
                spec.dtype
            )));
        }
        let per_row_elements = if spec.shape.is_empty() {
            1
        } else {
            fixed_size_width(&spec.shape).ok_or_else(|| {
                InferenceError::Backend(format!(
                    "invalid ONNX output shape for {}: {:?}",
                    spec.name, spec.shape
                ))
            })? as usize
        };
        Ok(Self {
            name: spec.name.clone(),
            spec: spec.clone(),
            per_row_elements,
        })
    }
}

#[cfg(feature = "onnx")]
struct PreparedOnnxInput<'a> {
    value: ort::session::SessionInputValue<'a>,
    borrowed_bytes: usize,
    copied_bytes: usize,
}

#[cfg(all(feature = "onnx", test))]
fn record_batch_to_onnx_inputs_with_stats<'a>(
    specs: &[ModelInputSpec],
    batch: &'a RecordBatch,
) -> Result<PreparedOnnxInputs<'a>, InferenceError> {
    let plans = specs
        .iter()
        .cloned()
        .enumerate()
        .map(|(preferred_column_index, spec)| OnnxInputPlan::compile(spec, preferred_column_index))
        .collect::<Result<Vec<_>, _>>()?;
    record_batch_to_onnx_inputs_with_plan(&plans, batch)
}

#[cfg(feature = "onnx")]
fn record_batch_to_onnx_inputs_with_plan<'a>(
    plans: &[OnnxInputPlan],
    batch: &'a RecordBatch,
) -> Result<PreparedOnnxInputs<'a>, InferenceError> {
    let mut inputs = Vec::with_capacity(plans.len());
    let mut borrowed_input_bytes = 0;
    let mut copied_input_bytes = 0;

    for plan in plans {
        let column = input_column(batch, plan)?;
        let prepared = match plan.dtype {
            TensorDType::F32 => f32_column_to_tensor_input(&plan.spec, column, batch.num_rows())?,
            TensorDType::I64 => i64_column_to_tensor_input(&plan.spec, column, batch.num_rows())?,
            other => {
                return Err(InferenceError::UnsupportedBackend(format!(
                    "ONNX input dtype {other:?} is not supported yet"
                )));
            }
        };
        borrowed_input_bytes += prepared.borrowed_bytes;
        copied_input_bytes += prepared.copied_bytes;
        inputs.push((plan.name.clone(), prepared.value));
    }

    Ok(PreparedOnnxInputs {
        inputs,
        borrowed_input_bytes,
        copied_input_bytes,
    })
}

#[cfg(feature = "onnx")]
fn input_column<'a>(
    batch: &'a RecordBatch,
    plan: &OnnxInputPlan,
) -> Result<&'a ArrayRef, InferenceError> {
    if let Some(field) = batch.schema().fields().get(plan.preferred_column_index) {
        if field.name() == &plan.name {
            return Ok(batch.column(plan.preferred_column_index));
        }
    }
    batch
        .column_by_name(&plan.name)
        .ok_or_else(|| InferenceError::Schema(format!("missing required column: {}", plan.name)))
}

#[cfg(feature = "onnx")]
fn f32_column_to_tensor_input<'a>(
    spec: &ModelInputSpec,
    column: &'a ArrayRef,
    rows: usize,
) -> Result<PreparedOnnxInput<'a>, InferenceError> {
    let (shape, view) = f32_column_to_tensor_view(spec, column, rows)?;
    if let Some(data) = view {
        let borrowed_bytes = std::mem::size_of_val(data);
        let value = ort::value::TensorRef::from_array_view((shape, data))
            .map_backend_err()?
            .into();
        return Ok(PreparedOnnxInput {
            value,
            borrowed_bytes,
            copied_bytes: 0,
        });
    }

    let (shape, values) = f32_column_to_tensor_parts(spec, column, rows)?;
    let copied_bytes = values.len() * std::mem::size_of::<f32>();
    let value = ort::value::Tensor::from_array((shape, values.into_boxed_slice()))
        .map_backend_err()?
        .into();
    Ok(PreparedOnnxInput {
        value,
        borrowed_bytes: 0,
        copied_bytes,
    })
}

#[cfg(feature = "onnx")]
fn i64_column_to_tensor_input<'a>(
    spec: &ModelInputSpec,
    column: &'a ArrayRef,
    rows: usize,
) -> Result<PreparedOnnxInput<'a>, InferenceError> {
    let (shape, view) = i64_column_to_tensor_view(spec, column, rows)?;
    if let Some(data) = view {
        let borrowed_bytes = std::mem::size_of_val(data);
        let value = ort::value::TensorRef::from_array_view((shape, data))
            .map_backend_err()?
            .into();
        return Ok(PreparedOnnxInput {
            value,
            borrowed_bytes,
            copied_bytes: 0,
        });
    }

    let (shape, values) = i64_column_to_tensor_parts(spec, column, rows)?;
    let copied_bytes = values.len() * std::mem::size_of::<i64>();
    let value = ort::value::Tensor::from_array((shape, values.into_boxed_slice()))
        .map_backend_err()?
        .into();
    Ok(PreparedOnnxInput {
        value,
        borrowed_bytes: 0,
        copied_bytes,
    })
}

#[cfg(feature = "onnx")]
fn f32_column_to_tensor_view<'a>(
    spec: &ModelInputSpec,
    column: &'a ArrayRef,
    rows: usize,
) -> Result<(Vec<i64>, Option<&'a [f32]>), InferenceError> {
    if spec.shape.is_empty() {
        let array = column
            .as_any()
            .downcast_ref::<Float32Array>()
            .ok_or_else(|| {
                InferenceError::Schema(format!("column {} must be Float32", spec.name))
            })?;
        return Ok((vec![rows as i64], primitive_f32_slice(array)));
    }

    let (tensor_shape, values, parent_null_count) = fixed_list_values::<Float32Array>(
        spec,
        column,
        "Float32",
        std::any::type_name::<Float32Array>(),
        rows,
    )?;
    if parent_null_count > 0 {
        Ok((tensor_shape, None))
    } else {
        Ok((tensor_shape, primitive_f32_slice(values)))
    }
}

#[cfg(feature = "onnx")]
fn i64_column_to_tensor_view<'a>(
    spec: &ModelInputSpec,
    column: &'a ArrayRef,
    rows: usize,
) -> Result<(Vec<i64>, Option<&'a [i64]>), InferenceError> {
    if spec.shape.is_empty() {
        let array = column
            .as_any()
            .downcast_ref::<Int64Array>()
            .ok_or_else(|| InferenceError::Schema(format!("column {} must be Int64", spec.name)))?;
        return Ok((vec![rows as i64], primitive_i64_slice(array)));
    }

    let (tensor_shape, values, parent_null_count) = fixed_list_values::<Int64Array>(
        spec,
        column,
        "Int64",
        std::any::type_name::<Int64Array>(),
        rows,
    )?;
    if parent_null_count > 0 {
        Ok((tensor_shape, None))
    } else {
        Ok((tensor_shape, primitive_i64_slice(values)))
    }
}

#[cfg(feature = "onnx")]
fn fixed_list_values<'a, T: 'static>(
    spec: &ModelInputSpec,
    column: &'a ArrayRef,
    dtype_name: &str,
    _rust_type_name: &str,
    rows: usize,
) -> Result<(Vec<i64>, &'a T, usize), InferenceError> {
    let expected_width = fixed_size_width(&spec.shape).ok_or_else(|| {
        InferenceError::Schema(format!(
            "invalid shape for column {}: {:?}",
            spec.name, spec.shape
        ))
    })?;
    let list = column
        .as_any()
        .downcast_ref::<FixedSizeListArray>()
        .ok_or_else(|| {
            InferenceError::Schema(format!(
                "column {} must be fixed_size_list<{}>[{}]",
                spec.name, dtype_name, expected_width
            ))
        })?;
    if list.value_length() != expected_width {
        return Err(InferenceError::Schema(format!(
            "column {} expected fixed_size_list width {}, got {}",
            spec.name,
            expected_width,
            list.value_length()
        )));
    }
    let values = list.values().as_any().downcast_ref::<T>().ok_or_else(|| {
        InferenceError::Schema(format!(
            "column {} list values must be {}",
            spec.name, dtype_name
        ))
    })?;
    let mut tensor_shape = Vec::with_capacity(spec.shape.len() + 1);
    tensor_shape.push(rows as i64);
    tensor_shape.extend(spec.shape.iter().copied());
    Ok((tensor_shape, values, list.null_count()))
}

#[cfg(feature = "onnx")]
fn primitive_f32_slice(array: &Float32Array) -> Option<&[f32]> {
    if array.null_count() == 0 {
        Some(array.values())
    } else {
        None
    }
}

#[cfg(feature = "onnx")]
fn primitive_i64_slice(array: &Int64Array) -> Option<&[i64]> {
    if array.null_count() == 0 {
        Some(array.values())
    } else {
        None
    }
}

#[cfg(feature = "onnx")]
fn f32_column_to_tensor_parts(
    spec: &ModelInputSpec,
    column: &ArrayRef,
    rows: usize,
) -> Result<(Vec<i64>, Vec<f32>), InferenceError> {
    if spec.shape.is_empty() {
        let array = column
            .as_any()
            .downcast_ref::<Float32Array>()
            .ok_or_else(|| {
                InferenceError::Schema(format!("column {} must be Float32", spec.name))
            })?;
        let values = (0..array.len())
            .map(|row| {
                if array.is_null(row) {
                    0.0
                } else {
                    array.value(row)
                }
            })
            .collect::<Vec<_>>();
        return Ok((vec![rows as i64], values));
    }

    let expected_width = fixed_size_width(&spec.shape).ok_or_else(|| {
        InferenceError::Schema(format!(
            "invalid shape for column {}: {:?}",
            spec.name, spec.shape
        ))
    })?;
    let list = column
        .as_any()
        .downcast_ref::<FixedSizeListArray>()
        .ok_or_else(|| {
            InferenceError::Schema(format!(
                "column {} must be fixed_size_list<Float32>[{}]",
                spec.name, expected_width
            ))
        })?;
    if list.value_length() != expected_width {
        return Err(InferenceError::Schema(format!(
            "column {} expected fixed_size_list width {}, got {}",
            spec.name,
            expected_width,
            list.value_length()
        )));
    }
    let values = list
        .values()
        .as_any()
        .downcast_ref::<Float32Array>()
        .ok_or_else(|| {
            InferenceError::Schema(format!("column {} list values must be Float32", spec.name))
        })?;
    let width = expected_width as usize;
    let mut data = Vec::with_capacity(rows * width);
    for row in 0..rows {
        for offset in 0..width {
            let idx = row * width + offset;
            data.push(if list.is_null(row) || values.is_null(idx) {
                0.0
            } else {
                values.value(idx)
            });
        }
    }
    let mut tensor_shape = Vec::with_capacity(spec.shape.len() + 1);
    tensor_shape.push(rows as i64);
    tensor_shape.extend(spec.shape.iter().copied());
    Ok((tensor_shape, data))
}

#[cfg(feature = "onnx")]
fn i64_column_to_tensor_parts(
    spec: &ModelInputSpec,
    column: &ArrayRef,
    rows: usize,
) -> Result<(Vec<i64>, Vec<i64>), InferenceError> {
    if spec.shape.is_empty() {
        let array = column
            .as_any()
            .downcast_ref::<Int64Array>()
            .ok_or_else(|| InferenceError::Schema(format!("column {} must be Int64", spec.name)))?;
        let values = (0..array.len())
            .map(|row| {
                if array.is_null(row) {
                    0
                } else {
                    array.value(row)
                }
            })
            .collect::<Vec<_>>();
        return Ok((vec![rows as i64], values));
    }

    let expected_width = fixed_size_width(&spec.shape).ok_or_else(|| {
        InferenceError::Schema(format!(
            "invalid shape for column {}: {:?}",
            spec.name, spec.shape
        ))
    })?;
    let list = column
        .as_any()
        .downcast_ref::<FixedSizeListArray>()
        .ok_or_else(|| {
            InferenceError::Schema(format!(
                "column {} must be fixed_size_list<Int64>[{}]",
                spec.name, expected_width
            ))
        })?;
    if list.value_length() != expected_width {
        return Err(InferenceError::Schema(format!(
            "column {} expected fixed_size_list width {}, got {}",
            spec.name,
            expected_width,
            list.value_length()
        )));
    }
    let values = list
        .values()
        .as_any()
        .downcast_ref::<Int64Array>()
        .ok_or_else(|| {
            InferenceError::Schema(format!("column {} list values must be Int64", spec.name))
        })?;
    let width = expected_width as usize;
    let mut data = Vec::with_capacity(rows * width);
    for row in 0..rows {
        for offset in 0..width {
            let idx = row * width + offset;
            data.push(if list.is_null(row) || values.is_null(idx) {
                0
            } else {
                values.value(idx)
            });
        }
    }
    let mut tensor_shape = Vec::with_capacity(spec.shape.len() + 1);
    tensor_shape.push(rows as i64);
    tensor_shape.extend(spec.shape.iter().copied());
    Ok((tensor_shape, data))
}

#[cfg(feature = "onnx")]
#[derive(Debug, Clone, PartialEq, Eq)]
struct OutputBufferPlan {
    name: String,
    shape: Vec<i64>,
    element_count: usize,
}

#[cfg(all(feature = "onnx", test))]
fn output_buffer_plans(
    specs: &[ModelOutputSpec],
    requested_rows: usize,
) -> Result<Vec<OutputBufferPlan>, InferenceError> {
    let plans = specs
        .iter()
        .map(OnnxOutputPlan::compile)
        .collect::<Result<Vec<_>, _>>()?;
    output_buffer_plans_from_plan(&plans, requested_rows)
}

#[cfg(feature = "onnx")]
fn output_buffer_plans_from_plan(
    plans: &[OnnxOutputPlan],
    requested_rows: usize,
) -> Result<Vec<OutputBufferPlan>, InferenceError> {
    plans
        .iter()
        .map(|plan| {
            let element_count = requested_rows
                .checked_mul(plan.per_row_elements)
                .ok_or_else(|| {
                    InferenceError::Limit(format!(
                        "output element count overflow for {}",
                        plan.name
                    ))
                })?;
            let mut shape = Vec::with_capacity(plan.spec.shape.len() + 1);
            shape.push(requested_rows as i64);
            shape.extend(plan.spec.shape.iter().copied());
            Ok(OutputBufferPlan {
                name: plan.name.clone(),
                shape,
                element_count,
            })
        })
        .collect()
}

#[cfg(feature = "onnx")]
fn bind_preallocated_outputs(
    binding: &mut ort::session::IoBinding,
    plans: &[OutputBufferPlan],
) -> Result<(), InferenceError> {
    for plan in plans {
        let output = ort::value::Tensor::from_array((
            plan.shape.clone(),
            vec![0.0_f32; plan.element_count].into_boxed_slice(),
        ))
        .map_backend_err()?;
        binding
            .bind_output(plan.name.as_str(), output)
            .map_backend_err()?;
    }
    Ok(())
}

#[cfg(feature = "onnx")]
fn onnx_outputs_to_record_batch_with_plan(
    plan: &OnnxExecutionPlan,
    requested_rows: usize,
    outputs: &ort::session::SessionOutputs<'_>,
) -> Result<RecordBatch, InferenceError> {
    let mut columns = Vec::with_capacity(plan.outputs.len());

    for output_plan in &plan.outputs {
        let output = outputs.get(output_plan.name.as_str()).ok_or_else(|| {
            InferenceError::Backend(format!(
                "ONNX output {} was not returned by session",
                output_plan.name
            ))
        })?;
        let (shape, data) = output.try_extract_tensor::<f32>().map_backend_err()?;
        let shape = shape.iter().copied().collect::<Vec<_>>();
        columns.push(f32_tensor_to_arrow_array(
            &output_plan.spec,
            requested_rows,
            &shape,
            data,
        )?);
    }

    RecordBatch::try_new(std::sync::Arc::clone(&plan.output_schema), columns)
        .map_err(|err| InferenceError::Backend(err.to_string()))
}

#[cfg(feature = "onnx")]
fn f32_tensor_to_arrow_array(
    spec: &ModelOutputSpec,
    requested_rows: usize,
    tensor_shape: &[i64],
    data: &[f32],
) -> Result<ArrayRef, InferenceError> {
    let (_, column) = f32_tensor_to_arrow_column(spec, requested_rows, tensor_shape, data)?;
    Ok(column)
}

#[cfg(feature = "onnx")]
fn f32_tensor_to_arrow_column(
    spec: &ModelOutputSpec,
    requested_rows: usize,
    tensor_shape: &[i64],
    data: &[f32],
) -> Result<(Field, ArrayRef), InferenceError> {
    if spec.shape.is_empty() {
        if data.len() != requested_rows {
            return Err(InferenceError::Backend(format!(
                "ONNX output {} expected {} rows, got {} values with shape {:?}",
                spec.name,
                requested_rows,
                data.len(),
                tensor_shape
            )));
        }
        return Ok((
            Field::new(&spec.name, DataType::Float32, false),
            std::sync::Arc::new(Float32Array::from(data.to_vec())) as ArrayRef,
        ));
    }

    if !spec.shape.is_empty() {
        let width = fixed_size_width(&spec.shape).ok_or_else(|| {
            InferenceError::Backend(format!(
                "invalid ONNX output shape for {}: {:?}",
                spec.name, spec.shape
            ))
        })?;
        if data.len() != requested_rows * width as usize {
            return Err(InferenceError::Backend(format!(
                "ONNX output {} expected {} values, got {} with shape {:?}",
                spec.name,
                requested_rows * width as usize,
                data.len(),
                tensor_shape
            )));
        }
        let values = std::sync::Arc::new(Float32Array::from(data.to_vec())) as ArrayRef;
        let column = FixedSizeListArray::try_new(
            std::sync::Arc::new(Field::new("item", DataType::Float32, true)),
            width,
            values,
            None,
        )
        .map_err(|err| InferenceError::Backend(err.to_string()))?;
        return Ok((
            Field::new(
                &spec.name,
                DataType::FixedSizeList(
                    std::sync::Arc::new(Field::new("item", DataType::Float32, true)),
                    width,
                ),
                false,
            ),
            std::sync::Arc::new(column) as ArrayRef,
        ));
    }

    Err(InferenceError::UnsupportedBackend(format!(
        "ONNX output {} has shape {:?}; current backend supports scalar or rank-2 Float32 tensors",
        spec.name, spec.shape
    )))
}

#[cfg(feature = "onnx")]
fn fixed_size_width(shape: &[i64]) -> Option<i32> {
    let width = shape.iter().try_fold(1_i64, |acc, dim| {
        if *dim > 0 {
            acc.checked_mul(*dim)
        } else {
            None
        }
    })?;
    i32::try_from(width).ok()
}

#[cfg(feature = "onnx")]
fn execution_providers(
    names: &[String],
) -> Result<Vec<ort::ep::ExecutionProviderDispatch>, InferenceError> {
    let names = if names.is_empty() {
        vec!["cpu".to_string()]
    } else {
        names.to_vec()
    };

    names
        .iter()
        .map(|name| match name.to_ascii_lowercase().as_str() {
            "cpu" => Ok(ort::ep::CPU::default().build().error_on_failure()),
            "cuda" => Ok(ort::ep::CUDA::default().build().error_on_failure()),
            "tensorrt" | "tensor-rt" => Ok(ort::ep::TensorRT::default().build().error_on_failure()),
            "coreml" | "core-ml" => Ok(ort::ep::CoreML::default().build().error_on_failure()),
            "openvino" => Ok(ort::ep::OpenVINO::default().build().error_on_failure()),
            "xnnpack" => Ok(ort::ep::XNNPACK::default().build().error_on_failure()),
            other => Err(InferenceError::UnsupportedBackend(format!(
                "unsupported ONNX execution provider: {other}"
            ))),
        })
        .collect()
}

#[cfg(feature = "onnx")]
impl From<OnnxOptimizationLevel> for ort::session::builder::GraphOptimizationLevel {
    fn from(value: OnnxOptimizationLevel) -> Self {
        match value {
            OnnxOptimizationLevel::Disable => Self::Disable,
            OnnxOptimizationLevel::Level1 => Self::Level1,
            OnnxOptimizationLevel::Level2 => Self::Level2,
            OnnxOptimizationLevel::Level3 => Self::Level3,
        }
    }
}

#[cfg(feature = "onnx")]
trait MapBackendErr<T> {
    fn map_backend_err(self) -> Result<T, InferenceError>;
}

#[cfg(feature = "onnx")]
impl<T, E: std::fmt::Display> MapBackendErr<T> for Result<T, E> {
    fn map_backend_err(self) -> Result<T, InferenceError> {
        self.map_err(|err| InferenceError::Backend(err.to_string()))
    }
}

#[cfg(feature = "onnx")]
#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow_array::{
        builder::{FixedSizeListBuilder, Float32Builder},
        ArrayRef, FixedSizeListArray, Float32Array, Int64Array, RecordBatch,
    };
    use arrow_schema::{DataType, Field, Schema};

    use super::*;

    #[test]
    fn maps_float32_scalar_and_fixed_list_inputs_to_tensors() {
        let specs = vec![
            ModelInputSpec {
                name: "feature".to_string(),
                dtype: TensorDType::F32,
                shape: vec![],
                required: true,
            },
            ModelInputSpec {
                name: "embedding".to_string(),
                dtype: TensorDType::F32,
                shape: vec![2],
                required: true,
            },
        ];
        let values = Arc::new(Float32Array::from(vec![1.0, 2.0, 3.0, 4.0])) as ArrayRef;
        let embedding = Arc::new(
            FixedSizeListArray::try_new(
                Arc::new(Field::new("item", DataType::Float32, true)),
                2,
                values,
                None,
            )
            .unwrap(),
        ) as ArrayRef;
        let batch = RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("feature", DataType::Float32, false),
                Field::new(
                    "embedding",
                    DataType::FixedSizeList(
                        Arc::new(Field::new("item", DataType::Float32, true)),
                        2,
                    ),
                    false,
                ),
            ])),
            vec![
                Arc::new(Float32Array::from(vec![5.0, 6.0])) as ArrayRef,
                embedding,
            ],
        )
        .unwrap();

        let prepared = record_batch_to_onnx_inputs_with_stats(&specs, &batch).unwrap();
        let (_, feature) = &prepared.inputs[0];
        let (shape, data) = feature.try_extract_tensor::<f32>().unwrap();
        assert_eq!(shape.iter().copied().collect::<Vec<_>>(), vec![2]);
        assert_eq!(data, &[5.0, 6.0]);

        let (_, embedding) = &prepared.inputs[1];
        let (shape, data) = embedding.try_extract_tensor::<f32>().unwrap();
        assert_eq!(shape.iter().copied().collect::<Vec<_>>(), vec![2, 2]);
        assert_eq!(data, &[1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn borrows_contiguous_float32_fixed_list_input_without_copy() {
        let specs = vec![ModelInputSpec {
            name: "features".to_string(),
            dtype: TensorDType::F32,
            shape: vec![4],
            required: true,
        }];
        let values = Arc::new(Float32Array::from(vec![
            1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0,
        ])) as ArrayRef;
        let features = Arc::new(
            FixedSizeListArray::try_new(
                Arc::new(Field::new("item", DataType::Float32, false)),
                4,
                values.clone(),
                None,
            )
            .unwrap(),
        ) as ArrayRef;
        let batch = RecordBatch::try_new(
            Arc::new(Schema::new(vec![Field::new(
                "features",
                DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, false)), 4),
                false,
            )])),
            vec![features],
        )
        .unwrap();

        let prepared = record_batch_to_onnx_inputs_with_stats(&specs, &batch).unwrap();

        assert_eq!(prepared.copied_input_bytes, 0);
        assert_eq!(
            prepared.borrowed_input_bytes,
            8 * std::mem::size_of::<f32>()
        );
        let (_, features) = &prepared.inputs[0];
        let (shape, data) = features.try_extract_tensor::<f32>().unwrap();
        assert_eq!(shape.iter().copied().collect::<Vec<_>>(), vec![2, 4]);
        assert_eq!(data, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
    }

    #[test]
    fn copies_nullable_float32_fixed_list_input_for_null_substitution() {
        let specs = vec![ModelInputSpec {
            name: "features".to_string(),
            dtype: TensorDType::F32,
            shape: vec![2],
            required: true,
        }];
        let values = Arc::new(Float32Array::from(vec![
            Some(1.0_f32),
            None,
            Some(3.0),
            Some(4.0),
        ])) as ArrayRef;
        let features = Arc::new(
            FixedSizeListArray::try_new(
                Arc::new(Field::new("item", DataType::Float32, true)),
                2,
                values,
                None,
            )
            .unwrap(),
        ) as ArrayRef;
        let batch = RecordBatch::try_new(
            Arc::new(Schema::new(vec![Field::new(
                "features",
                DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), 2),
                false,
            )])),
            vec![features],
        )
        .unwrap();

        let prepared = record_batch_to_onnx_inputs_with_stats(&specs, &batch).unwrap();

        assert_eq!(prepared.borrowed_input_bytes, 0);
        assert_eq!(prepared.copied_input_bytes, 4 * std::mem::size_of::<f32>());
        let (_, features) = &prepared.inputs[0];
        let (_, data) = features.try_extract_tensor::<f32>().unwrap();
        assert_eq!(data, &[1.0, 0.0, 3.0, 4.0]);
    }

    #[test]
    fn copies_nullable_float32_fixed_list_parent_for_null_substitution() {
        let specs = vec![ModelInputSpec {
            name: "features".to_string(),
            dtype: TensorDType::F32,
            shape: vec![2],
            required: true,
        }];
        let mut builder = FixedSizeListBuilder::new(Float32Builder::new(), 2);
        builder.values().append_value(1.0);
        builder.values().append_value(2.0);
        builder.append(true);
        builder.values().append_value(3.0);
        builder.values().append_value(4.0);
        builder.append(false);
        let features = Arc::new(builder.finish()) as ArrayRef;
        let batch = RecordBatch::try_new(
            Arc::new(Schema::new(vec![Field::new(
                "features",
                DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), 2),
                true,
            )])),
            vec![features],
        )
        .unwrap();

        let prepared = record_batch_to_onnx_inputs_with_stats(&specs, &batch).unwrap();

        assert_eq!(prepared.borrowed_input_bytes, 0);
        assert_eq!(prepared.copied_input_bytes, 4 * std::mem::size_of::<f32>());
        let (_, features) = &prepared.inputs[0];
        let (_, data) = features.try_extract_tensor::<f32>().unwrap();
        assert_eq!(data, &[1.0, 2.0, 0.0, 0.0]);
    }

    #[test]
    fn plans_preallocated_float32_outputs_for_known_shapes() {
        let specs = vec![
            ModelOutputSpec {
                name: "score".to_string(),
                dtype: TensorDType::F32,
                shape: vec![],
            },
            ModelOutputSpec {
                name: "embedding".to_string(),
                dtype: TensorDType::F32,
                shape: vec![4],
            },
        ];

        let plans = output_buffer_plans(&specs, 3).unwrap();

        assert_eq!(plans.len(), 2);
        assert_eq!(plans[0].name, "score");
        assert_eq!(plans[0].shape, vec![3]);
        assert_eq!(plans[0].element_count, 3);
        assert_eq!(plans[1].name, "embedding");
        assert_eq!(plans[1].shape, vec![3, 4]);
        assert_eq!(plans[1].element_count, 12);
    }

    #[test]
    fn compiles_onnx_execution_plan_from_model_schema() {
        let schema = ModelSchema {
            model_name: "dynamic-mlp".to_string(),
            version: None,
            inputs: vec![ModelInputSpec {
                name: "features".to_string(),
                dtype: TensorDType::F32,
                shape: vec![784],
                required: true,
            }],
            outputs: vec![ModelOutputSpec {
                name: "logits".to_string(),
                dtype: TensorDType::F32,
                shape: vec![10],
            }],
        };

        let plan = OnnxExecutionPlan::compile(&schema).unwrap();

        assert_eq!(plan.inputs[0].name, "features");
        assert_eq!(plan.inputs[0].preferred_column_index, 0);
        assert_eq!(plan.outputs[0].name, "logits");
        assert_eq!(plan.outputs[0].per_row_elements, 10);
        assert_eq!(plan.output_schema.field(0).name(), "logits");
    }

    #[test]
    fn rejects_invalid_input_shape_when_compiling_execution_plan() {
        let schema = ModelSchema {
            model_name: "invalid".to_string(),
            version: None,
            inputs: vec![ModelInputSpec {
                name: "features".to_string(),
                dtype: TensorDType::F32,
                shape: vec![0],
                required: true,
            }],
            outputs: vec![ModelOutputSpec {
                name: "logits".to_string(),
                dtype: TensorDType::F32,
                shape: vec![10],
            }],
        };

        assert!(OnnxExecutionPlan::compile(&schema).is_err());
    }

    #[test]
    fn maps_rank2_float32_outputs_to_fixed_size_list() {
        let specs = vec![ModelOutputSpec {
            name: "embedding".to_string(),
            dtype: TensorDType::F32,
            shape: vec![2],
        }];
        let (field, column) =
            f32_tensor_to_arrow_column(&specs[0], 2, &[2, 2], &[1.0, 2.0, 3.0, 4.0]).unwrap();

        assert_eq!(field.name(), "embedding");
        let column = column
            .as_any()
            .downcast_ref::<FixedSizeListArray>()
            .unwrap();
        assert_eq!(column.value_length(), 2);
    }

    #[test]
    fn maps_fixed_list_int64_inputs_to_tensors() {
        let specs = vec![ModelInputSpec {
            name: "input_ids".to_string(),
            dtype: TensorDType::I64,
            shape: vec![4],
            required: true,
        }];
        let values = Arc::new(Int64Array::from(vec![101_i64, 102, 0, 0])) as ArrayRef;
        let input_ids = Arc::new(
            FixedSizeListArray::try_new(
                Arc::new(Field::new("item", DataType::Int64, true)),
                4,
                values,
                None,
            )
            .unwrap(),
        ) as ArrayRef;
        let batch = RecordBatch::try_new(
            Arc::new(Schema::new(vec![Field::new(
                "input_ids",
                DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Int64, true)), 4),
                false,
            )])),
            vec![input_ids],
        )
        .unwrap();

        let prepared = record_batch_to_onnx_inputs_with_stats(&specs, &batch).unwrap();
        let (_, input_ids) = &prepared.inputs[0];
        let (shape, data) = input_ids.try_extract_tensor::<i64>().unwrap();
        assert_eq!(shape.iter().copied().collect::<Vec<_>>(), vec![1, 4]);
        assert_eq!(data, &[101, 102, 0, 0]);
    }

    #[test]
    fn applies_fixed_sequence_length_to_dynamic_onnx_tail_shape() {
        assert_eq!(
            arrow_column_shape(&[-1, -1], Some(32)).unwrap(),
            vec![32],
            "dynamic sequence axis should become fixed Arrow list width"
        );
        assert_eq!(
            arrow_column_shape(&[-1, -1, 384], Some(32)).unwrap(),
            vec![32, 384],
            "rank-3 transformer output should become flattened fixed-size list"
        );
    }

    #[test]
    fn rejects_dynamic_non_batch_dimension_without_fixed_sequence_length() {
        let err = arrow_column_shape(&[-1, -1], None).unwrap_err();
        assert!(err.to_string().contains("dynamic ONNX dimension"));
    }

    #[test]
    fn infers_model_schema_from_outlets() {
        let inputs = vec![
            ort::value::Outlet::new(
                "input_ids",
                ort::value::ValueType::Tensor {
                    ty: ort::value::TensorElementType::Int64,
                    shape: vec![-1_i64, -1].into(),
                    dimension_symbols: ort::value::SymbolicDimensions::empty(2),
                },
            ),
            ort::value::Outlet::new(
                "attention_mask",
                ort::value::ValueType::Tensor {
                    ty: ort::value::TensorElementType::Int64,
                    shape: vec![-1_i64, -1].into(),
                    dimension_symbols: ort::value::SymbolicDimensions::empty(2),
                },
            ),
        ];
        let outputs = vec![ort::value::Outlet::new(
            "logits",
            ort::value::ValueType::Tensor {
                ty: ort::value::TensorElementType::Float32,
                shape: vec![-1_i64, -1, 33].into(),
                dimension_symbols: ort::value::SymbolicDimensions::empty(3),
            },
        )];

        let schema = model_schema_from_outlets("privacy-filter", &inputs, &outputs, Some(128))
            .expect("simple tensor ONNX metadata should infer a model schema");

        assert_eq!(schema.model_name, "privacy-filter");
        assert_eq!(schema.inputs[0].name, "input_ids");
        assert_eq!(schema.inputs[0].dtype, TensorDType::I64);
        assert_eq!(schema.inputs[0].shape, vec![128]);
        assert_eq!(schema.outputs[0].name, "logits");
        assert_eq!(schema.outputs[0].dtype, TensorDType::F32);
        assert_eq!(schema.outputs[0].shape, vec![128, 33]);
    }

    #[test]
    fn rejects_unsupported_onnx_tensor_dtype_in_schema_inference() {
        let inputs = vec![ort::value::Outlet::new(
            "unsupported",
            ort::value::ValueType::Tensor {
                ty: ort::value::TensorElementType::Float16,
                shape: vec![-1_i64, 8].into(),
                dimension_symbols: ort::value::SymbolicDimensions::empty(2),
            },
        )];

        let err = model_schema_from_outlets("unsupported", &inputs, &[], Some(8)).unwrap_err();
        assert!(err.to_string().contains("not supported yet"));
    }

    #[test]
    fn rejects_output_shape_mismatch() {
        let spec = ModelOutputSpec {
            name: "embedding".to_string(),
            dtype: TensorDType::F32,
            shape: vec![2],
        };

        let err = f32_tensor_to_arrow_column(&spec, 2, &[2, 3], &[1.0, 2.0, 3.0]).unwrap_err();
        assert!(err.to_string().contains("expected 4 values"));
    }
}
