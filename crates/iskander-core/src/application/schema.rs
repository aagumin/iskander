use std::collections::{HashMap, HashSet};

use arrow_array::RecordBatch;
use arrow_schema::{DataType, Field};

use crate::domain::{
    estimate_record_batch_bytes, InferenceError, ModelInputSpec, ModelSchema, SecurityLimits,
    TensorDType,
};

#[derive(Debug, Clone)]
pub struct SchemaValidator {
    compiled: CompiledSchemaValidator,
}

impl SchemaValidator {
    pub fn new(model_schema: ModelSchema, limits: SecurityLimits) -> Self {
        Self {
            compiled: CompiledSchemaValidator::new(model_schema, limits),
        }
    }

    pub fn validate(&self, batch: &RecordBatch) -> Result<(), InferenceError> {
        self.compiled.validate(batch)
    }
}

#[derive(Debug, Clone)]
pub struct CompiledSchemaValidator {
    pub model_schema: ModelSchema,
    pub limits: SecurityLimits,
    required_inputs: Vec<String>,
    input_by_name: HashMap<String, ModelInputSpec>,
    input_names: HashSet<String>,
}

impl CompiledSchemaValidator {
    pub fn new(model_schema: ModelSchema, limits: SecurityLimits) -> Self {
        let required_inputs = model_schema
            .inputs
            .iter()
            .filter(|input| input.required)
            .map(|input| input.name.clone())
            .collect::<Vec<_>>();
        let input_by_name = model_schema
            .inputs
            .iter()
            .cloned()
            .map(|input| (input.name.clone(), input))
            .collect::<HashMap<_, _>>();
        let input_names = input_by_name.keys().cloned().collect::<HashSet<_>>();

        Self {
            model_schema,
            limits,
            required_inputs,
            input_by_name,
            input_names,
        }
    }

    pub fn validate(&self, batch: &RecordBatch) -> Result<(), InferenceError> {
        self.validate_limits(batch)?;
        self.validate_contract(batch)?;
        Ok(())
    }

    fn validate_limits(&self, batch: &RecordBatch) -> Result<(), InferenceError> {
        if batch.num_rows() > self.limits.max_batch_rows {
            return Err(InferenceError::Limit(format!(
                "max_batch_rows exceeded: {} > {}",
                batch.num_rows(),
                self.limits.max_batch_rows
            )));
        }

        if batch.num_columns() > self.limits.max_columns {
            return Err(InferenceError::Limit(format!(
                "max_columns exceeded: {} > {}",
                batch.num_columns(),
                self.limits.max_columns
            )));
        }

        let estimated = estimate_record_batch_bytes(batch);
        if estimated > self.limits.max_batch_bytes {
            return Err(InferenceError::Limit(format!(
                "max_batch_bytes exceeded: {estimated} > {}",
                self.limits.max_batch_bytes
            )));
        }

        for field in batch.schema().fields() {
            let depth = nested_depth(field.data_type());
            if depth > self.limits.max_nested_depth {
                return Err(InferenceError::Limit(format!(
                    "max_nested_depth exceeded for column {}: {depth} > {}",
                    field.name(),
                    self.limits.max_nested_depth
                )));
            }
        }

        for (field, column) in batch.schema().fields().iter().zip(batch.columns()) {
            if is_string_or_binary(field.data_type()) {
                let bytes = column.get_array_memory_size();
                if bytes > self.limits.max_string_bytes {
                    return Err(InferenceError::Limit(format!(
                        "max_string_bytes exceeded for column {}: {bytes} > {}",
                        field.name(),
                        self.limits.max_string_bytes
                    )));
                }
            }
        }

        Ok(())
    }

    fn validate_contract(&self, batch: &RecordBatch) -> Result<(), InferenceError> {
        let batch_schema = batch.schema();

        for input_name in &self.required_inputs {
            if batch_schema.index_of(input_name).is_err() {
                return Err(InferenceError::Schema(format!(
                    "missing required column: {}",
                    input_name
                )));
            }
        }

        for field in batch_schema.fields() {
            if !self.input_names.contains(field.name()) {
                return Err(InferenceError::Schema(format!(
                    "unknown column: {}",
                    field.name()
                )));
            }
            let input = &self.input_by_name[field.name()];
            validate_field_dtype(input, field)?;
        }

        Ok(())
    }
}

fn validate_field_dtype(input: &ModelInputSpec, field: &Field) -> Result<(), InferenceError> {
    if !input.shape.is_empty() {
        let expected_len = fixed_size_width(&input.shape).ok_or_else(|| {
            InferenceError::Schema(format!(
                "invalid shape for column {}: {:?}",
                input.name, input.shape
            ))
        })?;
        match field.data_type() {
            DataType::FixedSizeList(inner, len)
                if *len == expected_len && scalar_matches(input.dtype, inner.data_type()) =>
            {
                Ok(())
            }
            actual => Err(InferenceError::Schema(format!(
                "column {} expected fixed_size_list<{:?}>[{}], got {:?}",
                input.name, input.dtype, expected_len, actual
            ))),
        }
    } else if scalar_matches(input.dtype, field.data_type()) {
        Ok(())
    } else {
        Err(InferenceError::Schema(format!(
            "column {} expected {}, got {:?}",
            input.name,
            expected_arrow_type(input.dtype),
            field.data_type()
        )))
    }
}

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

fn scalar_matches(dtype: TensorDType, data_type: &DataType) -> bool {
    matches!(
        (dtype, data_type),
        (TensorDType::F32, DataType::Float32)
            | (TensorDType::F64, DataType::Float64)
            | (TensorDType::I32, DataType::Int32)
            | (TensorDType::I64, DataType::Int64)
            | (TensorDType::U8, DataType::UInt8)
            | (TensorDType::Bool, DataType::Boolean)
            | (TensorDType::Utf8, DataType::Utf8)
            | (TensorDType::Utf8, DataType::LargeUtf8)
    )
}

fn expected_arrow_type(dtype: TensorDType) -> &'static str {
    match dtype {
        TensorDType::F32 => "Float32",
        TensorDType::F64 => "Float64",
        TensorDType::I32 => "Int32",
        TensorDType::I64 => "Int64",
        TensorDType::U8 => "UInt8",
        TensorDType::Bool => "Boolean",
        TensorDType::Utf8 => "Utf8",
    }
}

fn nested_depth(data_type: &DataType) -> usize {
    match data_type {
        DataType::List(field) | DataType::LargeList(field) | DataType::FixedSizeList(field, _) => {
            1 + nested_depth(field.data_type())
        }
        DataType::Struct(fields) => {
            1 + fields
                .iter()
                .map(|field| nested_depth(field.data_type()))
                .max()
                .unwrap_or(0)
        }
        _ => 1,
    }
}

fn is_string_or_binary(data_type: &DataType) -> bool {
    match data_type {
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Binary | DataType::LargeBinary => true,
        DataType::List(field) | DataType::LargeList(field) | DataType::FixedSizeList(field, _) => {
            is_string_or_binary(field.data_type())
        }
        DataType::Struct(fields) => fields
            .iter()
            .any(|field| is_string_or_binary(field.data_type())),
        _ => false,
    }
}
