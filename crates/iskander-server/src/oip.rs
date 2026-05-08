use std::{
    collections::HashMap,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    },
};

use arrow_array::{Array, ArrayRef, FixedSizeListArray, Float32Array, Int64Array, RecordBatch};
use arrow_schema::{DataType, Field};
use iskander_core::{
    InferenceEngine, InferenceError, InferenceRequest, ModelInputSpec, ModelOutputSpec,
    ModelSchema, TensorDType,
};
use tonic::{Request, Response, Status};
use tracing::debug;

pub mod proto {
    use std::{
        collections::HashMap,
        sync::Arc,
        task::{Context, Poll},
    };

    use tonic::codegen::{http, Body, BoxFuture, StdError};

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct ServerLiveRequest {}

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct ServerLiveResponse {
        #[prost(bool, tag = "1")]
        pub live: bool,
    }

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct ServerReadyRequest {}

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct ServerReadyResponse {
        #[prost(bool, tag = "1")]
        pub ready: bool,
    }

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct ModelReadyRequest {
        #[prost(string, tag = "1")]
        pub name: String,
        #[prost(string, tag = "2")]
        pub version: String,
    }

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct ModelReadyResponse {
        #[prost(bool, tag = "1")]
        pub ready: bool,
    }

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct ServerMetadataRequest {}

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct ServerMetadataResponse {
        #[prost(string, tag = "1")]
        pub name: String,
        #[prost(string, tag = "2")]
        pub version: String,
        #[prost(string, repeated, tag = "3")]
        pub extensions: Vec<String>,
    }

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct ModelMetadataRequest {
        #[prost(string, tag = "1")]
        pub name: String,
        #[prost(string, tag = "2")]
        pub version: String,
    }

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct ModelMetadataResponse {
        #[prost(string, tag = "1")]
        pub name: String,
        #[prost(string, repeated, tag = "2")]
        pub versions: Vec<String>,
        #[prost(string, tag = "3")]
        pub platform: String,
        #[prost(message, repeated, tag = "4")]
        pub inputs: Vec<model_metadata_response::TensorMetadata>,
        #[prost(message, repeated, tag = "5")]
        pub outputs: Vec<model_metadata_response::TensorMetadata>,
        #[prost(map = "string, string", tag = "6")]
        pub properties: HashMap<String, String>,
    }

    pub mod model_metadata_response {
        #[derive(Clone, PartialEq, ::prost::Message)]
        pub struct TensorMetadata {
            #[prost(string, tag = "1")]
            pub name: String,
            #[prost(string, tag = "2")]
            pub datatype: String,
            #[prost(int64, repeated, tag = "3")]
            pub shape: Vec<i64>,
        }
    }

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct ModelInferRequest {
        #[prost(string, tag = "1")]
        pub model_name: String,
        #[prost(string, tag = "2")]
        pub model_version: String,
        #[prost(string, tag = "3")]
        pub id: String,
        #[prost(map = "string, message", tag = "4")]
        pub parameters: HashMap<String, InferParameter>,
        #[prost(message, repeated, tag = "5")]
        pub inputs: Vec<model_infer_request::InferInputTensor>,
        #[prost(message, repeated, tag = "6")]
        pub outputs: Vec<model_infer_request::InferRequestedOutputTensor>,
        #[prost(bytes = "vec", repeated, tag = "7")]
        pub raw_input_contents: Vec<Vec<u8>>,
    }

    pub mod model_infer_request {
        use super::{HashMap, InferParameter, InferTensorContents};

        #[derive(Clone, PartialEq, ::prost::Message)]
        pub struct InferInputTensor {
            #[prost(string, tag = "1")]
            pub name: String,
            #[prost(string, tag = "2")]
            pub datatype: String,
            #[prost(int64, repeated, tag = "3")]
            pub shape: Vec<i64>,
            #[prost(map = "string, message", tag = "4")]
            pub parameters: HashMap<String, InferParameter>,
            #[prost(message, optional, tag = "5")]
            pub contents: Option<InferTensorContents>,
        }

        #[derive(Clone, PartialEq, ::prost::Message)]
        pub struct InferRequestedOutputTensor {
            #[prost(string, tag = "1")]
            pub name: String,
            #[prost(map = "string, message", tag = "2")]
            pub parameters: HashMap<String, InferParameter>,
        }
    }

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct ModelInferResponse {
        #[prost(string, tag = "1")]
        pub model_name: String,
        #[prost(string, tag = "2")]
        pub model_version: String,
        #[prost(string, tag = "3")]
        pub id: String,
        #[prost(map = "string, message", tag = "4")]
        pub parameters: HashMap<String, InferParameter>,
        #[prost(message, repeated, tag = "5")]
        pub outputs: Vec<model_infer_response::InferOutputTensor>,
        #[prost(bytes = "vec", repeated, tag = "6")]
        pub raw_output_contents: Vec<Vec<u8>>,
    }

    pub mod model_infer_response {
        use super::{HashMap, InferParameter, InferTensorContents};

        #[derive(Clone, PartialEq, ::prost::Message)]
        pub struct InferOutputTensor {
            #[prost(string, tag = "1")]
            pub name: String,
            #[prost(string, tag = "2")]
            pub datatype: String,
            #[prost(int64, repeated, tag = "3")]
            pub shape: Vec<i64>,
            #[prost(map = "string, message", tag = "4")]
            pub parameters: HashMap<String, InferParameter>,
            #[prost(message, optional, tag = "5")]
            pub contents: Option<InferTensorContents>,
        }
    }

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct InferParameter {
        #[prost(oneof = "infer_parameter::ParameterChoice", tags = "1, 2, 3, 4, 5")]
        pub parameter_choice: Option<infer_parameter::ParameterChoice>,
    }

    pub mod infer_parameter {
        #[derive(Clone, PartialEq, ::prost::Oneof)]
        pub enum ParameterChoice {
            #[prost(bool, tag = "1")]
            BoolParam(bool),
            #[prost(int64, tag = "2")]
            Int64Param(i64),
            #[prost(string, tag = "3")]
            StringParam(String),
            #[prost(double, tag = "4")]
            DoubleParam(f64),
            #[prost(uint64, tag = "5")]
            Uint64Param(u64),
        }
    }

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct InferTensorContents {
        #[prost(bool, repeated, tag = "1")]
        pub bool_contents: Vec<bool>,
        #[prost(int32, repeated, tag = "2")]
        pub int_contents: Vec<i32>,
        #[prost(int64, repeated, tag = "3")]
        pub int64_contents: Vec<i64>,
        #[prost(uint32, repeated, tag = "4")]
        pub uint_contents: Vec<u32>,
        #[prost(uint64, repeated, tag = "5")]
        pub uint64_contents: Vec<u64>,
        #[prost(float, repeated, tag = "6")]
        pub fp32_contents: Vec<f32>,
        #[prost(double, repeated, tag = "7")]
        pub fp64_contents: Vec<f64>,
        #[prost(bytes = "vec", repeated, tag = "8")]
        pub bytes_contents: Vec<Vec<u8>>,
    }

    pub mod grpc_inference_service_server {
        use super::*;

        #[tonic::async_trait]
        pub trait GrpcInferenceService: Send + Sync + 'static {
            async fn server_live(
                &self,
                request: tonic::Request<ServerLiveRequest>,
            ) -> Result<tonic::Response<ServerLiveResponse>, tonic::Status>;

            async fn server_ready(
                &self,
                request: tonic::Request<ServerReadyRequest>,
            ) -> Result<tonic::Response<ServerReadyResponse>, tonic::Status>;

            async fn model_ready(
                &self,
                request: tonic::Request<ModelReadyRequest>,
            ) -> Result<tonic::Response<ModelReadyResponse>, tonic::Status>;

            async fn server_metadata(
                &self,
                request: tonic::Request<ServerMetadataRequest>,
            ) -> Result<tonic::Response<ServerMetadataResponse>, tonic::Status>;

            async fn model_metadata(
                &self,
                request: tonic::Request<ModelMetadataRequest>,
            ) -> Result<tonic::Response<ModelMetadataResponse>, tonic::Status>;

            async fn model_infer(
                &self,
                request: tonic::Request<ModelInferRequest>,
            ) -> Result<tonic::Response<ModelInferResponse>, tonic::Status>;
        }

        #[derive(Debug)]
        pub struct GrpcInferenceServiceServer<T> {
            inner: Arc<T>,
            accept_compression_encodings: tonic::codec::EnabledCompressionEncodings,
            send_compression_encodings: tonic::codec::EnabledCompressionEncodings,
            max_decoding_message_size: Option<usize>,
            max_encoding_message_size: Option<usize>,
        }

        impl<T> GrpcInferenceServiceServer<T> {
            pub fn new(inner: T) -> Self {
                Self {
                    inner: Arc::new(inner),
                    accept_compression_encodings: Default::default(),
                    send_compression_encodings: Default::default(),
                    max_decoding_message_size: None,
                    max_encoding_message_size: None,
                }
            }
        }

        impl<T, B> tonic::codegen::Service<http::Request<B>> for GrpcInferenceServiceServer<T>
        where
            T: GrpcInferenceService,
            B: Body + Send + 'static,
            B::Error: Into<StdError> + Send + 'static,
        {
            type Response = http::Response<tonic::body::Body>;
            type Error = std::convert::Infallible;
            type Future = BoxFuture<Self::Response, Self::Error>;

            fn poll_ready(&mut self, _cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
                Poll::Ready(Ok(()))
            }

            fn call(&mut self, req: http::Request<B>) -> Self::Future {
                match req.uri().path() {
                    "/inference.GRPCInferenceService/ServerLive" => {
                        #[allow(non_camel_case_types)]
                        struct ServerLiveSvc<T: GrpcInferenceService>(pub Arc<T>);
                        impl<T: GrpcInferenceService> tonic::server::UnaryService<ServerLiveRequest> for ServerLiveSvc<T> {
                            type Response = ServerLiveResponse;
                            type Future = BoxFuture<tonic::Response<Self::Response>, tonic::Status>;

                            fn call(
                                &mut self,
                                request: tonic::Request<ServerLiveRequest>,
                            ) -> Self::Future {
                                let inner = Arc::clone(&self.0);
                                Box::pin(async move {
                                    <T as GrpcInferenceService>::server_live(&inner, request).await
                                })
                            }
                        }

                        unary(
                            self.inner.clone(),
                            req,
                            self.accept_compression_encodings,
                            self.send_compression_encodings,
                            self.max_decoding_message_size,
                            self.max_encoding_message_size,
                            ServerLiveSvc,
                        )
                    }
                    "/inference.GRPCInferenceService/ServerReady" => {
                        #[allow(non_camel_case_types)]
                        struct ServerReadySvc<T: GrpcInferenceService>(pub Arc<T>);
                        impl<T: GrpcInferenceService>
                            tonic::server::UnaryService<ServerReadyRequest> for ServerReadySvc<T>
                        {
                            type Response = ServerReadyResponse;
                            type Future = BoxFuture<tonic::Response<Self::Response>, tonic::Status>;

                            fn call(
                                &mut self,
                                request: tonic::Request<ServerReadyRequest>,
                            ) -> Self::Future {
                                let inner = Arc::clone(&self.0);
                                Box::pin(async move {
                                    <T as GrpcInferenceService>::server_ready(&inner, request).await
                                })
                            }
                        }

                        unary(
                            self.inner.clone(),
                            req,
                            self.accept_compression_encodings,
                            self.send_compression_encodings,
                            self.max_decoding_message_size,
                            self.max_encoding_message_size,
                            ServerReadySvc,
                        )
                    }
                    "/inference.GRPCInferenceService/ModelReady" => {
                        #[allow(non_camel_case_types)]
                        struct ModelReadySvc<T: GrpcInferenceService>(pub Arc<T>);
                        impl<T: GrpcInferenceService> tonic::server::UnaryService<ModelReadyRequest> for ModelReadySvc<T> {
                            type Response = ModelReadyResponse;
                            type Future = BoxFuture<tonic::Response<Self::Response>, tonic::Status>;

                            fn call(
                                &mut self,
                                request: tonic::Request<ModelReadyRequest>,
                            ) -> Self::Future {
                                let inner = Arc::clone(&self.0);
                                Box::pin(async move {
                                    <T as GrpcInferenceService>::model_ready(&inner, request).await
                                })
                            }
                        }

                        unary(
                            self.inner.clone(),
                            req,
                            self.accept_compression_encodings,
                            self.send_compression_encodings,
                            self.max_decoding_message_size,
                            self.max_encoding_message_size,
                            ModelReadySvc,
                        )
                    }
                    "/inference.GRPCInferenceService/ServerMetadata" => {
                        #[allow(non_camel_case_types)]
                        struct ServerMetadataSvc<T: GrpcInferenceService>(pub Arc<T>);
                        impl<T: GrpcInferenceService>
                            tonic::server::UnaryService<ServerMetadataRequest>
                            for ServerMetadataSvc<T>
                        {
                            type Response = ServerMetadataResponse;
                            type Future = BoxFuture<tonic::Response<Self::Response>, tonic::Status>;

                            fn call(
                                &mut self,
                                request: tonic::Request<ServerMetadataRequest>,
                            ) -> Self::Future {
                                let inner = Arc::clone(&self.0);
                                Box::pin(async move {
                                    <T as GrpcInferenceService>::server_metadata(&inner, request)
                                        .await
                                })
                            }
                        }

                        unary(
                            self.inner.clone(),
                            req,
                            self.accept_compression_encodings,
                            self.send_compression_encodings,
                            self.max_decoding_message_size,
                            self.max_encoding_message_size,
                            ServerMetadataSvc,
                        )
                    }
                    "/inference.GRPCInferenceService/ModelMetadata" => {
                        #[allow(non_camel_case_types)]
                        struct ModelMetadataSvc<T: GrpcInferenceService>(pub Arc<T>);
                        impl<T: GrpcInferenceService>
                            tonic::server::UnaryService<ModelMetadataRequest>
                            for ModelMetadataSvc<T>
                        {
                            type Response = ModelMetadataResponse;
                            type Future = BoxFuture<tonic::Response<Self::Response>, tonic::Status>;

                            fn call(
                                &mut self,
                                request: tonic::Request<ModelMetadataRequest>,
                            ) -> Self::Future {
                                let inner = Arc::clone(&self.0);
                                Box::pin(async move {
                                    <T as GrpcInferenceService>::model_metadata(&inner, request)
                                        .await
                                })
                            }
                        }

                        unary(
                            self.inner.clone(),
                            req,
                            self.accept_compression_encodings,
                            self.send_compression_encodings,
                            self.max_decoding_message_size,
                            self.max_encoding_message_size,
                            ModelMetadataSvc,
                        )
                    }
                    "/inference.GRPCInferenceService/ModelInfer" => {
                        #[allow(non_camel_case_types)]
                        struct ModelInferSvc<T: GrpcInferenceService>(pub Arc<T>);
                        impl<T: GrpcInferenceService> tonic::server::UnaryService<ModelInferRequest> for ModelInferSvc<T> {
                            type Response = ModelInferResponse;
                            type Future = BoxFuture<tonic::Response<Self::Response>, tonic::Status>;

                            fn call(
                                &mut self,
                                request: tonic::Request<ModelInferRequest>,
                            ) -> Self::Future {
                                let inner = Arc::clone(&self.0);
                                Box::pin(async move {
                                    <T as GrpcInferenceService>::model_infer(&inner, request).await
                                })
                            }
                        }

                        unary(
                            self.inner.clone(),
                            req,
                            self.accept_compression_encodings,
                            self.send_compression_encodings,
                            self.max_decoding_message_size,
                            self.max_encoding_message_size,
                            ModelInferSvc,
                        )
                    }
                    _ => Box::pin(async move {
                        let mut response = http::Response::new(tonic::body::Body::default());
                        let headers = response.headers_mut();
                        headers.insert(
                            tonic::Status::GRPC_STATUS,
                            (tonic::Code::Unimplemented as i32).into(),
                        );
                        headers.insert(
                            http::header::CONTENT_TYPE,
                            tonic::metadata::GRPC_CONTENT_TYPE,
                        );
                        Ok(response)
                    }),
                }
            }
        }

        impl<T> Clone for GrpcInferenceServiceServer<T> {
            fn clone(&self) -> Self {
                Self {
                    inner: self.inner.clone(),
                    accept_compression_encodings: self.accept_compression_encodings,
                    send_compression_encodings: self.send_compression_encodings,
                    max_decoding_message_size: self.max_decoding_message_size,
                    max_encoding_message_size: self.max_encoding_message_size,
                }
            }
        }

        pub const SERVICE_NAME: &str = "inference.GRPCInferenceService";

        impl<T> tonic::server::NamedService for GrpcInferenceServiceServer<T> {
            const NAME: &'static str = SERVICE_NAME;
        }

        fn unary<T, B, S, RQ, RS>(
            inner: Arc<T>,
            req: http::Request<B>,
            accept_compression_encodings: tonic::codec::EnabledCompressionEncodings,
            send_compression_encodings: tonic::codec::EnabledCompressionEncodings,
            max_decoding_message_size: Option<usize>,
            max_encoding_message_size: Option<usize>,
            service: impl FnOnce(Arc<T>) -> S + Send + 'static,
        ) -> BoxFuture<http::Response<tonic::body::Body>, std::convert::Infallible>
        where
            T: GrpcInferenceService,
            B: Body + Send + 'static,
            B::Error: Into<StdError> + Send + 'static,
            S: tonic::server::UnaryService<RQ, Response = RS> + Send + 'static,
            S::Future: Send + 'static,
            RQ: prost::Message + Default + Send + 'static,
            RS: prost::Message + Send + 'static,
        {
            Box::pin(async move {
                let method = service(inner);
                let codec = tonic_prost::ProstCodec::default();
                let mut grpc = tonic::server::Grpc::new(codec)
                    .apply_compression_config(
                        accept_compression_encodings,
                        send_compression_encodings,
                    )
                    .apply_max_message_size_config(
                        max_decoding_message_size,
                        max_encoding_message_size,
                    );
                Ok(grpc.unary(method, req).await)
            })
        }
    }
}

pub struct InferenceOipService {
    scheduler: Arc<InferenceEngine>,
    next_request_id: Arc<AtomicU64>,
}

impl InferenceOipService {
    pub fn new(scheduler: Arc<InferenceEngine>) -> Self {
        Self {
            scheduler,
            next_request_id: Arc::new(AtomicU64::new(1)),
        }
    }
}

#[tonic::async_trait]
impl proto::grpc_inference_service_server::GrpcInferenceService for InferenceOipService {
    async fn server_live(
        &self,
        _request: Request<proto::ServerLiveRequest>,
    ) -> Result<Response<proto::ServerLiveResponse>, Status> {
        Ok(Response::new(proto::ServerLiveResponse { live: true }))
    }

    async fn server_ready(
        &self,
        _request: Request<proto::ServerReadyRequest>,
    ) -> Result<Response<proto::ServerReadyResponse>, Status> {
        Ok(Response::new(proto::ServerReadyResponse { ready: true }))
    }

    async fn model_ready(
        &self,
        request: Request<proto::ModelReadyRequest>,
    ) -> Result<Response<proto::ModelReadyResponse>, Status> {
        let request = request.into_inner();
        let ready = lookup_model_schema(&self.scheduler, &request.name, &request.version).is_ok();
        Ok(Response::new(proto::ModelReadyResponse { ready }))
    }

    async fn server_metadata(
        &self,
        _request: Request<proto::ServerMetadataRequest>,
    ) -> Result<Response<proto::ServerMetadataResponse>, Status> {
        Ok(Response::new(proto::ServerMetadataResponse {
            name: "iskander".to_string(),
            version: env!("CARGO_PKG_VERSION").to_string(),
            extensions: vec![
                "server_live".to_string(),
                "server_ready".to_string(),
                "model_ready".to_string(),
                "model_metadata".to_string(),
                "model_infer".to_string(),
            ],
        }))
    }

    async fn model_metadata(
        &self,
        request: Request<proto::ModelMetadataRequest>,
    ) -> Result<Response<proto::ModelMetadataResponse>, Status> {
        let request = request.into_inner();
        let schema = lookup_model_schema(&self.scheduler, &request.name, &request.version)
            .map_err(status_from_error)?;
        Ok(Response::new(proto::ModelMetadataResponse {
            name: schema.model_name.clone(),
            versions: schema.version.iter().cloned().collect(),
            // The current benchmarked OIP path targets ONNX-backed serving only.
            platform: "iskander-onnx".to_string(),
            inputs: schema.inputs.iter().map(input_metadata).collect(),
            outputs: schema.outputs.iter().map(output_metadata).collect(),
            properties: HashMap::new(),
        }))
    }

    async fn model_infer(
        &self,
        request: Request<proto::ModelInferRequest>,
    ) -> Result<Response<proto::ModelInferResponse>, Status> {
        let request = request.into_inner();
        if !request.raw_input_contents.is_empty() {
            return Err(Status::invalid_argument(
                "raw_input_contents is not supported by iskander OIP endpoint",
            ));
        }
        let schema =
            lookup_model_schema(&self.scheduler, &request.model_name, &request.model_version)
                .map_err(status_from_error)?;
        let batch = record_batch_from_oip_request(&schema, &request).map_err(status_from_error)?;
        let request_id = if request.id.is_empty() {
            next_request_id(&self.next_request_id)
        } else {
            request.id.clone()
        };
        debug!(
            %request_id,
            model_name = %request.model_name,
            batch_rows = batch.num_rows(),
            batch_columns = batch.num_columns(),
            "handling OIP ModelInfer request"
        );
        let response = self
            .scheduler
            .infer(InferenceRequest {
                model_name: request.model_name.clone(),
                batch,
                request_id: Some(request_id.clone()),
                scheduler_wait_timeout_ms: None,
            })
            .await
            .map_err(status_from_error)?;
        let outputs = infer_response_tensors(&schema, &request, &response.batch)
            .map_err(status_from_error)?;
        Ok(Response::new(proto::ModelInferResponse {
            model_name: request.model_name,
            model_version: schema.version.unwrap_or_default(),
            id: response.request_id.unwrap_or(request_id),
            parameters: HashMap::new(),
            outputs,
            raw_output_contents: Vec::new(),
        }))
    }
}

fn input_metadata(spec: &ModelInputSpec) -> proto::model_metadata_response::TensorMetadata {
    proto::model_metadata_response::TensorMetadata {
        name: spec.name.clone(),
        datatype: dtype_name(spec.dtype).to_string(),
        shape: input_shape_for_metadata(&spec.shape),
    }
}

fn output_metadata(spec: &ModelOutputSpec) -> proto::model_metadata_response::TensorMetadata {
    proto::model_metadata_response::TensorMetadata {
        name: spec.name.clone(),
        datatype: dtype_name(spec.dtype).to_string(),
        shape: output_shape_for_metadata(&spec.shape),
    }
}

fn record_batch_from_oip_request(
    schema: &ModelSchema,
    request: &proto::ModelInferRequest,
) -> Result<RecordBatch, InferenceError> {
    let input_schema = Arc::new(schema.input_arrow_schema()?);
    let provided = request
        .inputs
        .iter()
        .map(|input| (input.name.as_str(), input))
        .collect::<HashMap<_, _>>();
    let mut rows = None;
    let mut columns = Vec::with_capacity(schema.inputs.len());

    for spec in &schema.inputs {
        let input = provided.get(spec.name.as_str()).copied().ok_or_else(|| {
            InferenceError::Schema(format!("missing required input tensor {}", spec.name))
        })?;
        let input_rows = rows_from_input_shape(spec, &input.shape)?;
        match rows {
            Some(existing) if existing != input_rows => {
                return Err(InferenceError::Schema(format!(
                    "input tensor {} has row count {}, expected {}",
                    spec.name, input_rows, existing
                )));
            }
            Some(_) => {}
            None => rows = Some(input_rows),
        }
        columns.push(input_tensor_to_array(spec, input, input_rows)?);
    }

    RecordBatch::try_new(input_schema, columns)
        .map_err(|err| InferenceError::Schema(format!("invalid OIP request batch: {err}")))
}

fn input_tensor_to_array(
    spec: &ModelInputSpec,
    input: &proto::model_infer_request::InferInputTensor,
    rows: usize,
) -> Result<ArrayRef, InferenceError> {
    let contents = input.contents.as_ref().ok_or_else(|| {
        InferenceError::Schema(format!(
            "input tensor {} is missing typed contents",
            input.name
        ))
    })?;
    match (spec.dtype, spec.shape.as_slice()) {
        (TensorDType::I64, []) => {
            require_datatype(input, "INT64")?;
            if contents.int64_contents.len() != rows {
                return Err(InferenceError::Schema(format!(
                    "input tensor {} has {} values, expected {}",
                    input.name,
                    contents.int64_contents.len(),
                    rows
                )));
            }
            Ok(Arc::new(Int64Array::from(contents.int64_contents.clone())) as ArrayRef)
        }
        (TensorDType::F32, []) => {
            require_datatype(input, "FP32")?;
            if contents.fp32_contents.len() != rows {
                return Err(InferenceError::Schema(format!(
                    "input tensor {} has {} values, expected {}",
                    input.name,
                    contents.fp32_contents.len(),
                    rows
                )));
            }
            Ok(Arc::new(Float32Array::from(contents.fp32_contents.clone())) as ArrayRef)
        }
        (TensorDType::F32, dims) => {
            require_datatype(input, "FP32")?;
            fixed_size_list_f32_array(&input.name, dims, rows, &contents.fp32_contents)
        }
        (TensorDType::I64, dims) => {
            require_datatype(input, "INT64")?;
            fixed_size_list_i64_array(&input.name, dims, rows, &contents.int64_contents)
        }
        _ => Err(InferenceError::UnsupportedBackend(format!(
            "OIP endpoint does not support input {} with dtype {:?} and shape {:?}",
            spec.name, spec.dtype, spec.shape
        ))),
    }
}

fn infer_response_tensors(
    schema: &ModelSchema,
    request: &proto::ModelInferRequest,
    batch: &RecordBatch,
) -> Result<Vec<proto::model_infer_response::InferOutputTensor>, InferenceError> {
    let requested = if request.outputs.is_empty() {
        schema
            .outputs
            .iter()
            .map(|output| output.name.clone())
            .collect::<Vec<_>>()
    } else {
        request
            .outputs
            .iter()
            .map(|output| output.name.clone())
            .collect::<Vec<_>>()
    };
    let outputs_by_name = schema
        .outputs
        .iter()
        .map(|output| (output.name.as_str(), output))
        .collect::<HashMap<_, _>>();

    requested
        .into_iter()
        .map(|name| {
            let spec = outputs_by_name.get(name.as_str()).copied().ok_or_else(|| {
                InferenceError::Schema(format!("requested unknown output tensor {name}"))
            })?;
            let column = batch.column_by_name(&name).ok_or_else(|| {
                InferenceError::Backend(format!("backend response is missing output column {name}"))
            })?;
            output_tensor_from_array(spec, column, batch.num_rows())
        })
        .collect()
}

fn output_tensor_from_array(
    spec: &ModelOutputSpec,
    array: &ArrayRef,
    rows: usize,
) -> Result<proto::model_infer_response::InferOutputTensor, InferenceError> {
    match (spec.dtype, spec.shape.as_slice()) {
        (TensorDType::F32, []) => {
            let values = array
                .as_any()
                .downcast_ref::<Float32Array>()
                .ok_or_else(|| {
                    InferenceError::Backend(format!(
                        "output {} expected Float32Array, got {:?}",
                        spec.name,
                        array.data_type()
                    ))
                })?;
            Ok(proto::model_infer_response::InferOutputTensor {
                name: spec.name.clone(),
                datatype: "FP32".to_string(),
                shape: vec![rows as i64, 1],
                parameters: HashMap::new(),
                contents: Some(proto::InferTensorContents {
                    fp32_contents: values.values().to_vec(),
                    ..Default::default()
                }),
            })
        }
        (TensorDType::F32, dims) => {
            let width = flattened_width(dims)?;
            let flattened_values =
                if let Some(values) = array.as_any().downcast_ref::<Float32Array>() {
                    if width != 1 {
                        return Err(InferenceError::Backend(format!(
                            "output {} expected fixed_size_list width {}, got Float32Array",
                            spec.name, width
                        )));
                    }
                    values.values().to_vec()
                } else {
                    let values = array
                        .as_any()
                        .downcast_ref::<FixedSizeListArray>()
                        .ok_or_else(|| {
                            InferenceError::Backend(format!(
                                "output {} expected FixedSizeListArray, got {:?}",
                                spec.name,
                                array.data_type()
                            ))
                        })?;
                    let scalar_values = values.values();
                    let floats = scalar_values
                        .as_any()
                        .downcast_ref::<Float32Array>()
                        .ok_or_else(|| {
                            InferenceError::Backend(format!(
                                "output {} expected fixed-size list of float32",
                                spec.name
                            ))
                        })?;
                    floats.values().to_vec()
                };
            Ok(proto::model_infer_response::InferOutputTensor {
                name: spec.name.clone(),
                datatype: "FP32".to_string(),
                shape: vec![rows as i64, width as i64],
                parameters: HashMap::new(),
                contents: Some(proto::InferTensorContents {
                    fp32_contents: flattened_values,
                    ..Default::default()
                }),
            })
        }
        _ => Err(InferenceError::UnsupportedBackend(format!(
            "OIP endpoint does not support output {} with dtype {:?} and shape {:?}",
            spec.name, spec.dtype, spec.shape
        ))),
    }
}

fn fixed_size_list_f32_array(
    name: &str,
    dims: &[i64],
    rows: usize,
    values: &[f32],
) -> Result<ArrayRef, InferenceError> {
    let width = flattened_width(dims)?;
    if values.len() != rows * width {
        return Err(InferenceError::Schema(format!(
            "input tensor {name} has {} values, expected {}",
            values.len(),
            rows * width
        )));
    }
    let values = Arc::new(Float32Array::from(values.to_vec())) as ArrayRef;
    let array = FixedSizeListArray::try_new(
        Arc::new(Field::new("item", DataType::Float32, false)),
        width as i32,
        values,
        None,
    )
    .map_err(|err| InferenceError::Schema(format!("invalid input tensor {name}: {err}")))?;
    Ok(Arc::new(array) as ArrayRef)
}

fn fixed_size_list_i64_array(
    name: &str,
    dims: &[i64],
    rows: usize,
    values: &[i64],
) -> Result<ArrayRef, InferenceError> {
    let width = flattened_width(dims)?;
    if values.len() != rows * width {
        return Err(InferenceError::Schema(format!(
            "input tensor {name} has {} values, expected {}",
            values.len(),
            rows * width
        )));
    }
    let values = Arc::new(Int64Array::from(values.to_vec())) as ArrayRef;
    let array = FixedSizeListArray::try_new(
        Arc::new(Field::new("item", DataType::Int64, false)),
        width as i32,
        values,
        None,
    )
    .map_err(|err| InferenceError::Schema(format!("invalid input tensor {name}: {err}")))?;
    Ok(Arc::new(array) as ArrayRef)
}

fn rows_from_input_shape(spec: &ModelInputSpec, shape: &[i64]) -> Result<usize, InferenceError> {
    match (spec.shape.is_empty(), shape) {
        (true, [rows]) => positive_dim("rows", *rows),
        (false, [rows, width]) if *width == flattened_width(&spec.shape)? as i64 => {
            positive_dim("rows", *rows)
        }
        _ => Err(InferenceError::Schema(format!(
            "input tensor {} has shape {:?}, expected {:?}",
            spec.name,
            shape,
            input_shape_for_metadata(&spec.shape)
        ))),
    }
}

fn positive_dim(label: &str, value: i64) -> Result<usize, InferenceError> {
    usize::try_from(value).map_err(|_| {
        InferenceError::Schema(format!(
            "{label} dimension must be non-negative, got {value}"
        ))
    })
}

fn flattened_width(shape: &[i64]) -> Result<usize, InferenceError> {
    shape.iter().try_fold(1_usize, |acc, dim| {
        let dim = usize::try_from(*dim).map_err(|_| {
            InferenceError::Schema(format!("tensor dimensions must be positive, got {dim}"))
        })?;
        if dim == 0 {
            return Err(InferenceError::Schema(
                "tensor dimensions must be positive, got 0".to_string(),
            ));
        }
        acc.checked_mul(dim).ok_or_else(|| {
            InferenceError::Schema("tensor shape product overflowed usize".to_string())
        })
    })
}

fn require_datatype(
    input: &proto::model_infer_request::InferInputTensor,
    expected: &str,
) -> Result<(), InferenceError> {
    if input.datatype == expected {
        Ok(())
    } else {
        Err(InferenceError::Schema(format!(
            "input tensor {} expected datatype {}, got {}",
            input.name, expected, input.datatype
        )))
    }
}

fn lookup_model_schema(
    scheduler: &InferenceEngine,
    model_name: &str,
    version: &str,
) -> Result<ModelSchema, InferenceError> {
    let schema = scheduler.model_schema(model_name)?;
    if version.is_empty() || schema.version.as_deref() == Some(version) {
        Ok(schema)
    } else {
        Err(InferenceError::ModelNotFound(format!(
            "{model_name} version {version}"
        )))
    }
}

fn input_shape_for_metadata(shape: &[i64]) -> Vec<i64> {
    if shape.is_empty() {
        vec![-1]
    } else {
        vec![-1, shape.iter().product()]
    }
}

fn output_shape_for_metadata(shape: &[i64]) -> Vec<i64> {
    if shape.is_empty() {
        vec![-1, 1]
    } else {
        vec![-1, shape.iter().product()]
    }
}

fn dtype_name(dtype: TensorDType) -> &'static str {
    match dtype {
        TensorDType::F32 => "FP32",
        TensorDType::F64 => "FP64",
        TensorDType::I32 => "INT32",
        TensorDType::I64 => "INT64",
        TensorDType::U8 => "UINT8",
        TensorDType::Bool => "BOOL",
        TensorDType::Utf8 => "BYTES",
    }
}

fn status_from_error(error: InferenceError) -> Status {
    match error {
        InferenceError::Schema(message) | InferenceError::Limit(message) => {
            Status::invalid_argument(message)
        }
        InferenceError::ModelNotFound(message) => Status::not_found(message),
        InferenceError::UnsupportedBackend(message) => Status::failed_precondition(message),
        InferenceError::Backend(message) | InferenceError::Internal(message) => {
            Status::internal(message)
        }
    }
}

fn next_request_id(counter: &AtomicU64) -> String {
    format!("oip-{}", counter.fetch_add(1, Ordering::Relaxed))
}
