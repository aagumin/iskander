use std::time::Duration;

use arrow_array::RecordBatch;
use arrow_flight::{
    decode::{DecodedPayload, FlightDataDecoder},
    error::FlightError,
    flight_service_client::FlightServiceClient,
    FlightData,
};
use futures::{StreamExt, TryStreamExt};
use iskander_server::oip::proto;
use prost::Message;
use tonic::{
    client::Grpc,
    codegen::http,
    transport::{Channel, Endpoint},
    Request,
};
use tonic_prost::ProstCodec;

use crate::{
    cli::Transport,
    payloads::{build_oip_request, encode_flight_request},
    runner::TransportCallResult,
};

#[derive(Debug, thiserror::Error)]
pub enum ClientError {
    #[error("transport endpoint is invalid: {0}")]
    InvalidEndpoint(String),
    #[error("gRPC transport failed: {0}")]
    Transport(#[from] tonic::transport::Error),
    #[error("gRPC status failed: {0}")]
    Status(#[from] tonic::Status),
    #[error("Flight protocol failed: {0}")]
    Flight(#[from] FlightError),
}

pub enum TransportClient {
    Flight(FlightBenchmarkClient),
    Oip(OipBenchmarkClient),
}

impl TransportClient {
    pub async fn connect(
        transport: Transport,
        endpoint: &str,
        model_name: &str,
        batch: &RecordBatch,
        request_timeout_ms: u64,
    ) -> Result<Self, ClientError> {
        match transport {
            Transport::Flight => Ok(Self::Flight(
                FlightBenchmarkClient::connect(
                    endpoint,
                    model_name,
                    batch.clone(),
                    request_timeout_ms,
                )
                .await?,
            )),
            Transport::Oip => Ok(Self::Oip(
                OipBenchmarkClient::connect(
                    endpoint,
                    model_name.to_string(),
                    batch.num_rows(),
                    request_timeout_ms,
                )
                .await?,
            )),
        }
    }

    pub async fn send(&mut self, request_id: u64) -> Result<TransportCallResult, ClientError> {
        match self {
            Self::Flight(client) => client.send().await,
            Self::Oip(client) => client.send(request_id).await,
        }
    }
}

pub struct FlightBenchmarkClient {
    client: FlightServiceClient<Channel>,
    request_messages: Vec<FlightData>,
    request_bytes: usize,
    request_timeout: Duration,
}

impl FlightBenchmarkClient {
    async fn connect(
        endpoint: &str,
        model_name: &str,
        batch: RecordBatch,
        request_timeout_ms: u64,
    ) -> Result<Self, ClientError> {
        let channel = build_channel(endpoint)?.connect().await?;
        let request_messages = encode_flight_request(model_name, batch).await?;
        let request_bytes = request_messages.iter().map(Message::encoded_len).sum();

        Ok(Self {
            client: FlightServiceClient::new(channel),
            request_messages,
            request_bytes,
            request_timeout: Duration::from_millis(request_timeout_ms),
        })
    }

    async fn send(&mut self) -> Result<TransportCallResult, ClientError> {
        let outbound = futures::stream::iter(self.request_messages.clone().into_iter());
        let mut request = Request::new(outbound);
        request.set_timeout(self.request_timeout);

        let response = self.client.do_exchange(request).await?.into_inner();
        let messages: Vec<FlightData> = response.try_collect().await?;
        let response_bytes = messages.iter().map(Message::encoded_len).sum::<usize>();
        let rows = decode_flight_rows(messages).await?;

        Ok(TransportCallResult {
            rows,
            request_bytes: self.request_bytes,
            response_bytes,
        })
    }
}

pub struct OipBenchmarkClient {
    grpc: Grpc<Channel>,
    model_name: String,
    batch_size: usize,
    request_timeout: Duration,
}

impl OipBenchmarkClient {
    async fn connect(
        endpoint: &str,
        model_name: String,
        batch_size: usize,
        request_timeout_ms: u64,
    ) -> Result<Self, ClientError> {
        let channel = build_channel(endpoint)?.connect().await?;
        Ok(Self {
            grpc: Grpc::new(channel),
            model_name,
            batch_size,
            request_timeout: Duration::from_millis(request_timeout_ms),
        })
    }

    async fn send(&mut self, request_id: u64) -> Result<TransportCallResult, ClientError> {
        let request_body = build_oip_request(
            &self.model_name,
            self.batch_size,
            format!("bench-{request_id}"),
        );
        let request_bytes = request_body.encoded_len();
        let mut request = Request::new(request_body);
        request.set_timeout(self.request_timeout);

        let path =
            http::uri::PathAndQuery::from_static("/inference.GRPCInferenceService/ModelInfer");
        self.grpc.ready().await?;
        let response: proto::ModelInferResponse = self
            .grpc
            .unary(request, path, ProstCodec::default())
            .await?
            .into_inner();
        let response_bytes = response.encoded_len();
        let rows = response_row_count(&response);

        Ok(TransportCallResult {
            rows,
            request_bytes,
            response_bytes,
        })
    }
}

fn build_channel(endpoint: &str) -> Result<Endpoint, ClientError> {
    Endpoint::from_shared(endpoint.to_string())
        .map_err(|err| ClientError::InvalidEndpoint(err.to_string()))
}

async fn decode_flight_rows(messages: Vec<FlightData>) -> Result<usize, ClientError> {
    let mut decoder = FlightDataDecoder::new(futures::stream::iter(
        messages.into_iter().map(Ok::<_, FlightError>),
    ));
    let mut rows = 0usize;
    while let Some(item) = decoder.next().await {
        match item?.payload {
            DecodedPayload::RecordBatch(batch) => rows += batch.num_rows(),
            DecodedPayload::Schema(_) | DecodedPayload::None => {}
        }
    }
    Ok(rows)
}

fn response_row_count(response: &proto::ModelInferResponse) -> usize {
    response
        .outputs
        .first()
        .and_then(|output| output.shape.first().copied())
        .unwrap_or_default()
        .max(0) as usize
}

pub fn request_label(transport: Transport, model_name: &str, batch_size: usize) -> String {
    match transport {
        Transport::Flight => format!("do_exchange:{model_name}:rows={batch_size}"),
        Transport::Oip => format!("model_infer:{model_name}:rows={batch_size}"),
    }
}

pub fn request_type_label(transport: Transport) -> &'static str {
    match transport {
        Transport::Flight => "arrow-flight",
        Transport::Oip => "iskander-oip-grpc",
    }
}

pub fn default_sut_identity(transport: Transport) -> (&'static str, &'static str) {
    match transport {
        Transport::Flight => ("iskander-flight", "Iskander Flight"),
        Transport::Oip => ("iskander-oip", "Iskander OIP"),
    }
}
