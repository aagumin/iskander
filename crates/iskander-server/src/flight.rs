use std::{
    pin::Pin,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, Mutex,
    },
};

use arrow_array::RecordBatch;
use arrow_flight::{
    decode::{DecodedPayload, FlightDataDecoder},
    encode::FlightDataEncoderBuilder,
    error::FlightError,
    flight_service_server::FlightService,
    Action, ActionType, Criteria, Empty, FlightData, FlightDescriptor, FlightInfo,
    HandshakeRequest, HandshakeResponse, PollInfo, PutResult, SchemaAsIpc, SchemaResult, Ticket,
};
use arrow_ipc::writer::IpcWriteOptions;
use futures::{Stream, StreamExt, TryStreamExt};
use iskander_core::{InferenceEngine, InferenceError, InferenceRequest};
use tokio_stream::wrappers::ReceiverStream;
use tonic::{Request, Response, Status, Streaming};
use tracing::{debug, warn};

type FlightResult<T> = Result<Response<T>, Status>;
type BoxFlightStream<T> = Pin<Box<dyn Stream<Item = Result<T, Status>> + Send + 'static>>;

pub struct InferenceFlightService {
    scheduler: Arc<InferenceEngine>,
    next_request_id: Arc<AtomicU64>,
}

impl InferenceFlightService {
    pub fn new(scheduler: Arc<InferenceEngine>) -> Self {
        Self {
            scheduler,
            next_request_id: Arc::new(AtomicU64::new(1)),
        }
    }
}

#[tonic::async_trait]
impl FlightService for InferenceFlightService {
    type HandshakeStream = BoxFlightStream<HandshakeResponse>;
    type ListFlightsStream = BoxFlightStream<FlightInfo>;
    type DoGetStream = BoxFlightStream<FlightData>;
    type DoPutStream = BoxFlightStream<PutResult>;
    type DoExchangeStream = BoxFlightStream<FlightData>;
    type DoActionStream = BoxFlightStream<arrow_flight::Result>;
    type ListActionsStream = BoxFlightStream<ActionType>;

    async fn handshake(
        &self,
        _request: Request<Streaming<HandshakeRequest>>,
    ) -> FlightResult<Self::HandshakeStream> {
        Err(Status::unimplemented("handshake is not implemented"))
    }

    async fn list_flights(
        &self,
        _request: Request<Criteria>,
    ) -> FlightResult<Self::ListFlightsStream> {
        Ok(Response::new(Box::pin(tokio_stream::empty())))
    }

    async fn get_flight_info(
        &self,
        _request: Request<FlightDescriptor>,
    ) -> FlightResult<FlightInfo> {
        Err(Status::unimplemented("get_flight_info is not implemented"))
    }

    async fn poll_flight_info(
        &self,
        _request: Request<FlightDescriptor>,
    ) -> FlightResult<PollInfo> {
        Err(Status::unimplemented("poll_flight_info is not implemented"))
    }

    async fn get_schema(&self, _request: Request<FlightDescriptor>) -> FlightResult<SchemaResult> {
        let descriptor = _request.into_inner();
        debug!(path = ?descriptor.path, "handling Flight get_schema request");
        let schema = arrow_schema_for_descriptor(&self.scheduler, &descriptor)?;
        let options = IpcWriteOptions::default();
        let response = SchemaResult::try_from(SchemaAsIpc::new(&schema, &options))
            .map_err(|err| Status::internal(err.to_string()))?;
        Ok(Response::new(response))
    }

    async fn do_get(&self, _request: Request<Ticket>) -> FlightResult<Self::DoGetStream> {
        Err(Status::unimplemented("do_get is not implemented"))
    }

    async fn do_put(
        &self,
        _request: Request<Streaming<FlightData>>,
    ) -> FlightResult<Self::DoPutStream> {
        Err(Status::unimplemented("do_put is not implemented"))
    }

    async fn do_exchange(
        &self,
        request: Request<Streaming<FlightData>>,
    ) -> FlightResult<Self::DoExchangeStream> {
        debug!("opening Flight DoExchange stream");
        Ok(Response::new(Box::pin(exchange_response_stream(
            request.into_inner(),
            Arc::clone(&self.scheduler),
            Arc::clone(&self.next_request_id),
        ))))
    }

    async fn do_action(&self, _request: Request<Action>) -> FlightResult<Self::DoActionStream> {
        Err(Status::unimplemented("do_action is not implemented"))
    }

    async fn list_actions(
        &self,
        _request: Request<Empty>,
    ) -> FlightResult<Self::ListActionsStream> {
        Ok(Response::new(Box::pin(tokio_stream::empty())))
    }
}

pub fn exchange_response_stream<S>(
    input: S,
    scheduler: Arc<InferenceEngine>,
    request_counter: Arc<AtomicU64>,
) -> impl Stream<Item = Result<FlightData, Status>> + Send + 'static
where
    S: Stream<Item = Result<FlightData, Status>> + Send + 'static,
{
    let (tx, rx) = tokio::sync::mpsc::channel(8);
    let model_name = Arc::new(Mutex::new(None));
    let decoder = FlightDataDecoder::new(strip_descriptor_only_messages(input, &model_name));

    tokio::spawn(async move {
        process_exchange(decoder, scheduler, tx, model_name, request_counter).await;
    });

    FlightDataEncoderBuilder::new()
        .build(ReceiverStream::new(rx))
        .map_err(Status::from)
}

async fn process_exchange(
    mut decoder: FlightDataDecoder,
    scheduler: Arc<InferenceEngine>,
    tx: tokio::sync::mpsc::Sender<Result<RecordBatch, FlightError>>,
    model_name: Arc<Mutex<Option<String>>>,
    request_counter: Arc<AtomicU64>,
) {
    while let Some(item) = decoder.next().await {
        let decoded = match item {
            Ok(decoded) => decoded,
            Err(error) => {
                warn!(%error, "Flight decoder returned error");
                let _ = tx.send(Err(error)).await;
                return;
            }
        };

        if let Some(decoded_model_name) = decoded
            .inner
            .flight_descriptor
            .as_ref()
            .and_then(model_name_from_descriptor)
        {
            if let Err(status) = set_or_check_model_name(&model_name, decoded_model_name) {
                warn!(%status, "Flight stream provided invalid model descriptor");
                let _ = tx.send(Err(FlightError::from(status))).await;
                return;
            }
        }

        let batch = match decoded.payload {
            DecodedPayload::RecordBatch(batch) => batch,
            DecodedPayload::Schema(_) | DecodedPayload::None => continue,
        };

        let model_name = match current_model_name(&model_name) {
            Ok(Some(model_name)) => model_name,
            Ok(None) => {
                warn!("Flight stream is missing model descriptor");
                let _ = tx
                    .send(Err(FlightError::from(Status::invalid_argument(
                        "FlightDescriptor path must include model name",
                    ))))
                    .await;
                return;
            }
            Err(status) => {
                warn!(%status, "failed to read current Flight model descriptor");
                let _ = tx.send(Err(FlightError::from(status))).await;
                return;
            }
        };
        let request_id = next_request_id(&request_counter);
        debug!(
            %request_id,
            %model_name,
            batch_rows = batch.num_rows(),
            batch_columns = batch.num_columns(),
            "decoded Flight RecordBatch"
        );

        let response = match scheduler
            .infer(InferenceRequest {
                model_name,
                batch,
                request_id: Some(request_id.clone()),
                scheduler_wait_timeout_ms: None,
            })
            .await
        {
            Ok(response) => response,
            Err(error) => {
                warn!(
                    %request_id,
                    %error,
                    "Flight inference request failed"
                );
                let _ = tx
                    .send(Err(FlightError::from(status_from_error(error))))
                    .await;
                return;
            }
        };
        debug!(
            %request_id,
            response_rows = response.batch.num_rows(),
            response_columns = response.batch.num_columns(),
            "sending Flight response batch"
        );

        if tx.send(Ok(response.batch)).await.is_err() {
            debug!(%request_id, "Flight response stream receiver dropped");
            return;
        }
    }
    debug!("Flight DoExchange stream completed");
}

fn strip_descriptor_only_messages<S>(
    input: S,
    model_name: &Arc<Mutex<Option<String>>>,
) -> impl Stream<Item = Result<FlightData, FlightError>> + Send + 'static
where
    S: Stream<Item = Result<FlightData, Status>> + Send + 'static,
{
    let model_name = Arc::clone(model_name);
    futures::stream::unfold(
        (Box::pin(input), model_name),
        |(mut input, model_name)| async move {
            loop {
                let item = input.next().await?;
                let flight_data = match item {
                    Ok(flight_data) => flight_data,
                    Err(error) => {
                        return Some((Err(FlightError::from(error)), (input, model_name)))
                    }
                };

                if let Some(name) = flight_data
                    .flight_descriptor
                    .as_ref()
                    .and_then(model_name_from_descriptor)
                {
                    if let Err(status) = set_or_check_model_name(&model_name, name) {
                        warn!(%status, "Flight stream provided invalid descriptor-only message");
                        return Some((Err(FlightError::from(status)), (input, model_name)));
                    }
                }

                if is_descriptor_only_message(&flight_data) {
                    continue;
                }

                return Some((Ok(flight_data), (input, model_name)));
            }
        },
    )
}

fn is_descriptor_only_message(flight_data: &FlightData) -> bool {
    flight_data.flight_descriptor.is_some()
        && flight_data.data_header.is_empty()
        && flight_data.data_body.is_empty()
        && flight_data.app_metadata.is_empty()
}

fn set_or_check_model_name(
    model_name: &Mutex<Option<String>>,
    value: String,
) -> Result<(), Status> {
    let mut guard = model_name
        .lock()
        .map_err(|_| Status::internal("model name lock is poisoned"))?;
    match guard.as_ref() {
        Some(existing) if existing != &value => Err(Status::invalid_argument(format!(
            "model descriptor changed within DoExchange stream: {existing} -> {value}"
        ))),
        Some(_) => Ok(()),
        None => {
            *guard = Some(value);
            Ok(())
        }
    }
}

fn current_model_name(model_name: &Mutex<Option<String>>) -> Result<Option<String>, Status> {
    Ok(model_name
        .lock()
        .map_err(|_| Status::internal("model name lock is poisoned"))?
        .clone())
}

fn arrow_schema_for_descriptor(
    scheduler: &InferenceEngine,
    descriptor: &FlightDescriptor,
) -> Result<arrow_schema::Schema, Status> {
    let model_name = model_name_from_descriptor(descriptor)
        .ok_or_else(|| Status::invalid_argument("FlightDescriptor path must include model name"))?;
    let model_schema = scheduler
        .model_schema(&model_name)
        .map_err(status_from_error)?;

    match descriptor.path.get(1).map(String::as_str) {
        Some("input") | Some("inputs") => {
            model_schema.input_arrow_schema().map_err(status_from_error)
        }
        Some("output") | Some("outputs") | None => model_schema
            .output_arrow_schema()
            .map_err(status_from_error),
        Some(other) => Err(Status::invalid_argument(format!(
            "schema selector must be input or output, got {other}"
        ))),
    }
}

fn model_name_from_descriptor(descriptor: &FlightDescriptor) -> Option<String> {
    descriptor.path.first().cloned()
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
    format!("flight-{}", counter.fetch_add(1, Ordering::Relaxed))
}
