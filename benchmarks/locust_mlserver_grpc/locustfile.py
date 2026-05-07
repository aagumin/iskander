from __future__ import annotations

from pathlib import Path
import logging
import sys
import time

import grpc
import grpc.experimental.gevent as grpc_gevent
from locust import User, constant, events, task
from mlserver.grpc import dataplane_pb2_grpc

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.locust_arrow_flight.reporting import (
    HighResolutionCollector,
    format_high_resolution_summary,
    write_summary_json,
)
from benchmarks.locust_mlserver_grpc.support import build_infer_request, load_config

grpc_gevent.init_gevent()

LOGGER = logging.getLogger("locust.main")
COLLECTORS: dict[tuple[str, str], HighResolutionCollector] = {}
TEST_START_TIME: float | None = None


@events.init_command_line_parser.add_listener
def add_iskander_arguments(parser) -> None:
    parser.add_argument(
        "--iskander-summary-json",
        type=str,
        env_var="ISKANDER_SUMMARY_JSON",
        default="",
        help="Write a high-resolution MLServer gRPC summary to the given JSON file.",
    )


@events.test_start.add_listener
def mark_test_start(environment, **_kwargs) -> None:
    global TEST_START_TIME
    TEST_START_TIME = time.perf_counter()
    COLLECTORS.clear()


@events.request.add_listener
def capture_high_resolution_metrics(
    request_type,
    name,
    context,
    exception,
    **_kwargs,
) -> None:
    if request_type != "mlserver-grpc" or context is None:
        return

    key = (request_type, name)
    collector = COLLECTORS.get(key)
    if collector is None:
        collector = HighResolutionCollector(request_type=request_type, name=name)
        COLLECTORS[key] = collector

    collector.add_sample(
        latency_us=int(context.get("latency_us", 0)),
        rows=int(context.get("rows", 0)),
        request_bytes=int(context.get("request_bytes", 0)),
        response_bytes=int(context.get("response_bytes", 0)),
        failed=exception is not None,
    )


@events.test_stop.add_listener
def print_high_resolution_summary(environment, **_kwargs) -> None:
    if TEST_START_TIME is None or not COLLECTORS:
        return

    duration_seconds = max(time.perf_counter() - TEST_START_TIME, 1e-9)
    summaries = [collector.build_summary(duration_seconds) for collector in COLLECTORS.values()]
    for summary in summaries:
        for line in format_high_resolution_summary(summary).splitlines():
            LOGGER.info(line)

    output_path = environment.parsed_options.iskander_summary_json
    if output_path:
        write_summary_json(output_path, summaries)
        LOGGER.info("Wrote Iskander high-resolution summary to %s", output_path)


class MlserverGrpcClient:
    def __init__(self, host: str, request_event) -> None:
        self._host = host
        self._request_event = request_event
        self._channel = grpc.insecure_channel(host)
        self._stub = dataplane_pb2_grpc.GRPCInferenceServiceStub(self._channel)

    def infer(self, request, request_name: str) -> None:
        response = None
        exception = None
        start_time = time.time()
        start_perf_counter_ns = time.perf_counter_ns()
        request_bytes = request.ByteSize()

        try:
            response = self._stub.ModelInfer(request)
            return response
        except Exception as exc:
            exception = exc
            raise
        finally:
            elapsed_ns = time.perf_counter_ns() - start_perf_counter_ns
            response_length = response.ByteSize() if response is not None else 0
            rows = request.inputs[0].shape[0] if request.inputs else 0
            self._request_event.fire(
                request_type="mlserver-grpc",
                name=request_name,
                start_time=start_time,
                response_time=elapsed_ns / 1_000_000,
                response_length=response_length,
                response=response,
                context={
                    "endpoint": self._host,
                    "model_name": request.model_name,
                    "rows": rows,
                    "request_bytes": request_bytes,
                    "response_bytes": response_length,
                    "latency_us": elapsed_ns // 1_000,
                },
                exception=exception,
            )


class MlserverGrpcUser(User):
    abstract = False
    wait_time = constant(0)
    host = load_config().endpoint

    def on_start(self) -> None:
        config = load_config()
        endpoint = self.environment.host or config.endpoint
        self.request = build_infer_request(config.__class__(
            endpoint=endpoint,
            model_name=config.model_name,
            batch_size=config.batch_size,
        ))
        self.client = MlserverGrpcClient(endpoint, self.environment.events.request)
        self.request_name = f"model_infer:{self.request.model_name}:rows={self.request.inputs[0].shape[0]}"

    @task
    def infer(self) -> None:
        self.client.infer(self.request, self.request_name)

