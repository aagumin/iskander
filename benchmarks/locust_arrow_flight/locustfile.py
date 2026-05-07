from __future__ import annotations

from pathlib import Path
import logging
import sys
import time

from locust import User, constant, events, task
import pyarrow as pa
import pyarrow.flight as flight

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.locust_arrow_flight.reporting import (
    HighResolutionCollector,
    format_high_resolution_summary,
    write_summary_json,
)
from benchmarks.locust_arrow_flight.support import ScenarioConfig, build_record_batch, load_config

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
        help="Write a high-resolution Arrow Flight summary to the given JSON file.",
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
    if request_type != "arrow-flight" or context is None:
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


class ArrowFlightClient:
    def __init__(self, config: ScenarioConfig, request_event) -> None:
        self._config = config
        self._client = flight.FlightClient(config.endpoint)
        self._request_event = request_event

    def infer(self, batch: pa.RecordBatch, request_name: str) -> pa.Table:
        response = None
        exception = None
        start_time = time.time()
        start_perf_counter_ns = time.perf_counter_ns()
        request_bytes = batch.nbytes
        response_length = 0

        try:
            descriptor = flight.FlightDescriptor.for_path(self._config.model_name)
            writer, reader = self._client.do_exchange(descriptor)
            writer.begin(batch.schema)
            writer.write_batch(batch)
            writer.done_writing()
            response = reader.read_all()
            response_length = response.nbytes
            return response
        except Exception as exc:
            exception = exc
            raise
        finally:
            elapsed_ns = time.perf_counter_ns() - start_perf_counter_ns
            self._request_event.fire(
                request_type="arrow-flight",
                name=request_name,
                start_time=start_time,
                response_time=elapsed_ns / 1_000_000,
                response_length=response_length,
                response=response,
                context={
                    "endpoint": self._config.endpoint,
                    "model_name": self._config.model_name,
                    "scenario": self._config.scenario,
                    "batch_size": batch.num_rows,
                    "rows": batch.num_rows,
                    "request_bytes": request_bytes,
                    "response_bytes": response_length,
                    "latency_us": elapsed_ns // 1_000,
                },
                exception=exception,
            )


class ArrowFlightUser(User):
    abstract = False
    wait_time = constant(0)
    host = load_config().endpoint

    def on_start(self) -> None:
        base_config = load_config()
        endpoint = self.environment.host or base_config.endpoint
        self.config = ScenarioConfig(
            endpoint=endpoint,
            model_name=base_config.model_name,
            scenario=base_config.scenario,
            batch_size=base_config.batch_size,
        )
        self.client = ArrowFlightClient(self.config, self.environment.events.request)
        self.batch = build_record_batch(self.config)
        self.request_name = (
            f"do_exchange:{self.config.model_name}:{self.config.scenario}:rows={self.batch.num_rows}"
        )

    @task
    def infer(self) -> None:
        self.client.infer(self.batch, request_name=self.request_name)
