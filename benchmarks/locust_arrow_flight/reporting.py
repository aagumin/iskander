from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from threading import Lock


def _percentile(sorted_values: list[int], percent: float) -> int:
    if not sorted_values:
        return 0

    rank = max(1, int((len(sorted_values) * percent) + 0.999999999))
    return sorted_values[min(rank - 1, len(sorted_values) - 1)]


@dataclass(frozen=True)
class HighResolutionSummary:
    request_type: str
    name: str
    total_requests: int
    failed_requests: int
    total_rows: int
    total_request_bytes: int
    total_response_bytes: int
    duration_seconds: float
    latency_us: list[int]

    def to_dict(self) -> dict[str, object]:
        sorted_values = sorted(self.latency_us)
        count = len(sorted_values)
        avg_latency_us = round(sum(sorted_values) / count, 2) if count else 0.0
        duration = self.duration_seconds if self.duration_seconds > 0 else 1e-9
        request_mib_per_sec = round(self.total_request_bytes / duration / (1024 * 1024), 6)
        response_mib_per_sec = round(self.total_response_bytes / duration / (1024 * 1024), 6)

        return {
            "request_type": self.request_type,
            "name": self.name,
            "total_requests": self.total_requests,
            "failed_requests": self.failed_requests,
            "duration_seconds": round(self.duration_seconds, 6),
            "latency_us": {
                "min": sorted_values[0] if count else 0,
                "p50": _percentile(sorted_values, 0.50),
                "p95": _percentile(sorted_values, 0.95),
                "p99": _percentile(sorted_values, 0.99),
                "p999": _percentile(sorted_values, 0.999),
                "max": sorted_values[-1] if count else 0,
                "avg": avg_latency_us,
            },
            "rows_per_sec": round(self.total_rows / duration, 2),
            "req_per_sec": round(self.total_requests / duration, 2),
            "request_mib_per_sec": request_mib_per_sec,
            "response_mib_per_sec": response_mib_per_sec,
            "totals": {
                "rows": self.total_rows,
                "request_bytes": self.total_request_bytes,
                "response_bytes": self.total_response_bytes,
            },
        }


def format_high_resolution_summary(summary: HighResolutionSummary) -> str:
    report = summary.to_dict()
    latency = report["latency_us"]
    return "\n".join(
        [
            "High-resolution Arrow Flight summary",
            f"Request: {summary.request_type} {summary.name}",
            f"Requests: {summary.total_requests} total, {summary.failed_requests} failed, duration={summary.duration_seconds:.3f}s",
            (
                "Latency (us): "
                f"min={latency['min']} p50={latency['p50']} p95={latency['p95']} "
                f"p99={latency['p99']} p99.9={latency['p999']} max={latency['max']} avg={latency['avg']:.2f}"
            ),
            f"Throughput: {report['req_per_sec']:.2f} req/s, {report['rows_per_sec']:.2f} rows/s",
            (
                "Bandwidth: "
                f"request={report['request_mib_per_sec']:.6f} MiB/s, "
                f"response={report['response_mib_per_sec']:.6f} MiB/s"
            ),
        ]
    )


@dataclass
class HighResolutionCollector:
    request_type: str
    name: str
    _latency_us: list[int] = field(default_factory=list)
    _total_rows: int = 0
    _total_request_bytes: int = 0
    _total_response_bytes: int = 0
    _failed_requests: int = 0
    _lock: Lock = field(default_factory=Lock)

    def add_sample(
        self,
        *,
        latency_us: int,
        rows: int,
        request_bytes: int,
        response_bytes: int,
        failed: bool,
    ) -> None:
        with self._lock:
            self._latency_us.append(latency_us)
            self._total_rows += rows
            self._total_request_bytes += request_bytes
            self._total_response_bytes += response_bytes
            if failed:
                self._failed_requests += 1

    def build_summary(self, duration_seconds: float) -> HighResolutionSummary:
        with self._lock:
            latency_us = list(self._latency_us)
            total_rows = self._total_rows
            total_request_bytes = self._total_request_bytes
            total_response_bytes = self._total_response_bytes
            failed_requests = self._failed_requests

        return HighResolutionSummary(
            request_type=self.request_type,
            name=self.name,
            total_requests=len(latency_us),
            failed_requests=failed_requests,
            total_rows=total_rows,
            total_request_bytes=total_request_bytes,
            total_response_bytes=total_response_bytes,
            duration_seconds=duration_seconds,
            latency_us=latency_us,
        )


def write_summary_json(path: str | Path, summaries: list[HighResolutionSummary]) -> None:
    data = [summary.to_dict() for summary in summaries]
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
