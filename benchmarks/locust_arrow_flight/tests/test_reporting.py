from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from benchmarks.locust_arrow_flight.reporting import (  # noqa: E402
    HighResolutionSummary,
    format_high_resolution_summary,
    write_summary_json,
)


def test_high_resolution_summary_reports_microsecond_percentiles_and_throughput() -> None:
    summary = HighResolutionSummary(
        request_type="arrow-flight",
        name="do_exchange:test",
        total_requests=4,
        failed_requests=1,
        total_rows=512,
        total_request_bytes=4096,
        total_response_bytes=8192,
        duration_seconds=2.0,
        latency_us=[120, 180, 250, 2_500],
    )

    report = summary.to_dict()

    assert report["latency_us"]["p50"] == 180
    assert report["latency_us"]["p95"] == 2500
    assert report["latency_us"]["p99"] == 2500
    assert report["rows_per_sec"] == 256.0
    assert report["request_mib_per_sec"] == 0.001953
    assert report["response_mib_per_sec"] == 0.003906


def test_format_high_resolution_summary_contains_expected_lines() -> None:
    summary = HighResolutionSummary(
        request_type="arrow-flight",
        name="do_exchange:test",
        total_requests=3,
        failed_requests=0,
        total_rows=384,
        total_request_bytes=3 * 1024 * 1024,
        total_response_bytes=6 * 1024 * 1024,
        duration_seconds=3.0,
        latency_us=[110, 140, 900],
    )

    text = format_high_resolution_summary(summary)

    assert "High-resolution Arrow Flight summary" in text
    assert "Requests: 3 total, 0 failed" in text
    assert "Latency (us): min=110 p50=140 p95=900 p99=900 p99.9=900 max=900 avg=383.33" in text
    assert "Throughput: 1.00 req/s, 128.00 rows/s" in text
    assert "Bandwidth: request=1.000000 MiB/s, response=2.000000 MiB/s" in text


def test_write_summary_json_creates_parent_directory(tmp_path: Path) -> None:
    summary = HighResolutionSummary(
        request_type="arrow-flight",
        name="do_exchange:test",
        total_requests=1,
        failed_requests=0,
        total_rows=128,
        total_request_bytes=1024,
        total_response_bytes=2048,
        duration_seconds=1.0,
        latency_us=[250],
    )

    output_path = tmp_path / "nested" / "summary.json"
    write_summary_json(output_path, [summary])

    text = output_path.read_text(encoding="utf-8")
    assert '"request_type": "arrow-flight"' in text
    assert '"p50": 250' in text
