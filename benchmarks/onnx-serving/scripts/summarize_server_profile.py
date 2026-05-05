# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = []
# ///

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, int(round((pct / 100.0) * (len(ordered) - 1))))
    return float(ordered[index])


def read_events(path: Path) -> list[dict[str, Any]]:
    events = []
    for line_no, line in enumerate(path.read_text().splitlines(), start=1):
        if line.strip():
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError as error:
                print(
                    f"warning: skipping malformed JSONL line {line_no}: {error}",
                    file=sys.stderr,
                )
    return events


def summarize(path: Path) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for event in read_events(path):
        if event.get("event") == "inference":
            groups[str(event.get("model_name", ""))].append(event)

    rows = []
    for model_name, events in sorted(groups.items()):
        validations = [duration_ms(event, "validation") for event in events]
        inferences = [duration_ms(event, "inference") for event in events]
        rows.append(
            {
                "model_name": model_name,
                "events": len(events),
                "rows": sum(int(event.get("batch_rows", 0)) for event in events),
                "validation_p50_ms": percentile(validations, 50),
                "validation_p95_ms": percentile(validations, 95),
                "inference_p50_ms": percentile(inferences, 50),
                "inference_p95_ms": percentile(inferences, 95),
            }
        )
    return rows


def duration_ms(event: dict[str, Any], phase: str) -> float:
    us_key = f"{phase}_duration_us"
    if us_key in event:
        return float(event[us_key]) / 1000.0
    return float(event.get(f"{phase}_duration_ms", 0.0))


def print_summary(rows: list[dict[str, Any]]) -> None:
    print(
        "| model | events | rows | validation p50 ms | validation p95 ms | "
        "inference p50 ms | inference p95 ms |"
    )
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in rows:
        print(
            f"| {row['model_name']} | "
            f"{row['events']} | "
            f"{row['rows']} | "
            f"{row['validation_p50_ms']:.3f} | "
            f"{row['validation_p95_ms']:.3f} | "
            f"{row['inference_p50_ms']:.3f} | "
            f"{row['inference_p95_ms']:.3f} |"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("profile_jsonl", type=Path)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    rows = summarize(args.profile_jsonl)
    if args.json:
        print(json.dumps(rows, indent=2))
    else:
        print_summary(rows)


if __name__ == "__main__":
    main()
