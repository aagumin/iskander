# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = []
# ///

import argparse
import json
from pathlib import Path


FIELDS = ["request_rps", "item_throughput_per_s", "mean_ms", "p50_ms", "p95_ms", "p99_ms"]


def load(path: str) -> dict:
    return json.loads(Path(path).read_text())


def ratio(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def paired_comparisons(rows: list[dict]) -> list[dict]:
    by_case = {}
    for row in rows:
        key = (row["batch_size"], row["concurrency"])
        by_case.setdefault(key, {})[row["target"]] = row

    comparisons = []
    for (batch_size, concurrency), targets in sorted(by_case.items()):
        arrow = targets.get("arrow-flight")
        if not arrow:
            continue
        arrow_summary = arrow["summary"]
        for target, row in sorted(targets.items()):
            if target == "arrow-flight":
                continue
            summary = row["summary"]
            comparisons.append(
                {
                    "batch_size": batch_size,
                    "concurrency": concurrency,
                    "target": target,
                    "rps_vs_arrow": ratio(
                        summary["request_rps"],
                        arrow_summary["request_rps"],
                    ),
                    "mean_latency_vs_arrow": ratio(
                        arrow_summary["mean_ms"],
                        summary["mean_ms"],
                    ),
                    "p95_latency_vs_arrow": ratio(
                        arrow_summary["p95_ms"],
                        summary["p95_ms"],
                    ),
                }
            )
    return comparisons


def print_results(rows: list[dict]) -> None:
    print("| target | batch | conc | " + " | ".join(FIELDS) + " |")
    print("| --- | ---: | ---: | " + " | ".join(["---:"] * len(FIELDS)) + " |")
    for row in rows:
        summary = row["summary"]
        values = " | ".join(f"{summary[field]:.3f}" for field in FIELDS)
        print(f"| {row['target']} | {row['batch_size']} | {row['concurrency']} | {values} |")

    comparisons = paired_comparisons(rows)
    if comparisons:
        print()
        print("| batch | conc | target | target rps / arrow | arrow mean / target mean | arrow p95 / target p95 |")
        print("| ---: | ---: | --- | ---: | ---: | ---: |")
        for row in comparisons:
            print(
                f"| {row['batch_size']} | {row['concurrency']} | {row['target']} | "
                f"{row['rps_vs_arrow']:.3f} | "
                f"{row['mean_latency_vs_arrow']:.3f} | "
                f"{row['p95_latency_vs_arrow']:.3f} |"
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("results", nargs="+")
    args = parser.parse_args()
    rows = [load(path) for path in args.results]
    print_results(rows)


if __name__ == "__main__":
    main()
