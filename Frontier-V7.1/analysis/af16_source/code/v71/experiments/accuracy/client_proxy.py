"""Output-token timings at the simulator boundary, with no HTTP/SSE latency.

Can also be run directly on a single archived run (stdlib only). The CSV adapter
is for Frontier's request_metrics.csv in milliseconds, not benchmark client CSVs.
"""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean


def _number(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) and value >= 0 else None


def _proxy(e2e=None, ttft=None, tpot=None, source="unavailable"):
    return {
        "boundary": "sim_arrival_to_engine_output_no_http_or_sse",
        "source": source,
        "e2e_ms": e2e,
        "ttft_ms": ttft,
        "tpot_ms": tpot,
    }


def from_completion(record):
    """Read the first emitted token, never the similarly named second token."""
    arrival = _number(record.get("arrived_at_ms"))
    first = _number(record.get("first_decode_token_completed_at_ms"))
    end = _number(record.get("completed_at_ms"))
    n = _number(record.get("num_decode_tokens"))
    if arrival is None or end is None or end < arrival:
        return _proxy()
    e2e = end - arrival
    # Restarts and multi-round sessions can reset the first-token timestamp.
    if (
        record.get("num_restarts", 0) != 0
        or record.get("thinking_depth", 1) != 1
        or not n
        or not n.is_integer()
        or not first
        or not arrival <= first <= end
    ):
        return _proxy(e2e)
    return _proxy(
        e2e,
        first - arrival,
        (end - first) / (n - 1) if n > 1 else None,
        "first_decode_token_completed_at_ms",
    )


def from_legacy_csv(row):
    """Reconstruct only when Frontier's positive single-round TPOT is available."""
    e2e = _number(row.get("request_e2e_time"))
    n = _number(row.get("request_num_decode_tokens"))
    tpot = _number(row.get("tpot"))
    if (
        e2e is None
        or not n
        or not n.is_integer()
        or _number(row.get("request_num_restarts")) != 0
        or _number(row.get("request_thinking_round_count")) != 0
    ):
        return _proxy(e2e)
    if n == 1:
        return _proxy(e2e, e2e, None, "csv_single_output_completion")
    if not tpot:
        return _proxy(e2e)
    ttft = e2e - (n - 1) * tpot
    if not 0 <= ttft <= e2e:
        return _proxy(e2e)
    return _proxy(e2e, ttft, tpot, "csv_reconstructed_from_e2e_and_tpot")


def iter_requests(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        if path.suffix.lower() == ".csv":
            for row in csv.DictReader(stream):
                yield {"request_id": row["Request Id"], **from_legacy_csv(row)}
        elif path.suffix.lower() == ".jsonl":
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("event_type") == "request_completion":
                    yield {"request_id": row["request_id"], **from_completion(row)}
        else:
            raise ValueError(
                "Expected metrics_ground_truth.jsonl or request_metrics.csv"
            )


def summarize(rows):
    """Request-weighted mean and linearly interpolated P95, excluding nulls."""
    result = {"requests": len(rows)}
    for field in ("ttft_ms", "tpot_ms", "e2e_ms"):
        data = sorted(row[field] for row in rows if row[field] is not None)
        rank = 0.95 * (len(data) - 1)
        left = math.floor(rank)
        p95 = None
        if data:
            p95 = data[left] + (data[math.ceil(rank)] - data[left]) * (rank - left)
        result[field] = {
            "valid": len(data),
            "mean": mean(data) if data else None,
            "p95": p95,
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--per-request", action="store_true")
    args = parser.parse_args()
    rows = list(iter_requests(args.path))
    if not rows:
        parser.error("No completed requests in input")
    result = {
        "boundary": rows[0]["boundary"],
        "sources": sorted({row["source"] for row in rows}),
        **summarize(rows),
    }
    if args.per_request:
        result["per_request"] = rows
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
