"""Compare a new experiment output with the published reference CSV files."""

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import median


REFERENCE = Path(__file__).resolve().parent / "reference"
ROUND_TABLES = {
    "pd": ("pd_rounds.csv", "route_pd_rounds.csv", ("run_id",)),
    "pair": ("pair_rounds.csv", "matched_rounds.csv", ("run_id",)),
    "ffn": ("ffn.csv", "h200_measured_vs_hpp2_predicted.csv", ("global_tokens",)),
    "sweep": ("pcie_rounds.csv", "pcie_rounds.csv", ("run_id", "arm", "hpp2_pcie_GB_s")),
}
GROUP_TABLES = {
    "pd": ("pd_grouped.csv", "pd_strict_grouped.csv"),
    "pair": ("pair_grouped.csv", "grouped.csv"),
}


def read_rows(path, key):
    rows = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            index = tuple(
                str(float(row[field])) if field == "hpp2_pcie_GB_s" and row[field] else row[field]
                for field in key
            )
            if index in rows:
                raise ValueError(f"{path.name}: duplicate key {index}")
            rows[index] = row
    if not rows:
        raise ValueError(f"{path.name} contains no result rows")
    return rows


def matches(actual, expected):
    try:
        left, right = float(actual), float(expected)
    except (TypeError, ValueError):
        return actual == expected
    return math.isfinite(left) and math.isfinite(right) and math.isclose(left, right, rel_tol=1e-6, abs_tol=1e-6)


def compare(name, expected, actual, partial=False):
    unknown = set(actual) - set(expected)
    missing = set(expected) - set(actual)
    if unknown or (missing and not partial):
        raise ValueError(f"{name}: unexpected keys {sorted(unknown)}, missing keys {sorted(missing)}")
    for key, row in actual.items():
        for field, value in expected[key].items():
            if field not in row or not matches(row[field], value):
                raise ValueError(f"{name} {key} {field}: got {row.get(field)!r}, expected {value!r}")
    print(f"{name}: matched {len(actual)}/{len(expected)} reference rows")


def partial_groups(experiment, selected, full_groups):
    """Aggregate reference rounds for exactly the runs present in a partial replay."""
    batches = defaultdict(list)
    for row in selected:
        batch = row["batch"] if experiment == "pd" else row["batch_requests"]
        batches[batch].append(row)
    groups = {}
    for batch, rows in batches.items():
        group = dict(full_groups[(batch,)])
        if experiment == "pd":
            measured = median(float(row["measured_tps"]) for row in rows)
            predicted = median(float(row["matched_route_tps"]) for row in rows)
            group.update(completed_rounds=len(rows), measured_output_tps_median=measured,
                         strict_default_rf_measured_route_output_tps_median=predicted,
                         absolute_relative_error_pct=100 * abs(predicted / measured - 1))
        else:
            group["matched_rounds"] = len(rows)
            for field in ("different_prefill_routes", "different_decode_attn_routes"):
                group[field] = sum(int(row[field]) for row in rows)
            for metric in ("output_tps", "ttft_p50_ms", "tpot_p50_ms_per_token", "e2e_p50_ms"):
                h200, hpp2 = f"h200_{metric}", f"hpp2_{metric}"
                for field in (h200, hpp2):
                    group[field] = median(float(row[field]) for row in rows)
                group[f"hpp2_vs_h200_{metric}_pct"] = 100 * (group[hpp2] / group[h200] - 1)
        groups[(batch,)] = group
    return groups


def verify(experiment, output, partial=False):
    if experiment == "sweep" and partial:
        raise ValueError("The PCIe sweep requires all four rates and the H200 control.")
    ref, result, key = ROUND_TABLES[experiment]
    expected = read_rows(REFERENCE / ref, key)
    actual = read_rows(output / result, key)
    compare(result, expected, actual, partial)
    if experiment == "sweep":
        summary = "pcie_sweep.csv"
        rates = ("run_id", "hpp2_pcie_GB_s")
        compare(summary, read_rows(REFERENCE / summary, rates), read_rows(output / summary, rates))
    if experiment in GROUP_TABLES:
        ref, result = GROUP_TABLES[experiment]
        groups = read_rows(REFERENCE / ref, ("batch_requests",))
        if partial:
            groups = partial_groups(experiment, [expected[k] for k in actual], groups)
        compare(result, groups, read_rows(output / result, ("batch_requests",)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=ROUND_TABLES)
    parser.add_argument("--output", type=Path, required=True, help="Directory produced by the experiment")
    parser.add_argument("--partial", action="store_true", help="Verify only the rounds or loads in this run")
    args = parser.parse_args()
    try:
        verify(args.experiment, args.output, args.partial)
    except (OSError, KeyError, ValueError) as exc:
        parser.exit(1, f"Verification failed: {exc}\n")
