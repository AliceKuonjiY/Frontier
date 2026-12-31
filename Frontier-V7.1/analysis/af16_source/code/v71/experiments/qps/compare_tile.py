"""Compare archived SOL and Tile Poisson trials on identical input clocks."""
import argparse
from bisect import bisect_left
import json
import math
from pathlib import Path

from experiments.heterogeneous.study import write_csv
from frontier.performance.hpp2_collective import CollectiveConfig
from frontier.performance.hpp2_tile import TileConfig, tile_metadata
from frontier.performance.kv_policy import DEFAULT_KV, KVPolicy, Service
from . import online


METRICS = ("tps", "tps_user", "ttft_ms")
PAIRS = (("tile", "sol"), ("tile", "h200"), ("sol", "h200"))


def _settings(base, candidate):
    """Require the same current calibration, KV policy, layout grid and window."""
    rates, seeds = base["qps"], base["seeds"]
    for values, floor in ((rates, 1), (seeds, 0)):
        if (not values or any(type(x) is not int or x < floor for x in values)
                or len(values) != len(set(values))):
            raise ValueError("Expected unique positive QPS and nonnegative seeds")
    kv = DEFAULT_KV
    if "kv_policy" in base:
        policy = dict(base["kv_policy"])
        services = tuple(Service(**s) for s in policy.pop("services"))
        kv = KVPolicy(**policy, services=services)
    if base != online.parameters(rates, seeds, kv):
        raise ValueError("Baseline must use the default SOL and matching calibration")
    options = dict(candidate["hpp2_tile"])
    tile = TileConfig(collective=CollectiveConfig(**options.pop("collective")), **options)
    if candidate != online.parameters(rates, seeds, kv, tile):
        raise ValueError("Tile parameters differ from the paired experiment or current model")
    return rates, seeds, tile


def _check_trials(old, new):
    if old.keys() != new.keys():
        raise ValueError("Different trial keys in SOL and Tile runs")
    # Rebuild each clock once, so even matching but mislabelled traces fail.
    clocks = {}
    h200 = 0
    start = 1000 * online.WARMUP
    end = start + 1000 * online.WINDOW
    for key, left in old.items():
        right = new[key]
        qps, seed = key[-2:]
        if (qps, seed) not in clocks:
            times = online.poisson_times(qps, seed, end + 1000 * online.GUARD)
            count = bisect_left(times, end) - bisect_left(times, start)
            clocks[qps, seed] = online.digest(times), len(times), count, count / online.WINDOW
        for row in (left, right):
            trace = row["trace_sha256"], row["trace_size"], row["arrivals"], row["actual_qps"]
            if trace != clocks[qps, seed]:
                raise ValueError(f"Poisson trace mismatch at {key}")
            if any(isinstance(v, float) and not math.isfinite(v) for v in row.values()):
                raise ValueError(f"Non-finite trial metric at {key}")
        if key[0] == "h200":
            # The Tile experiment adds a fingerprint. Older SOL runs may also
            # predate c_mean. Check every original field, without rounding.
            for field, value in left.items():
                if field not in right or right[field] != value:
                    raise ValueError(f"H200 control mismatch at {key}, field {field}")
            h200 += 1
    return dict(paired_trials=len(old), h200_trials_checked=h200,
                hpp2_trials_checked=len(old) - h200, trace_count=len(clocks))


def _point(sol, tile, h200):
    row = {k: sol[k] for k in ("p", "a", "f", "qps")}
    points = dict(h200=h200, sol=sol, tile=tile)
    for name, point in points.items():
        for k in ("eligible", "passed_seeds", *METRICS):
            row[f"{name}_{k}"] = point[k]
    for name, reference in PAIRS:
        x, y = points[name], points[reference]
        eligible = x["eligible"] and y["eligible"]
        for k in METRICS:
            row[f"{name}_vs_{reference}_{k}_pct"] = 100 * (x[k]/y[k] - 1) if eligible and y[k] else None
    return row


def _peak(rows, group):
    eligible = [r for r in rows if r["group"] == group and r["eligible"]]
    if not eligible:
        return None
    peak = online.peak(eligible)
    return {k: peak[k] for k in ("p", "a", "f", "qps", *METRICS, "passed_seeds")}


def compare(baseline, tile_dir):
    """Return matched fixed-load points and independent, screened peak summaries."""
    base, candidate = (json.loads((folder / "parameters.json").read_bytes())
                       for folder in (baseline, tile_dir))
    rates, seeds, tile = _settings(base, candidate)
    old, new = (online.read_cache(folder / "runs.jsonl") for folder in (baseline, tile_dir))
    summary = _check_trials(old, new)
    sol_views = online.scored_views(online.aggregate(list(old.values()), rates, seeds))
    tile_views = online.scored_views(online.aggregate(list(new.values()), rates, seeds, tile=tile))
    lookup = {tuple(r[k] for k in online.KEY[:-1]): r for r in tile_views[""]}
    rows = []
    changes = []
    for point in sol_views[""]:
        if point["group"] != "hpp2":
            continue
        key = tuple(point[k] for k in ("p", "a", "f", "qps"))
        match = lookup["hpp2", *key]
        rows.append(_point(point, match, lookup["h200", *key]))
        if point["eligible"] != match["eligible"]:
            changes.append({k: rows[-1][k] for k in ("p", "a", "f", "qps", "sol_eligible",
                            "tile_eligible", "sol_passed_seeds", "tile_passed_seeds")})
    peaks = {
        name or "all": dict(h200=_peak(sol_views[name], "h200"),
                            sol=_peak(sol_views[name], "hpp2"), tile=_peak(view, "hpp2"))
        for name, view in tile_views.items()
    }
    summary.update(qps=rates, seeds=seeds, hpp2_points=len(rows), eligibility_changes=changes,
                   eligible_pairs={f"{a}_vs_{b}": sum(r[a+"_eligible"] and r[b+"_eligible"] for r in rows)
                                   for a, b in PAIRS},
                   percent_change="100 * (first / reference - 1), only for jointly eligible points",
                   peaks=peaks, tile_model=tile_metadata(tile))
    return rows, summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True, help="Default SOL Poisson directory")
    parser.add_argument("--tile", type=Path, required=True, help="Paired Tile Poisson directory")
    parser.add_argument("--output", type=Path, required=True, help="New comparison directory")
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error(f"Choose a new output directory, already exists: {args.output}")
    try:
        rows, summary = compare(args.baseline, args.tile)
        payload = json.dumps(summary, indent=2, allow_nan=False) + "\n"
        args.output.mkdir(parents=True)
        write_csv(args.output / "comparison.csv", rows)
        (args.output / "summary.json").write_text(payload, encoding="utf-8")
    except (KeyError, TypeError, OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"{summary['paired_trials']} paired trials, {len(rows)} mixed points, "
          f"{len(summary['eligibility_changes'])} eligibility changes. {args.output}")


if __name__ == "__main__":
    main()
