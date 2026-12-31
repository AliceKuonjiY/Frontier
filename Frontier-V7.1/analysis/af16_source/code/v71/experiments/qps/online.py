"""Open-loop, fixed-window AF16 experiment. Each group sees the same Poisson clock."""
import argparse
from array import array
from bisect import bisect_left
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from functools import lru_cache
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import random
from statistics import fmean, median
import sys
from time import perf_counter

from experiments.heterogeneous import ideal, study
from experiments.heterogeneous.model import ROOT, GROUPS, SPLITS, BANDWIDTH, HOP_US
from frontier.engine.deployment import MAX_ACTIVE
from frontier.engine.engine import Engine, OUTPUT, PROMPT, BUDGET
from frontier.performance.hpp2_placement import apc_budget
from frontier.performance.hpp2_sol import DEFAULT_SOL
from frontier.performance.hpp2_tile import add_tile_options, parse_tile, tile_metadata
from frontier.performance.sol_options import sol_metadata
from frontier.performance.kv_policy import DEFAULT_KV, add_kv_options, parse_kv

RATES = (25, 50, 75, 100, 125, 150, *range(160, 271, 10), 275, 280, 290, 300,
         325, 350, 375, 400, 410, 420, 430)
SEEDS = (42, 43, 44, 45, 46)
WARMUP, WINDOW, GUARD = 5, 30, 2
LAYOUTS = tuple((g, *s) for g in GROUPS for s in (SPLITS if g == "h200" else ideal.HPP2_SPLITS))
KEY = ("group", "p", "a", "f", "qps", "seed")


def poisson_times(qps, seed, horizon_ms):
    """Start with an exponential wait, with no forced arrival at t=0."""
    if (type(qps) is not int or qps <= 0 or type(seed) is not int or seed < 0
            or not math.isfinite(horizon_ms) or horizon_ms <= 0):
        raise ValueError("Invalid Poisson parameters")
    rng = random.Random(seed)
    t = 0.0
    times = []
    while True:
        t += rng.expovariate(1.0)
        ms = t * 1000 / qps
        if ms >= horizon_ms:
            return times
        times.append(ms)


def digest(times):
    a = array("d", times)
    if sys.byteorder != "little":
        a.byteswap()
    return sha256(a.tobytes()).hexdigest()


def percentile(sorted_values, p):
    k = (len(sorted_values) - 1) * p
    i = int(k)
    return sorted_values[i] + (k-i) * (sorted_values[math.ceil(k)] - sorted_values[i])


def mean_concurrency(requests, start, end):
    """Integral of the number of outstanding requests over [start, end), divided by time.

    Intersect each arrival-to-client-completion interval with the window.
    This includes queues and pre-window arrivals still live at the start.
    """
    if not 0 <= start < end:
        raise ValueError("Invalid measurement window")
    total_ms = math.fsum(max(0.0, min(end, r["end_ms"]) - max(start, r["arrival_ms"]))
                         for r in requests)
    return total_ms / (end-start)


def window_metrics(requests, start, end):
    """All output events in [start,end), plus full latencies for arrivals in that window."""
    if not 0 <= start < end:
        raise ValueError("Invalid measurement window")
    cohort = [r for r in requests if start <= r["arrival_ms"] < end]
    if not cohort:
        raise ValueError("Empty latency cohort, increase the window or QPS")
    bounds = [start, start+(end-start)/3, end-(end-start)/3, end]
    wip = [sum(r["arrival_ms"] < b <= r["end_ms"] for r in requests) for b in bounds]
    completed = sum(start <= r["end_ms"] < end for r in requests)
    if wip[-1] - wip[0] != len(cohort) - completed:
        raise RuntimeError("Inconsistent request accounting")
    tokens = sum(bisect_left(ts, end)-bisect_left(ts, start)
                 for ts in (r["tokens_ms"] for r in requests))
    seconds = (end-start) / 1000
    metrics = dict(arrivals=len(cohort), completions=completed, actual_qps=len(cohort)/seconds,
                   tokens=tokens, tps=tokens/seconds, output_ratio=tokens/(OUTPUT*len(cohort)),
                   wip_start=wip[0], wip_1=wip[1], wip_2=wip[2], wip_end=wip[-1],
                   growth=wip[-1]-wip[0], growth_ratio=(wip[-1]-wip[0])/len(cohort))
    for name in ("ttft", "tpot", "e2e"):
        values = sorted(r[name] for r in cohort)
        metrics[name+"_ms"] = fmean(values)
        metrics[name+"_p95_ms"] = percentile(values, .95)
        metrics[name+"_p99_ms"] = percentile(values, .99)
    for i in range(3):
        values = [r["ttft"] for r in cohort if bounds[i] <= r["arrival_ms"] < bounds[i+1]]
        metrics[f"ttft_part{i+1}_ms"] = fmean(values) if values else None
    metrics["tps_user"] = 1000 / metrics["tpot_ms"]
    metrics["c_mean"] = mean_concurrency(requests, start, end)
    return metrics


@lru_cache(maxsize=32)
def _tile_id(tile):
    """Keep the model identity with each cached trial, including paired controls."""
    if tile is None:
        return None
    raw = json.dumps(tile_metadata(tile), sort_keys=True, allow_nan=False)
    return sha256(raw.encode("utf-8")).hexdigest()


def _check_tile(row, tile):
    if row.get("hpp2_tile_sha256") != _tile_id(tile):
        raise ValueError("Trial does not match the selected HPP2 timing model")


def simulate(key, kv=DEFAULT_KV, tile=None):
    g, p, a, f, rate, seed = key
    start = WARMUP*1000
    end = start + WINDOW*1000
    times = poisson_times(rate, seed, end+GUARD*1000)
    engine = Engine.for_af16(g, p, a, f, bandwidth=BANDWIDTH, hop_us=HOP_US, kv=kv,
                             tile=tile if g == "hpp2" else None)
    inputs = [(t, i % engine.layout.p, i % engine.layout.d) for i, t in enumerate(times)]
    result = engine.run_arrival_trace(inputs)
    if result["batch"] != len(times) or result["totals"]["decode_tokens"] != len(times)*OUTPUT:
        raise RuntimeError("Incomplete replay")
    m = window_metrics(result["requests"], start, end)
    if tile is not None:
        m["hpp2_tile_sha256"] = _tile_id(tile)
    return dict(zip(KEY, key), trace_sha256=digest(times), trace_size=len(times), **m)


def parameters(rates, seeds, kv=DEFAULT_KV, tile=None):
    profiles = sorted((ROOT / "data/profiles").glob("*.json"))
    timing = tile_metadata(tile) if tile is not None else sol_metadata(DEFAULT_SOL)
    if tile is not None:
        # Each TP2 Attention replica can hold a full batch while another
        # replica uses the shared TP16 pool. Check the largest layout up front.
        slots = max(a // 2 for g, _, a, _ in LAYOUTS if g == "hpp2") * MAX_ACTIVE
        apc_budget(slots, apes_per_apc=tile.workers, reserve_kib=tile.reserve_kib)
    settings = dict(qps=list(rates), seeds=list(seeds), warmup_s=WARMUP, window_s=WINDOW,
                guard_s=GUARD, prompt=PROMPT, output=OUTPUT, layouts=list(map(list, LAYOUTS)),
                profiles={p.name: sha256(p.read_bytes()).hexdigest() for p in profiles},
                bandwidth_GBps=BANDWIDTH, hop_us=HOP_US, **timing)
    if kv != DEFAULT_KV:
        # All AF16 layouts have the same P and A TP. Resolve before starting workers.
        settings["kv_policy"] = kv.metadata()
        settings["kv_timing"] = Engine.for_af16("h200", 4, 4, 8, kv=kv).performance.kv_report()
    return settings


def read_cache(path):
    text = path.read_text(encoding="utf-8")
    if text and not text.endswith("\n"):
        raise ValueError(f"Incomplete final record in {path}. Save the complete lines in a new run directory.")
    rows = {}
    for line in text.splitlines():
        r = json.loads(line)
        key = tuple(r[k] for k in KEY)
        if key in rows:
            raise ValueError(f"Duplicate trial {key}")
        rows[key] = r
    return rows


def run_trials(dest, rates, seeds, workers, resume=False, *, kv=DEFAULT_KV, tile=None):
    """Keep a line per finished trial so an interrupted long sweep can resume."""
    path = dest / "runs.jsonl"
    settings = parameters(rates, seeds, kv, tile)
    config = dest / "parameters.json"
    rows = {}
    if resume:
        if json.loads(config.read_bytes()) != settings:
            raise ValueError("Resume requires the same settings")
        rows = read_cache(path)
        for row in rows.values():
            _check_tile(row, tile)
        if any("c_mean" not in r for r in rows.values()):
            raise ValueError("旧版缓存没有逐请求在途时间，需在新目录重新运行以获得 C。")
    else:
        dest.mkdir(parents=True)
        config.write_text(json.dumps(settings, indent=2), encoding="utf-8")
    keys = [(*layout, rate, seed) for rate in rates for seed in seeds for layout in LAYOUTS]
    if not set(rows) <= set(keys):
        raise ValueError("Unexpected trial in cache")
    t0 = perf_counter()
    print(dest, len(keys), "trials,", workers, "workers", flush=True)
    with path.open("a" if resume else "x", encoding="utf-8") as out, ProcessPoolExecutor(workers) as pool:
        tasks = {pool.submit(simulate, key, kv, tile): key for key in keys if key not in rows}
        for future in as_completed(tasks):
            row = future.result()
            rows[tasks[future]] = row
            print(json.dumps(row, allow_nan=False), file=out, flush=True)
            if len(rows) % 24 == 0 or len(rows) == len(keys):
                print(f"{len(rows)}/{len(keys)} trials, {perf_counter()-t0:.1f} s", flush=True)
    ordered = [rows[key] for key in keys]
    study.write_csv(dest / "runs.csv", ordered)
    return ordered


@lru_cache(maxsize=64)
def capacity_bound(group, p, a, f, tile=None):
    """Optimistic upper bound in requests/s, ignoring contention and KV blocking."""
    e = Engine.for_af16(group, p, a, f, tile=tile if group == "hpp2" else None)
    prefill = max(1000 * n / e.cycle("2", n, e.performance.forward("p", 2, n*PROMPT, 0))
                  for n in range(1, BUDGET // PROMPT + 1))
    decode = max(1000 * n / (OUTPUT * e.cycle("2", n, cost["total_ms"]))
                 for n, cost in e.costs.items())
    ffn = max(1000 * n / (OUTPUT * cost["ffn_device_ms"]) for n, cost in e.costs.items())
    return min(prefill * e.layout.p, decode * e.layout.d, ffn * len(e.slots))


def passes(r):
    """Empirical finite-window screen, not a latency SLA or proof of stability."""
    persistent = (r["wip_start"] < r["wip_1"] < r["wip_2"] < r["wip_end"]
                  and all(r[k] is not None for k in ("ttft_part1_ms", "ttft_part2_ms", "ttft_part3_ms"))
                  and r["ttft_part1_ms"] < r["ttft_part2_ms"] < r["ttft_part3_ms"])
    return (r["growth_ratio"] <= .02 and r["output_ratio"] >= .98
            and not (persistent and r["growth_ratio"] > .005))


def aggregate(rows, rates, seeds, *, tile=None, bound_fn=capacity_bound, window_s=WINDOW):
    """Check pairing before summarizing metrics across independent seeds."""
    lookup, traces = {}, {}
    if any("c_mean" in r for r in rows) and not all(
            "c_mean" in r and math.isfinite(r["c_mean"]) and r["c_mean"] >= 0 for r in rows):
        raise ValueError("Invalid or incomplete concurrency measurements")
    for r in rows:
        _check_tile(r, tile)
        key = tuple(r[k] for k in KEY)
        if key in lookup:
            raise ValueError(f"Duplicate trial {key}")
        lookup[key] = r
        trace = (r["trace_sha256"], r["trace_size"], r["arrivals"])
        if traces.setdefault(key[-2:], trace) != trace:
            raise ValueError(f"Unequal Poisson input at {key}")
        if (r["completions"]+r["growth"] != r["arrivals"]
                or r["wip_end"]-r["wip_start"] != r["growth"]
                or not math.isclose(r["tps"] * window_s, r["tokens"])
                or not math.isclose(r["tps_user"] * r["tpot_ms"], 1000)):
            raise ValueError(f"Window accounting mismatch at {key}")
    expected = {(*layout, q, seed) for layout in LAYOUTS for q in rates for seed in seeds}
    if set(lookup) != expected:
        raise ValueError("Incomplete or unexpected Poisson grid")
    result = []
    for layout in LAYOUTS:
        bound = bound_fn(*layout, tile if layout[0] == "hpp2" else None)
        for q in sorted(rates):
            trials = [lookup[(*layout, q, s)] for s in seeds]
            valid = sum(passes(r) for r in trials)
            keep = q <= bound and valid * 5 >= len(seeds) * 4
            point = dict(zip(KEY[:-1], (*layout, q)), eligible=keep, passed_seeds=valid,
                         total_seeds=len(trials), upper_bound_qps=bound)
            for k in trials[0]:
                if k not in KEY and k not in ("trace_sha256", "hpp2_tile_sha256"):
                    vals = [r[k] for r in trials if r[k] is not None]
                    point[k] = median(vals) if vals else None
            # Keep the reciprocal identity for custom even-length seed lists.
            point["tps_user"] = 1000 / point["tpot_ms"]
            for k in ("tps", "tps_user"):
                point[k+"_min"] = min(r[k] for r in trials)
                point[k+"_max"] = max(r[k] for r in trials)
            result.append(point)
    return result


def scored_views(points):
    """Recompute both dominance flags inside each view after the queue screen."""
    views = {}
    for name in ideal.SUBSETS:
        def include(r):
            if name == "paired_f8":
                return r["f"] == 8
            if name == "fixed_p4a4f8":
                return (r["p"], r["a"], r["f"]) == ideal.FIXED
            return True
        subset = [r for r in points if include(r)]
        marked = iter(study.mark([r for r in subset if r["eligible"]]))
        views[name] = [next(marked) if r["eligible"] else
                       dict(r, group_frontier=False, joint_frontier=False) for r in subset]
    return views


def peak(rows):
    return max((r for r in rows if r["eligible"]),
               key=lambda r: (r["tps"], r["tps_user"], -r["qps"], -r["p"], -r["a"]))


def export(dest, rows, meta, plots, *, tile=None):
    if tile is not None or "hpp2_tile" in meta or meta.get("hpp2_timing") == "tile_proxy":
        if tile is None or any(meta.get(k) != v for k, v in tile_metadata(tile).items()):
            raise ValueError("Export requires the original HPP2 timing model")
    points = aggregate(rows, meta["qps"], meta["seeds"], tile=tile)
    views = scored_views(points)
    for name, marked in views.items():
        folder = dest / name
        folder.mkdir(exist_ok=True)
        study.write_csv(folder / "points.csv", marked)
        peaks = []
        for g in GROUPS:
            subset = [r for r in marked if r["group"] == g and r["eligible"]]
            if subset:
                peaks.append(peak(subset))
        for flag in ("group_frontier", "joint_frontier"):
            frontier = sorted([r for r in marked if r[flag]], key=lambda r: (r["group"], study.xy(r)))
            if frontier:
                study.write_csv(folder / (flag + ".csv"), frontier)
        if peaks:
            study.write_csv(folder / "peaks.csv", peaks)
        if plots and len(peaks) == len(GROUPS):
            from experiments.pareto.online_chart import draw
            draw(marked, folder, meta, name)
        elif plots:
            print(f"No eligible point in one or both groups for {name or 'all'}. See points.csv.")
    if plots and all(any(r["eligible"] and r["group"] == g for r in view)
                     for view in views.values() for g in GROUPS):
        from experiments.pareto.online_explorer import write
        write(dest / "explorer.html", views, meta)
    if plots and points and "c_mean" in points[0]:
        from experiments.pareto.online_chart import draw_layouts
        draw_layouts(views[""], dest / "all_points_qps_c.pdf", meta)
    return views


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python run.py poisson", description="16 卡 AF 分离的泊松到达扫描与 QPS / C 前沿图")
    parser.add_argument("--output", type=Path, help="新输出目录")
    parser.add_argument("--qps", type=int, nargs="+", default=RATES)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--workers", type=int, default=min(12, max(1, (os.cpu_count() or 2)-2)))
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--resume", action="store_true", help="按原参数续算已有目录")
    parser.add_argument("--redraw", type=Path, help="从既有 parameters.json 和 runs.jsonl 重新汇总出图")
    add_kv_options(parser)
    add_tile_options(parser)
    a = parser.parse_args(argv)
    kv = parse_kv(parser, a)
    tile = parse_tile(parser, a)
    if kv.link == "local":
        print("KV 机内路径仅作敏感性分析。P+A 超过 8 卡的配比未核验物理放置，请优先比较 paired_f8 和 fixed_p4a4f8。")
    if kv.mode == "profile" or tile is not None:
        try:
            parameters(a.qps, a.seeds, kv, tile)
        except ValueError as exc:
            parser.error(str(exc))
    if (not 1 <= a.workers <= 61 or min(a.qps) <= 0 or min(a.seeds) < 0
            or len(set(a.qps)) != len(a.qps) or len(set(a.seeds)) != len(a.seeds)):
        parser.error("QPS 为正整数，种子为非负整数，均不得重复。进程数应在 1 到 61 之间。")
    if a.resume and (a.redraw or not a.output):
        parser.error("--resume 需指定原 --output 目录且不能与 --redraw 同用")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    dest = (a.output or ROOT / "results" / "runs" / f"poisson_{stamp}").resolve()
    if dest.exists() and not a.resume:
        parser.error(f"请指定新输出目录，已有 {dest}")
    if a.redraw:
        meta = json.loads((a.redraw / "parameters.json").read_bytes())
        if meta != parameters(meta["qps"], meta["seeds"], kv, tile):
            parser.error("原实验参数或校准文件不一致。重绘时请提供原实验的 HPP2、KV 选项和回填表。")
        cached = read_cache(a.redraw / "runs.jsonl")
        rows = [cached[(*layout, rate, seed)] for rate in meta["qps"] for seed in meta["seeds"]
                for layout in LAYOUTS if (*layout, rate, seed) in cached]
        if len(rows) != len(cached):
            parser.error("存在计划外的实验记录")
        aggregate(rows, meta["qps"], meta["seeds"], tile=tile)
        dest.mkdir(parents=True)
        for filename in ("parameters.json", "runs.jsonl"):
            (dest / filename).write_bytes((a.redraw / filename).read_bytes())
        study.write_csv(dest / "runs.csv", rows)
    else:
        rows = run_trials(dest, a.qps, a.seeds, a.workers, a.resume, kv=kv, tile=tile)
        meta = json.loads((dest / "parameters.json").read_bytes())
    export(dest, rows, meta, not a.no_plots, tile=tile)
    print("完成", dest)


if __name__ == "__main__":
    main()
