"""Steady-state window, multi-seed capacity analysis, and shared report helpers."""

from __future__ import annotations

import bisect
import csv
import json
import math
import os
import statistics
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

try:
    from scipy import stats as _scipy_stats
except ImportError:  # pragma: no cover
    _scipy_stats = None

AGG_METRICS: tuple[str, ...] = (
    "window_ttft_mean_ms", "window_ttft_p50_ms", "window_ttft_p90_ms", "window_ttft_p99_ms",
    "window_tpot_mean_ms", "window_tpot_p50_ms", "window_tpot_p90_ms", "window_tpot_p99_ms",
    "window_e2e_mean_ms", "window_e2e_p50_ms", "window_e2e_p90_ms", "window_e2e_p99_ms",
    "window_achieved_completion_rps", "window_completion_ratio", "window_decode_tps",
    "window_peak_inflight", "window_mean_inflight", "window_backlog_slope_req_per_s",
    "drain_duration_ms",
)


@dataclass(frozen=True)
class SteadyStateWindowConfig:
    warmup_fraction: float = 0.15
    drain_fraction: float = 0.15
    window_start_ms: float | None = None
    window_end_ms: float | None = None
    backlog_slope_threshold_req_per_s: float = 5.0
    completion_ratio_min: float = 0.95
    inflight_grid_points: int = 100

    def __post_init__(self) -> None:
        if not all(math.isfinite(v) for v in (self.warmup_fraction, self.drain_fraction, self.backlog_slope_threshold_req_per_s, self.completion_ratio_min)):
            raise ValueError("SteadyStateWindowConfig numeric fields must be finite")
        if not (0.0 <= self.warmup_fraction < 1.0 and 0.0 <= self.drain_fraction < 1.0):
            raise ValueError("warmup_fraction and drain_fraction must be in [0, 1)")
        for bound in (self.window_start_ms, self.window_end_ms):
            if bound is not None and (not math.isfinite(bound) or bound < 0.0):
                raise ValueError(f"Explicit window bound must be finite and >= 0, got {bound!r}")
        if self.window_start_ms is None and self.window_end_ms is None and self.warmup_fraction + self.drain_fraction >= 1.0:
            raise ValueError("warmup_fraction + drain_fraction must be < 1.0")
        if self.window_start_ms is not None and self.window_end_ms is not None and self.window_end_ms <= self.window_start_ms:
            raise ValueError("window_end_ms must exceed window_start_ms")

    def fingerprint(self) -> str:
        return json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))


def to_float(value: Any, default: float = float("nan")) -> float:
    if value is None or isinstance(value, bool):
        return default
    if isinstance(value, (int, float)):
        v = float(value)
        return v if math.isfinite(v) else default
    s = str(value).strip()
    if not s or s.upper() in {"NA", "NAN", "NONE"}:
        return default
    try:
        v = float(s)
        return v if math.isfinite(v) else default
    except ValueError:
        return default


def fmt_num(value: Any, digits: int = 2) -> str:
    if value is None:
        return "—"
    fv = value if isinstance(value, float) else to_float(value)
    return "NaN" if math.isnan(fv) else f"{fv:.{digits}f}"


def md_table(headers: list[str], rows: Iterable[Iterable[Any]]) -> str:
    return "\n".join(
        ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
        + ["| " + " | ".join(str(v) for v in r) + " |" for r in rows]
    )


def atomic_save_csv(rows: list[dict[str, Any]], output_path: Path, default_fieldnames: list[str] | None = None) -> None:
    """Atomically write CSV, serializing NaN floats as literal ``NA``."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r)) or list(default_fieldnames or ["name"])
    fd, tmp = tempfile.mkstemp(prefix=f".{output_path.name}.", suffix=".tmp", dir=output_path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            w = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            w.writerows([{k: ("NA" if isinstance(v, float) and math.isnan(v) else v) for k, v in r.items()} for r in rows])
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, output_path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _pct(vals: list[float], q: float) -> float:
    s = sorted(vals)
    pos = (len(s) - 1) * (q / 100.0)
    lo = int(math.floor(pos))
    return s[lo] + (s[min(lo + 1, len(s) - 1)] - s[lo]) * (pos - lo)


def _t_crit(df: int, confidence: float = 0.95) -> float:
    if _scipy_stats is not None:
        return float(_scipy_stats.t.ppf(0.5 + confidence / 2.0, df))
    return {1: 12.7062, 2: 4.3027, 3: 3.1824, 4: 2.7764, 5: 2.5706}.get(df, 1.96)


def _arrival_scale(raw: list[float], e2e: list[float], total_duration_ms: float | None, offered_qps: float | None) -> float:
    span = max(raw) - min(raw) if raw else 0.0
    if span <= 0.0:
        return 1000.0
    if total_duration_ms and math.isfinite(total_duration_ms) and total_duration_ms > 0:
        cand_ms = [a + e for a, e in zip(raw, e2e) if math.isfinite(e)]
        cand_s = [a * 1000.0 + e for a, e in zip(raw, e2e) if math.isfinite(e)]
        if cand_ms and cand_s:
            return 1000.0 if abs(max(cand_s) - total_duration_ms) <= abs(max(cand_ms) - total_duration_ms) else 1.0
    if offered_qps and math.isfinite(offered_qps) and offered_qps > 0 and len(raw) >= 2:
        exp_ms = (len(raw) - 1) / offered_qps * 1000.0
        return 1000.0 if abs(math.log(max(span * 1000.0, 1e-12) / exp_ms)) <= abs(math.log(max(span, 1e-12) / exp_ms)) else 1.0
    return 1000.0


def reconstruct_request_timeline(
    requests: list[dict[str, Any]], *, total_duration_ms: float | None = None, offered_qps: float | None = None, request_time_scale: float = 1.0
) -> list[dict[str, float]]:
    """Reconstruct arrival/completion timestamps (ms) from Frontier request_metrics.csv."""
    if not requests:
        return []
    ordered = sorted(requests, key=lambda r: (0, to_float(r.get("Request Id"), 0.0)) if math.isfinite(to_float(r.get("Request Id"))) else (1, 0.0))
    cols = set(ordered[0])
    e2e = [to_float(r.get("request_e2e_time")) * request_time_scale for r in ordered]
    if "arrived_at_ms" in cols:
        arr_ms = [to_float(r.get("arrived_at_ms")) for r in ordered]
    elif "request_inter_arrival_delay" in cols:
        raw, acc = [], 0.0
        for r in ordered:
            acc += max(0.0, to_float(r.get("request_inter_arrival_delay"), 0.0))
            raw.append(acc)
        scale = _arrival_scale(raw, e2e, total_duration_ms, offered_qps)
        arr_ms = [v * scale for v in raw]
    else:
        return []
    return [
        {
            "arrived_at_ms": arr_ms[i],
            "completed_at_ms": to_float(r.get("completed_at_ms")) if math.isfinite(to_float(r.get("completed_at_ms"))) else arr_ms[i] + e2e[i],
            "ttft_ms": to_float(r.get("ttft")) * request_time_scale,
            "tpot_ms": to_float(r.get("tpot")) * request_time_scale,
            "e2e_ms": e2e[i],
            "decode_tokens": to_float(r.get("request_num_decode_tokens"), 0.0),
        }
        for i, r in enumerate(ordered)
        if math.isfinite(arr_ms[i]) and math.isfinite(e2e[i])
    ]


def _inflight_stats(timeline: list[dict[str, float]], t0: float, t1: float, k: int = 100) -> dict[str, float]:
    dur = t1 - t0
    if not timeline or dur <= 0.0:
        return {n: float("nan") for n in ("window_peak_inflight", "window_mean_inflight", "window_inflight_start", "window_inflight_end", "window_backlog_slope_req_per_s")}
    deltas: dict[float, int] = {}
    for rec in timeline:
        deltas[rec["arrived_at_ms"]] = deltas.get(rec["arrived_at_ms"], 0) + 1
        deltas[rec["completed_at_ms"]] = deltas.get(rec["completed_at_ms"], 0) - 1
    ts, vs, lvl = [], [], 0
    for t in sorted(deltas):
        lvl += deltas[t]
        ts.append(t)
        vs.append(lvl)

    def at(t: float) -> int:
        idx = bisect.bisect_right(ts, t)
        return vs[idx - 1] if idx > 0 else 0

    start_v, end_v = at(t0), at(t1)
    cur_t, cur_v, peak, area = t0, start_v, start_v, 0.0
    for t, v in zip(ts, vs):
        if t <= t0:
            continue
        if t > t1:
            break
        area += cur_v * (t - cur_t)
        cur_t, cur_v, peak = t, v, max(peak, v)
    if cur_t < t1:
        area += cur_v * (t1 - cur_t)

    n = max(2, int(k))
    step = dur / (n - 1)
    xs = [(t0 + i * step) / 1000.0 for i in range(n)]
    ys = [float(at(t0 + i * step)) for i in range(n)]
    xb, yb = sum(xs) / n, sum(ys) / n
    sxx = sum((x - xb) ** 2 for x in xs)
    return {
        "window_peak_inflight": float(peak), "window_mean_inflight": float(area / dur),
        "window_inflight_start": float(start_v), "window_inflight_end": float(end_v),
        "window_backlog_slope_req_per_s": sum((x - xb) * (y - yb) for x, y in zip(xs, ys)) / sxx if sxx > 0.0 else 0.0,
    }


def analyze_steady_state_requests(
    requests: list[dict[str, Any]], *, offered_qps: float, window_config: SteadyStateWindowConfig | None = None,
    total_duration_ms: float | None = None, request_time_scale: float = 1.0,
) -> dict[str, Any]:
    """Compute steady-state window latency, completion ratio, and backlog slope."""
    cfg = window_config or SteadyStateWindowConfig()
    nan = float("nan")
    res: dict[str, Any] = {
        "steady_window_fingerprint": cfg.fingerprint(),
        "steady_window_valid": False,
        "steady_window_status": "no_timeline",
        "window_start_ms": nan, "window_end_ms": nan, "window_duration_ms": nan,
        "window_request_count": 0, "window_completed_count": 0,
        "window_offered_qps": float(offered_qps) if math.isfinite(offered_qps) else nan,
        "window_inflight_start": nan, "window_inflight_end": nan, "is_stationary": False,
        **{m: nan for m in AGG_METRICS},
    }
    tl = reconstruct_request_timeline(requests, total_duration_ms=total_duration_ms, offered_qps=offered_qps, request_time_scale=request_time_scale)
    if not tl:
        return res
    a_min, a_max = min(r["arrived_at_ms"] for r in tl), max(r["arrived_at_ms"] for r in tl)
    res["drain_duration_ms"] = max(0.0, max(r["completed_at_ms"] for r in tl) - a_max)
    span = a_max - a_min
    t0 = float(cfg.window_start_ms) if cfg.window_start_ms is not None else a_min + span * cfg.warmup_fraction
    t1 = float(cfg.window_end_ms) if cfg.window_end_ms is not None else a_max - span * cfg.drain_fraction
    if t1 <= t0:
        res["steady_window_status"] = "empty_window"
        return res
    if t0 < a_min - 1e-9 or t1 > a_max + 1e-9:
        res["steady_window_status"] = "out_of_arrival_range"
        return res

    dur_s = (t1 - t0) / 1000.0
    in_w = [r for r in tl if t0 <= r["arrived_at_ms"] <= t1]
    done_w = [r for r in tl if t0 <= r["completed_at_ms"] <= t1]
    achieved = len(done_w) / dur_s
    ratio = achieved / offered_qps if math.isfinite(offered_qps) and offered_qps > 0 else nan
    infl = _inflight_stats(tl, t0, t1, cfg.inflight_grid_points)
    slope = infl["window_backlog_slope_req_per_s"]
    res.update({
        "steady_window_valid": True, "steady_window_status": "ok",
        "window_start_ms": t0, "window_end_ms": t1, "window_duration_ms": t1 - t0,
        "window_request_count": len(in_w), "window_completed_count": len(done_w),
        "window_achieved_completion_rps": achieved, "window_completion_ratio": ratio,
        "window_decode_tps": sum(r["decode_tokens"] for r in done_w) / dur_s, **infl,
        "is_stationary": bool(in_w and math.isfinite(ratio) and math.isfinite(slope) and ratio >= cfg.completion_ratio_min and slope <= cfg.backlog_slope_threshold_req_per_s),
    })
    for col, pref in (("ttft_ms", "window_ttft"), ("tpot_ms", "window_tpot"), ("e2e_ms", "window_e2e")):
        vals = [r[col] for r in in_w if math.isfinite(r[col])]
        if vals:
            res.update({f"{pref}_mean_ms": statistics.fmean(vals), f"{pref}_p50_ms": _pct(vals, 50.0), f"{pref}_p90_ms": _pct(vals, 90.0), f"{pref}_p99_ms": _pct(vals, 99.0)})
    return res


def summarize_samples(values: Iterable[float], confidence: float = 0.95) -> dict[str, float]:
    clean = [v for v in values if math.isfinite(v)]
    n, nan = len(clean), float("nan")
    if n == 0:
        return {"n": 0, "mean": nan, "std": nan, "ci95_half": nan, "min": nan, "max": nan}
    m = statistics.fmean(clean)
    if n < 2:
        return {"n": n, "mean": m, "std": nan, "ci95_half": nan, "min": clean[0], "max": clean[0]}
    std = statistics.stdev(clean)
    return {"n": n, "mean": m, "std": std, "ci95_half": _t_crit(n - 1, confidence) * std / math.sqrt(n), "min": min(clean), "max": max(clean)}


def _group_of(row: dict[str, Any], key: str = "capacity_group") -> str:
    return str(row.get(key) or "").strip() or str(row.get("name") or "").rsplit("_seed", 1)[0]


def _is_valid_steady_window_row(row: dict[str, Any]) -> bool:
    raw_valid = row.get("steady_window_valid")
    if isinstance(raw_valid, bool):
        return raw_valid
    if raw_valid is not None and str(raw_valid).strip():
        return str(raw_valid).strip().lower() == "true"
    raw_status = row.get("steady_window_status")
    if raw_status is not None and str(raw_status).strip():
        return str(raw_status).strip().lower() == "ok"
    if "window_start_ms" in row or "window_end_ms" in row:
        t0, t1 = to_float(row.get("window_start_ms")), to_float(row.get("window_end_ms"))
        return math.isfinite(t0) and math.isfinite(t1) and t1 > t0
    return True


def aggregate_multiseed_capacity(rows: list[dict[str, Any]], *, group_key: str = "capacity_group", confidence: float = 0.95) -> list[dict[str, Any]]:
    """Aggregate multi-seed capacity rows; rejects mismatched num_req/qps/window or duplicate seeds and excludes invalid-window seeds."""
    groups: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        g = _group_of(r, group_key)
        if g:
            groups.setdefault(g, []).append(r)

    out: list[dict[str, Any]] = []
    for g, items in sorted(groups.items()):
        num_reqs = {int(to_float(r.get("num_req"), -1)) for r in items}
        if len(num_reqs) != 1 or -1 in num_reqs:
            raise ValueError(f"Mismatched or missing num_req in capacity group {g!r}: {sorted(num_reqs)}")
        qps_vals = {round(to_float(r.get("qps"), -1.0), 9) for r in items}
        if len(qps_vals) != 1 or -1.0 in qps_vals:
            raise ValueError(f"Mismatched or missing qps in capacity group {g!r}: {sorted(qps_vals)}")
        raw_seeds: list[int] = []
        for r in items:
            sv = to_float(r.get("seed"))
            if not math.isfinite(sv) or sv != int(sv):
                raise ValueError(f"Missing or non-integer seed in capacity group {g!r}: {r.get('seed')!r}")
            raw_seeds.append(int(sv))
        if len(set(raw_seeds)) != len(raw_seeds):
            raise ValueError(f"Duplicate seed in capacity group {g!r}: {sorted(raw_seeds)}")
        win_fps = {str(r.get("steady_window_fingerprint") or "").strip() for r in items if str(r.get("steady_window_fingerprint") or "").strip()}
        if len(win_fps) > 1:
            raise ValueError(f"Mismatched steady_window_fingerprint in capacity group {g!r}: {sorted(win_fps)}")
        valid_items = [r for r in items if _is_valid_steady_window_row(r)]
        invalid_count = len(items) - len(valid_items)
        if not valid_items:
            continue
        first = valid_items[0]
        seeds = sorted(int(to_float(r.get("seed"))) for r in valid_items)
        stat_ok = sum(1 for r in valid_items if str(r.get("is_stationary", "")).strip().lower() == "true")
        rec: dict[str, Any] = {
            "capacity_group": g, "sys_arch": first.get("sys_arch", "pd-af-disaggregation"),
            "h200_total_cards": int(to_float(first.get("h200_total_cards"), 0)), "hpp2_total_cards": int(to_float(first.get("hpp2_total_cards"), 0)),
            "n_seeds": len(valid_items), "seeds": ",".join(map(str, seeds)),
            "excluded_invalid_window_seeds": invalid_count,
            "requests_per_seed": next(iter(num_reqs)), "offered_qps": next(iter(qps_vals)),
            "stationary_seeds": stat_ok, "all_stationary": stat_ok == len(valid_items),
            "window_request_count_mean": summarize_samples(to_float(r.get("window_request_count")) for r in valid_items)["mean"],
            "window_start_ms_mean": summarize_samples(to_float(r.get("window_start_ms")) for r in valid_items)["mean"],
            "window_end_ms_mean": summarize_samples(to_float(r.get("window_end_ms")) for r in valid_items)["mean"],
        }
        for m in AGG_METRICS:
            s = summarize_samples((to_float(r.get(m)) for r in valid_items), confidence)
            rec.update({f"{m}_{k}": s[k] for k in ("mean", "std", "ci95_half", "min", "max")})
        out.append(rec)
    return out


def compare_capacity_groups(rows: list[dict[str, Any]], baseline_group: str, candidate_group: str, *, metric: str = "window_e2e_mean_ms") -> dict[str, Any] | None:
    """Paired (by seed) or Welch t-test comparison between two capacity groups."""
    b_rows = [r for r in rows if _group_of(r) == baseline_group and _is_valid_steady_window_row(r)]
    c_rows = [r for r in rows if _group_of(r) == candidate_group and _is_valid_steady_window_row(r)]
    if not b_rows or not c_rows:
        return None
    b_seed = {int(to_float(r.get("seed"))): to_float(r.get(metric)) for r in b_rows if math.isfinite(to_float(r.get("seed"))) and math.isfinite(to_float(r.get(metric)))}
    c_seed = {int(to_float(r.get("seed"))): to_float(r.get(metric)) for r in c_rows if math.isfinite(to_float(r.get("seed"))) and math.isfinite(to_float(r.get(metric)))}
    common = sorted(set(b_seed) & set(c_seed))
    if len(common) >= 2:
        bv, cv = [b_seed[s] for s in common], [c_seed[s] for s in common]
        ds = summarize_samples(c - b for b, c in zip(bv, cv))
        p = (1.0 if ds["mean"] == 0 else 0.0) if ds["std"] == 0 else (float(_scipy_stats.ttest_rel(cv, bv)[1]) if _scipy_stats else float("nan"))
        bm, cm, dm, kind, n = statistics.fmean(bv), statistics.fmean(cv), ds["mean"], "paired_t", len(common)
    else:
        bv = [to_float(r.get(metric)) for r in b_rows if math.isfinite(to_float(r.get(metric)))]
        cv = [to_float(r.get(metric)) for r in c_rows if math.isfinite(to_float(r.get(metric)))]
        if not bv or not cv:
            return None
        bm, cm, kind, n = statistics.fmean(bv), statistics.fmean(cv), "welch_t", min(len(bv), len(cv))
        dm, p = cm - bm, float("nan")
        if len(bv) >= 2 and len(cv) >= 2:
            p = (1.0 if dm == 0.0 else 0.0) if (statistics.variance(bv) == 0.0 and statistics.variance(cv) == 0.0) else (float(_scipy_stats.ttest_ind(cv, bv, equal_var=False)[1]) if _scipy_stats else float("nan"))
    return {
        "baseline_group": baseline_group, "candidate_group": candidate_group, "metric": metric,
        "test_type": kind, "n_samples": n, "baseline_mean": bm, "candidate_mean": cm,
        "delta_mean": dm, "delta_pct": dm / bm * 100.0 if bm else float("nan"),
        "p_value": p, "significant_at_005": bool(math.isfinite(p) and p < 0.05),
    }


def export_online_capacity_csv(summary_rows: list[dict[str, Any]], output_path: Path) -> None:
    atomic_save_csv(summary_rows, output_path, default_fieldnames=["capacity_group"])


def render_colocated_and_capacity_sections(rows: list[dict[str, Any]], capacity_summary: list[dict[str, Any]] | None = None) -> list[str]:
    """Render Pure H200 co-location, PD-AF vs H200 comparison, and online capacity tables."""
    out: list[str] = []
    by_name = {r["name"]: r for r in rows if r.get("name")}
    coloc = sorted([r for r in rows if r.get("stage") == "h200_colocated"], key=lambda x: (int(to_float(x.get("h200_total_cards"), 0)), int(to_float(x.get("p_tp"), 0)), int(to_float(x.get("batch_size_cap"), 128)), x["name"]))
    if coloc:
        out.extend([
            "## 纯 H200 Co-location 端到端基线（同 Frontier、同负载、纯 CUDA_EVENT）", "",
            md_table(
                ["配置", "H200", "拓扑", "Scheduler", "batch_cap", "TTFT", "TPOT", "E2E", "Prefill E2E", "输出 tok/s", "tok/s/GPU", "说明"],
                [[r["name"], int(to_float(r.get("h200_total_cards"), 0)), f"{r.get('p_rep')}×TP{r.get('p_tp')}", r.get("replica_scheduler_type", "vllm"),
                  int(to_float(r.get("batch_size_cap"), 128)), fmt_num(r.get("ttft_mean_ms")), fmt_num(r.get("tpot_mean_ms"), 3),
                  fmt_num(r.get("e2e_mean_ms")), fmt_num(r.get("prefill_e2e_mean_ms")), fmt_num(r.get("decode_tokens_per_second"), 0),
                  fmt_num(r.get("decode_tps_per_gpu"), 1), r.get("note", "")] for r in coloc],
            ), "",
            "> 纯 H200 Co-location 全程使用 `decode_cuda_graph_mode=none` + H200 `CUDA_EVENT`（零 CE/KO 混用）、NVLink 2984 Gbps analytical CC，与 PD-AF 完全同负载。", "",
        ])

    pdaf = [r for r in rows if r.get("stage") == "parallelism" and int(to_float(r.get("af_mb"), 1)) == 1]
    if pdaf and coloc:
        sel = [by_name[n] for n in ("p4d4_tp2", "p4d4_tp1", "p4d4_tp4", "p2d6_tp1", "p2d6_tp2", "p6d2_tp2") if n in by_name] or pdaf[:4]
        ref = by_name.get("h200_coloc_4x_tp2") or coloc[0]
        ref_e2e = to_float(ref.get("e2e_mean_ms"))
        cmp_rows = []
        for r in sel + coloc:
            is_c = r.get("sys_arch") == "co-location" or r.get("stage") == "h200_colocated"
            h200, hpp2 = int(to_float(r.get("h200_total_cards"), 0)), int(to_float(r.get("hpp2_total_cards"), 0))
            tps, e2e = to_float(r.get("decode_tokens_per_second")), to_float(r.get("e2e_mean_ms"))
            delta = f"{(e2e - ref_e2e) / ref_e2e * 100.0:+.1f}%" if math.isfinite(e2e) and math.isfinite(ref_e2e) and ref_e2e > 0 else "—"
            cmp_rows.append([
                r["name"], "co-location" if is_c else "pd-af", f"{h200} H200" if is_c else f"{h200} H200+{hpp2} HPP2",
                "H200 CE (零混用)" if is_c else "H200 CE(P)+KO(D/HPP2 SOL)", fmt_num(r.get("ttft_mean_ms")), fmt_num(r.get("tpot_mean_ms"), 3),
                fmt_num(e2e), fmt_num(tps, 0), fmt_num(tps / h200 if h200 else float("nan"), 1),
                fmt_num(tps / (h200 + hpp2) if (h200 + hpp2) else float("nan"), 1), delta,
            ])
        out.extend([
            "## PD-AF + HPP2 vs 纯 H200 Co-location 端到端对比（同 Frontier / 同负载）", "",
            md_table(["配置", "架构", "硬件", "测量口径", "TTFT ms", "TPOT ms", "E2E ms", "输出 tok/s", "tok/s/H200", "tok/s/卡", f"ΔE2E vs {ref['name']}"], cmp_rows), "",
            "> 同负载（Qwen3-4B 512/64、Poisson QPS 250 / 128 请求）与一致 NVLink 2984 Gbps；PD-AF 侧 HPP2 FFN 为 SOL 估算（issue #9），AF2/AF4 受串行 attention 限制（issue #6）。", "",
        ])

    cap_rows = [r for r in rows if r.get("stage") == "online_capacity"]
    agg = capacity_summary if capacity_summary is not None else (aggregate_multiseed_capacity(cap_rows) if cap_rows else [])
    if agg:
        out.extend([
            "## 多种子在线容量与稳态窗口分析（固定稳态窗口 + 95% t-CI）", "",
            md_table(
                ["拓扑组", "架构", "种子", "请求/种子", "窗口 (ms)", "Win TTFT±CI", "Win TPOT±CI", "Win E2E±CI (P99)", "完成/QPS (比值)", "峰值在途", "队列斜率 req/s", "排空 ms", "稳态"],
                [[r["capacity_group"], r.get("sys_arch", "—"), r["n_seeds"], r["requests_per_seed"],
                  f"[{fmt_num(r.get('window_start_ms_mean'), 0)},{fmt_num(r.get('window_end_ms_mean'), 0)}]",
                  f"{fmt_num(r.get('window_ttft_mean_ms_mean'))}±{fmt_num(r.get('window_ttft_mean_ms_ci95_half'))}",
                  f"{fmt_num(r.get('window_tpot_mean_ms_mean'), 3)}±{fmt_num(r.get('window_tpot_mean_ms_ci95_half'), 3)}",
                  f"{fmt_num(r.get('window_e2e_mean_ms_mean'), 1)}±{fmt_num(r.get('window_e2e_mean_ms_ci95_half'), 1)} ({fmt_num(r.get('window_e2e_p99_ms_mean'), 1)})",
                  f"{fmt_num(r.get('window_achieved_completion_rps_mean'), 1)} ({fmt_num(r.get('window_completion_ratio_mean'), 3)})",
                  fmt_num(r.get("window_peak_inflight_mean"), 1), fmt_num(r.get("window_backlog_slope_req_per_s_mean"), 2),
                  fmt_num(r.get("drain_duration_ms_mean"), 1), f"{r.get('stationary_seeds', 0)}/{r['n_seeds']}"] for r in agg],
            ), "",
        ])
        groups = [r["capacity_group"] for r in agg]
        if cap_rows and len(groups) >= 2:
            base = "p4d4_tp2" if "p4d4_tp2" in groups else groups[0]
            pairs = [
                [f"{cand} vs {base}", lbl, c["test_type"], c["n_samples"], f"{fmt_num(c['delta_mean'])} ({fmt_num(c['delta_pct'], 1)}%)", fmt_num(c["p_value"], 4), "YES" if c["significant_at_005"] else "no"]
                for cand in groups if cand != base
                for m, lbl in (("window_e2e_mean_ms", "Win E2E"), ("window_ttft_mean_ms", "Win TTFT"))
                if (c := compare_capacity_groups(cap_rows, base, cand, metric=m))
            ]
            if pairs:
                out.extend(["### 多种子成对显著性检验", "", md_table(["对比", "指标", "检验", "n", "Δ (Δ%)", "p-value", "显著"], pairs), ""])
    return out
