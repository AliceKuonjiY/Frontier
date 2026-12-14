#!/usr/bin/env python3
"""Linux-reproducible matplotlib chart generator for Qwen3-4B PD-AF & H200 sweeps."""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path
from typing import Any

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
except ImportError:  # pragma: no cover - optional dependency
    plt = None  # type: ignore[assignment]
    Patch = None  # type: ignore[assignment]

_DIR = str(Path(__file__).resolve().parent)
if _DIR not in sys.path:
    sys.path.insert(0, _DIR)

from capacity_analysis import aggregate_multiseed_capacity, to_float

BLUE, TEAL, ORANGE, PURPLE, RED, GRAY = "#1f6fb2", "#1b9e77", "#d95f02", "#7570b3", "#d62728", "#6c757d"


def _require_matplotlib() -> None:
    if plt is None:
        raise SystemExit("matplotlib is required for plot generation (install with: pip install matplotlib).")
    plt.rcParams.update({
        "font.sans-serif": ["DejaVu Sans"], "axes.unicode_minus": False, "savefig.dpi": 180,
        "axes.grid": True, "grid.alpha": 0.25, "axes.spines.top": False, "axes.spines.right": False,
    })


def _twin(ax: Any) -> Any:
    ax_r = ax.twinx()
    ax_r.spines["top"].set_visible(False)
    return ax_r


def _save(fig: Any, out_dir: Path, stem: str, fmt: str) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = [out_dir / f"{stem}.{ext}" for ext in (("png", "svg") if fmt == "both" else (fmt,))]
    for p in saved:
        fig.savefig(p, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return saved


def _plot_parallelism(rows: list[dict[str, Any]], out_dir: Path, fmt: str) -> list[Path]:
    par = sorted([r for r in rows if r.get("stage") == "parallelism"], key=lambda x: (int(to_float(x.get("af_mb"), 1)), int(to_float(x.get("p_rep"), 0)) * int(to_float(x.get("p_tp"), 0)), x["name"]))
    if not par:
        return []
    x, af = list(range(len(par))), [int(to_float(r.get("af_mb"), 1)) for r in par]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(max(10.0, len(par) * 0.8), 7.2), sharex=True)
    ax1.bar(x, [to_float(r.get("decode_tokens_per_second")) for r in par], color=[RED if a > 1 else BLUE for a in af], alpha=0.85, width=0.6)
    ax1.set_ylabel("Output tok/s", color=BLUE)
    ax1_r = _twin(ax1)
    ax1_r.plot(x, [to_float(r.get("e2e_mean_ms")) for r in par], color=ORANGE, marker="o", lw=2)
    ax1_r.set_ylabel("E2E Mean (ms)", color=ORANGE)
    ax1.set_title("8-Card PD-AF Parallelism Scaling (8 H200 + 8 HPP2, Qwen3-4B, QPS 250)", fontweight="bold")
    if any(a > 1 for a in af):
        ax1.text(0.01, 0.92, "Red: AF2/AF4 control points (non-accelerating; issue #6 serial attention)", transform=ax1.transAxes, fontsize=8.5, color=RED)

    w = 0.36
    ax2.bar([i - w / 2 for i in x], [to_float(r.get("ttft_mean_ms")) for r in par], width=w, color=TEAL)
    ax2_r = _twin(ax2)
    ax2_r.bar([i + w / 2 for i in x], [to_float(r.get("tpot_mean_ms")) for r in par], width=w, color=PURPLE)
    ax2.set_ylabel("TTFT (ms)", color=TEAL)
    ax2_r.set_ylabel("TPOT (ms)", color=PURPLE)
    ax2.set_xticks(x)
    ax2.set_xticklabels([r["name"] for r in par], rotation=30, ha="right", fontsize=8.5)
    fig.text(0.5, 0.005, "Caveat: HPP2 DECODE_FFN table is SOL-estimated, not measured silicon (issue #9).", ha="center", fontsize=8, color=GRAY)
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    return _save(fig, out_dir, "01_pdaf_parallelism_scaling", fmt)


def _plot_pdaf_vs_coloc(rows: list[dict[str, Any]], out_dir: Path, fmt: str) -> list[Path]:
    coloc = sorted([r for r in rows if r.get("stage") == "h200_colocated"], key=lambda x: (int(to_float(x.get("h200_total_cards"), 0)), int(to_float(x.get("p_tp"), 0)), int(to_float(x.get("batch_size_cap"), 128)), x["name"]))
    if not coloc:
        return []
    by_name = {r["name"]: r for r in rows}
    pdaf = [by_name[n] for n in ("p4d4_tp2", "p4d4_tp1", "p4d4_tp4", "p2d6_tp1") if n in by_name] or [r for r in rows if r.get("stage") == "parallelism" and int(to_float(r.get("af_mb"), 1)) == 1][:4]
    items = pdaf + coloc
    x = list(range(len(items)))
    colors = [ORANGE if r.get("stage") == "h200_colocated" or r.get("sys_arch") == "co-location" else BLUE for r in items]

    fig, axes = plt.subplots(2, 2, figsize=(max(10.5, len(items) * 0.9), 7.6))
    for ax, key, ylabel in ((axes[0, 0], "ttft_mean_ms", "TTFT Mean (ms)"), (axes[0, 1], "tpot_mean_ms", "TPOT Mean (ms)"),
                            (axes[1, 0], "e2e_mean_ms", "E2E Mean (ms)"), (axes[1, 1], "decode_tps_per_gpu", "Output tok/s per H200 GPU")):
        ax.bar(x, [to_float(r.get(key)) for r in items], color=colors, alpha=0.86, width=0.62)
        ax.set_ylabel(ylabel)
        ax.set_xticks(x)
        ax.set_xticklabels([r["name"] for r in items], rotation=30, ha="right", fontsize=8)
    fig.legend(handles=[Patch(facecolor=BLUE, label="PD-AF (8 H200 + 8 HPP2, HPP2 SOL)"), Patch(facecolor=ORANGE, label="Pure H200 Co-location (100% CUDA_EVENT)")], loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.96))
    fig.suptitle("PD-AF + HPP2 vs Pure H200 Co-location (Same Frontier, Qwen3-4B QPS 250, NVLink 2984G)", fontweight="bold", y=0.995)
    fig.text(0.5, 0.006, "Zero CE/KO mixing on Pure H200; PD-AF HPP2 FFN uses SOL estimate (issue #9).", ha="center", fontsize=8, color=GRAY)
    fig.tight_layout(rect=[0, 0.03, 1, 0.92])
    return _save(fig, out_dir, "02_pdaf_vs_h200_colocated", fmt)


def _plot_comm(rows: list[dict[str, Any]], out_dir: Path, fmt: str) -> list[Path]:
    m2n = sorted([r for r in rows if r.get("stage") == "comm_m2n"], key=lambda x: x["name"])
    ar = sorted([r for r in rows if r.get("stage") == "comm_allreduce"], key=lambda x: to_float(x.get("cc_latency_us"), 0))
    if not m2n and not ar:
        return []
    ncols = int(bool(m2n)) + int(bool(ar))
    fig, raw = plt.subplots(1, ncols, figsize=(6.4 * ncols, 4.4))
    axes = [raw] if ncols == 1 else list(raw)
    idx = 0
    if m2n:
        ax, idx = axes[idx], idx + 1
        x = list(range(len(m2n)))
        ax.bar(x, [to_float(r.get("tpot_mean_ms")) for r in m2n], color=BLUE, alpha=0.85, width=0.55)
        ax_r = _twin(ax)
        ax_r.plot(x, [to_float(r.get("m2n_total_ms")) for r in m2n], color=ORANGE, marker="s", lw=2)
        ax.set_title("M2N HostBounce Sensitivity (p4d4_tp2)", fontweight="bold")
        ax.set_ylabel("TPOT (ms)", color=BLUE)
        ax_r.set_ylabel("M2N IB Total (ms)", color=ORANGE)
        ax.set_xticks(x)
        ax.set_xticklabels([r["name"].replace("m2n_hostbounce_", "IB ") for r in m2n], rotation=22, ha="right", fontsize=8)
    if ar:
        ax = axes[idx]
        lat = [to_float(r.get("cc_latency_us")) for r in ar]
        ax.plot(lat, [to_float(r.get("tpot_mean_ms")) for r in ar], color=TEAL, marker="o", lw=2)
        ax_r = _twin(ax)
        ax_r.plot(lat, [to_float(r.get("af_ffn_active_ms")) for r in ar], color=PURPLE, marker="^", ls="--", lw=2)
        ax.set_title("DECODE_FFN SuperLink 144G Ring AllReduce", fontweight="bold")
        ax.set_xlabel("AllReduce Latency (us)")
        ax.set_ylabel("TPOT (ms)", color=TEAL)
        ax_r.set_ylabel("FFN Active (ms)", color=PURPLE)
    fig.tight_layout()
    return _save(fig, out_dir, "03_comm_sensitivity", fmt)


def _plot_capacity(cap_summary: list[dict[str, Any]], out_dir: Path, fmt: str) -> list[Path]:
    if not cap_summary:
        return []
    groups, x = [r["capacity_group"] for r in cap_summary], list(range(len(cap_summary)))
    colors = [ORANGE if str(r.get("sys_arch")) == "co-location" else BLUE for r in cap_summary]
    fig, axes = plt.subplots(2, 2, figsize=(max(10.2, len(groups) * 2.1), 7.4))
    axes[0, 0].bar(x, [to_float(r.get("window_e2e_mean_ms_mean")) for r in cap_summary], yerr=[to_float(r.get("window_e2e_mean_ms_ci95_half"), 0) for r in cap_summary], capsize=4, color=colors, alpha=0.86)
    axes[0, 0].set_title("Steady-State Window E2E ± 95% CI")
    axes[0, 0].set_ylabel("E2E (ms)")

    w = 0.36
    axes[0, 1].bar([i - w / 2 for i in x], [to_float(r.get("window_ttft_mean_ms_mean")) for r in cap_summary], yerr=[to_float(r.get("window_ttft_mean_ms_ci95_half"), 0) for r in cap_summary], capsize=3, width=w, color=TEAL)
    ax_r = _twin(axes[0, 1])
    ax_r.bar([i + w / 2 for i in x], [to_float(r.get("window_tpot_mean_ms_mean")) for r in cap_summary], yerr=[to_float(r.get("window_tpot_mean_ms_ci95_half"), 0) for r in cap_summary], capsize=3, width=w, color=PURPLE)
    axes[0, 1].set_title("Window TTFT & TPOT ± 95% CI")
    axes[0, 1].set_ylabel("TTFT (ms)", color=TEAL)
    ax_r.set_ylabel("TPOT (ms)", color=PURPLE)

    axes[1, 0].bar(x, [to_float(r.get("window_completion_ratio_mean")) for r in cap_summary], yerr=[to_float(r.get("window_completion_ratio_ci95_half"), 0) for r in cap_summary], capsize=4, color=colors, alpha=0.86)
    axes[1, 0].axhline(0.95, color=RED, ls="--", lw=1.3, label="0.95 floor")
    axes[1, 0].set_title("Achieved Completion / Offered QPS")
    axes[1, 0].set_ylabel("Completion Ratio")
    axes[1, 0].legend(fontsize=8)

    slopes = [to_float(r.get("window_backlog_slope_req_per_s_mean")) for r in cap_summary]
    axes[1, 1].bar(x, slopes, yerr=[to_float(r.get("window_backlog_slope_req_per_s_ci95_half"), 0) for r in cap_summary], capsize=4, color=[RED if math.isfinite(s) and s > 5.0 else TEAL for s in slopes], alpha=0.86)
    axes[1, 1].axhline(0.0, color=GRAY, lw=1.0)
    axes[1, 1].set_title("Queue Backlog Growth Slope (req/s)")
    axes[1, 1].set_ylabel("Slope (req/s)")

    for ax in axes.flat:
        ax.set_xticks(x)
        ax.set_xticklabels(groups, rotation=20, ha="right", fontsize=8.5)
    fig.suptitle("Multi-Seed Online Capacity (Fixed Steady-State Window, 95% t-CI)", fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    return _save(fig, out_dir, "04_online_capacity_multiseed", fmt)


def _load_csv_rows(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _dedupe_latest_by_name(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep only the latest attempt per experiment name from append-only CSVs."""
    latest: dict[str, dict[str, Any]] = {}
    unnamed: list[dict[str, Any]] = []
    for row in rows:
        name = str(row.get("name") or "").strip()
        if name:
            latest[name] = row
        else:
            unnamed.append(row)
    return list(latest.values()) + unnamed


def generate_plots(*, results_csv: Path | None = None, capacity_csv: Path | None = None, output_dir: Path, fmt: str = "png") -> list[Path]:
    """Generate all applicable charts from sweep CSVs and return saved file paths."""
    _require_matplotlib()
    rows = _dedupe_latest_by_name(_load_csv_rows(results_csv)) if results_csv else []
    cap_summary = _load_csv_rows(capacity_csv) if capacity_csv else []
    if not cap_summary and rows:
        cap_rows = [r for r in rows if r.get("stage") == "online_capacity"]
        if cap_rows:
            cap_summary = aggregate_multiseed_capacity(cap_rows)
    return _plot_parallelism(rows, output_dir, fmt) + _plot_pdaf_vs_coloc(rows, output_dir, fmt) + _plot_comm(rows, output_dir, fmt) + _plot_capacity(cap_summary, output_dir, fmt)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=Path, default=None, help="Run dir containing current_results.csv")
    p.add_argument("--results-csv", type=Path, default=None)
    p.add_argument("--capacity-csv", type=Path, default=None)
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--format", choices=("png", "svg", "both"), default="png")
    args = p.parse_args(argv)
    _require_matplotlib()

    res_csv, cap_csv, out_dir = args.results_csv, args.capacity_csv, args.output_dir
    if args.run_dir is not None:
        rd = args.run_dir.resolve()
        if not rd.is_dir():
            p.error(f"--run-dir does not exist: {rd}")
        if res_csv is None:
            res_csv = next((rd / n for n in ("current_results.csv", "sweep_results.csv") if (rd / n).is_file()), None)
        # Recompute capacity summary from res_csv when present so a stale
        # online_capacity_summary.csv cannot override current_results.csv.
        if cap_csv is None and res_csv is None and (rd / "online_capacity_summary.csv").is_file():
            cap_csv = rd / "online_capacity_summary.csv"
        out_dir = out_dir or (rd / "figures")
    for label, path in (("--results-csv", res_csv), ("--capacity-csv", cap_csv)):
        if path is not None and not path.is_file():
            p.error(f"{label} does not exist: {path}")
    if res_csv is None and cap_csv is None:
        p.error("No results CSV found; provide an existing --run-dir, --results-csv, or --capacity-csv.")
    out_dir = out_dir or ((res_csv or cap_csv).resolve().parent / "figures")
    saved = generate_plots(results_csv=res_csv, capacity_csv=cap_csv, output_dir=out_dir, fmt=args.format)
    print(f"Generated {len(saved)} figure file(s) in {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
