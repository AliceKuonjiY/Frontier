"""Focused unit tests for Issue #13: pure H200 co-location baseline, multi-seed
steady-state capacity analysis, hardened metric/scheduler fields, resume safety,
and Linux plotting & path portability.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import importlib.util
import json
import math
import re
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = REPO_ROOT / "examples" / "run_experiments"
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

import capacity_analysis  # noqa: E402

_SPEC = importlib.util.spec_from_file_location("pdaf_run_experiments_repro", EXP_DIR / "run_pdaf_experiments.py")
runner = importlib.util.module_from_spec(_SPEC)
assert _SPEC and _SPEC.loader
sys.modules[_SPEC.name] = runner
_SPEC.loader.exec_module(runner)


def _ns(**overrides: object) -> argparse.Namespace:
    base = {"profile": "core", "stage": [], "name": [], "suite": None, "include_experimental": False, "capacity_requests": 2000}
    base.update(overrides)
    return argparse.Namespace(**base)


def _write_run(
    base: Path, *, num_req: int = 128, sys_arch: str = "pd-af-disaggregation", ttft: float = 20.0,
    prefill_vals: list[float] | None = None, extra_sys: dict[str, object] | None = None,
    run_cfg: dict[str, object] | None = None, req_rows: list[dict[str, object]] | None = None,
) -> None:
    base.mkdir(parents=True, exist_ok=True)
    system: dict[str, object] = {
        "simulation_metadata": {"total_requests": num_req, "completed_requests": num_req, "system_architecture": sys_arch},
        "ttft_statistics": {"mean": ttft, "p50": ttft, "p90": ttft, "p99": ttft},
        "tpot_statistics": {"mean": 8.0, "p50": 8.0, "p90": 8.0, "p99": 8.0},
        "request_e2e_time_statistics": {"mean": 520.0, "p90": 540.0, "max": 560.0},
        "throughput_metrics": {"total_duration_ms": 1200.0, "requests_per_second": 106.7, "tokens_per_second": 61440.0, "decode_tokens_per_second": 6826.7},
    }
    if extra_sys:
        system.update(extra_sys)
    (base / "system_metrics.json").write_text(json.dumps(system), encoding="utf-8")
    if run_cfg is not None:
        (base / "config.json").write_text(json.dumps(run_cfg), encoding="utf-8")
    if req_rows is None:
        vals = prefill_vals if prefill_vals is not None else [ttft]
        req_rows = [
            {
                "Request Id": i, "request_inter_arrival_delay": "" if i == 0 else 0.004,
                "prefill_e2e_time": v, "ttft": ttft, "ttft_kv_transfer": 0.2,
                "tpot": 8.0, "tpot_transfer": 0.15, "request_e2e_time": 520.0,
                "cluster_decode_attn_e2e_time": 100.0, "cluster_decode_ffn_e2e_time": 40.0, "request_num_decode_tokens": 64,
            }
            for i, v in enumerate(vals)
        ]
    with (base / "request_metrics.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(req_rows[0]))
        w.writeheader()
        w.writerows(req_rows)


def test_selections_colocation_and_pdaf_commands() -> None:
    assert (len(runner.select_configs(_ns(profile="smoke"))), len(runner.select_configs(_ns(profile="core"))),
            len(runner.select_configs(_ns(profile="full"))), len(runner.select_configs(_ns(suite="calibration8")))) == (5, 23, 25, 8)

    coloc = runner.select_configs(_ns(stage=["h200_colocated"]))
    assert {"h200_coloc_8x_tp1", "h200_coloc_4x_tp2", "h200_coloc_2x_tp4", "h200_coloc_1x_tp8",
            "h200_coloc_4x_tp2_bs8", "h200_coloc_16card_8x_tp2", "h200_coloc_16card_2x_tp8"} <= {c.name for c in coloc}
    for c in coloc:
        assert c.sys_arch == "co-location" and c.hpp2_total_cards == 0 and c.h200_total_cards in {8, 16}
        assert c.decode_cuda_graph_mode == "none" and c.cc_intra_node_bandwidth_gbps == 2984.0

    # Co-location honors Experiment bandwidth fields (not hardcoded) and live scheduler flags.
    bs8 = dataclasses.replace(next(c for c in coloc if c.name == "h200_coloc_4x_tp2_bs8"), cc_intra_node_bandwidth_gbps=1500.0)
    cmd = runner.build_command(bs8)
    assert cmd[cmd.index("--sys_arch") + 1] == "co-location"
    assert cmd[cmd.index("--replica_scheduler_config_type") + 1] == "vllm"
    assert cmd[cmd.index("--vllm_scheduler_config_batch_size_cap") + 1] == "8"
    assert cmd[cmd.index("--analytical_cc_backend_config_intra_node_bandwidth_gbps") + 1] == "1500.0"
    assert not any("decode_ffn" in tok for tok in cmd)

    v1_cmd = runner.build_command(dataclasses.replace(bs8, replica_scheduler_type="vllm_v1"))
    assert v1_cmd[v1_cmd.index("--replica_scheduler_config_type") + 1] == "vllm_v1"
    assert v1_cmd[v1_cmd.index("--vllm_v1_scheduler_config_max_tokens_in_batch") + 1] == "16384"

    # PD-AF omits dead top-level --vllm_v1_scheduler_config_* and does not pollute colocated metadata.
    pdaf = next(c for c in runner.build_all_configs() if c.name == "p4d4_tp2")
    assert pdaf.replica_scheduler_type == "" and pdaf.batch_size_cap == 0
    assert not any(tok.startswith("--vllm_v1_scheduler_config_") for tok in runner.build_command(pdaf))


def test_capacity_analysis_edge_cases_stationarity_ci_and_mixed_rejection(tmp_path: Path) -> None:
    cap = runner.select_configs(_ns(stage=["online_capacity"]))
    assert len(cap) == 20 and all(c.num_req == 2000 for c in cap)
    assert all(c.num_req == 64 for c in runner.select_configs(_ns(stage=["online_capacity"], capacity_requests=64)))

    # Reject non-finite or negative window bounds.
    for bad in ({"window_start_ms": -1.0}, {"window_end_ms": float("nan")}, {"window_start_ms": float("inf")}, {"warmup_fraction": float("nan")}):
        with pytest.raises(ValueError):
            capacity_analysis.SteadyStateWindowConfig(**bad)

    # Single sample => std and CI must be NaN (never fake 0.0); empty e2e must not crash _arrival_scale.
    s1 = capacity_analysis.summarize_samples([42.0])
    assert s1["mean"] == 42.0 and math.isnan(s1["std"]) and math.isnan(s1["ci95_half"])
    assert capacity_analysis.reconstruct_request_timeline(
        [{"Request Id": 0, "request_inter_arrival_delay": "", "request_e2e_time": ""},
         {"Request Id": 1, "request_inter_arrival_delay": 0.01, "request_e2e_time": ""}],
        total_duration_ms=100.0,
    ) == []

    # Stationary vs overloaded + exact t == t1 peak inclusion.
    st_rows = [{"Request Id": i, "request_inter_arrival_delay": "" if i == 0 else 0.010, "ttft": 10.0, "tpot": 2.0, "request_e2e_time": 50.0, "request_num_decode_tokens": 20} for i in range(200)]
    st = capacity_analysis.analyze_steady_state_requests(st_rows, offered_qps=100.0, total_duration_ms=199 * 10.0 + 50.0)
    assert st["is_stationary"] is True and st["window_request_count"] == 140 and abs(st["window_backlog_slope_req_per_s"]) < 1.0

    # Arrival landing right at t == window_end_ms=10.0 must be included in peak_inflight.
    edge_rows = [
        {"Request Id": 0, "arrived_at_ms": 0.0, "completed_at_ms": 20.0, "request_e2e_time": 20.0},
        {"Request Id": 1, "arrived_at_ms": 10.0, "completed_at_ms": 30.0, "request_e2e_time": 20.0},
    ]
    edge = capacity_analysis.analyze_steady_state_requests(
        edge_rows, offered_qps=100.0, window_config=capacity_analysis.SteadyStateWindowConfig(window_start_ms=0.0, window_end_ms=10.0)
    )
    assert edge["window_peak_inflight"] == 2.0

    ov_rows = [{"Request Id": i, "arrived_at_ms": i * 4.0, "completed_at_ms": 50.0 + i * 10.0, "ttft": 10.0, "tpot": 5.0, "request_e2e_time": 50.0 + i * 6.0, "request_num_decode_tokens": 64} for i in range(200)]
    ov = capacity_analysis.analyze_steady_state_requests(ov_rows, offered_qps=250.0, window_config=capacity_analysis.SteadyStateWindowConfig(window_start_ms=120.0, window_end_ms=680.0))
    assert ov["is_stationary"] is False and ov["window_completion_ratio"] == pytest.approx(0.40, abs=0.05) and ov["window_backlog_slope_req_per_s"] > 100.0

    # Reject mixed num_req within a group; verify zero-variance Welch & paired t-tests.
    sim_rows = [
        {"name": f"cap_{g}_s{s}", "stage": "online_capacity", "sys_arch": arch, "capacity_group": g,
         "h200_total_cards": 8, "hpp2_total_cards": 0 if arch == "co-location" else 8, "num_req": 2000, "qps": 250.0, "seed": s,
         "window_start_ms": 1200.0, "window_end_ms": 6800.0, "window_request_count": 1400, "window_ttft_mean_ms": 20.0,
         "window_tpot_mean_ms": 8.0, "window_e2e_mean_ms": base + s * 2.0, "window_e2e_p99_ms": base + 200.0,
         "window_achieved_completion_rps": 100.0, "window_completion_ratio": 0.40, "window_peak_inflight": 300.0,
         "window_backlog_slope_req_per_s": 145.0, "drain_duration_ms": 850.0, "is_stationary": False}
        for s in (1, 2, 3, 4, 5)
        for g, arch, base in (("p4d4_tp2", "pd-af-disaggregation", 500.0), ("h200_coloc_4x_tp2", "co-location", 960.0))
    ]
    agg = capacity_analysis.aggregate_multiseed_capacity(sim_rows)
    assert {r["capacity_group"]: r["window_e2e_mean_ms_mean"] for r in agg}["p4d4_tp2"] == pytest.approx(506.0)
    cmp_pair = capacity_analysis.compare_capacity_groups(sim_rows, "p4d4_tp2", "h200_coloc_4x_tp2")
    assert cmp_pair and cmp_pair["test_type"] == "paired_t" and cmp_pair["significant_at_005"]

    # Constant disjoint-seed Welch branch must return clean p=0.0/1.0 without NaN.
    const_rows = [
        {"capacity_group": "a", "seed": 1, "window_e2e_mean_ms": 100.0},
        {"capacity_group": "a", "seed": 2, "window_e2e_mean_ms": 100.0},
        {"capacity_group": "b", "seed": 3, "window_e2e_mean_ms": 200.0},
        {"capacity_group": "b", "seed": 4, "window_e2e_mean_ms": 200.0},
    ]
    cmp_welch = capacity_analysis.compare_capacity_groups(const_rows, "a", "b")
    assert cmp_welch and cmp_welch["test_type"] == "welch_t" and cmp_welch["p_value"] == 0.0

    mixed = [dict(sim_rows[0], num_req=50), sim_rows[2]]
    with pytest.raises(ValueError, match="num_req"):
        capacity_analysis.aggregate_multiseed_capacity(mixed)

    cap_csv = tmp_path / "online_capacity_summary.csv"
    capacity_analysis.export_online_capacity_csv(agg, cap_csv)
    assert len(list(csv.DictReader(cap_csv.open(encoding="utf-8")))) == 2


def test_resume_rejects_mismatched_capacity_requests_and_refreshes_window(tmp_path: Path) -> None:
    exp_50 = next(c for c in runner.build_all_configs(capacity_requests=50) if c.name == "cap_p4d4_tp2_qps250_seed1")
    exp_2000 = next(c for c in runner.build_all_configs(capacity_requests=2000) if c.name == "cap_p4d4_tp2_qps250_seed1")

    cached_50_row = {
        "name": exp_50.name, "num_req": "50", "completed_requests": "50", "sys_arch": exp_50.sys_arch,
        "qps": "250.0", "seed": "1", "config_fingerprint": runner.config_fingerprint(exp_50),
        "total_duration_ms": "300.0", "request_time_scale": "1.0",
        "steady_window_fingerprint": capacity_analysis.SteadyStateWindowConfig().fingerprint(),
    }
    assert runner.row_matches_experiment(cached_50_row, exp_50, runner.config_fingerprint(exp_50))
    assert not runner.row_matches_experiment(cached_50_row, exp_2000, runner.config_fingerprint(exp_2000))

    # Changing --steady-window-* recomputes window stats from published request_metrics.csv.
    pub = tmp_path / exp_50.name
    pub.mkdir()
    with (pub / "request_metrics.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["Request Id", "arrived_at_ms", "completed_at_ms", "ttft", "tpot", "request_e2e_time", "request_num_decode_tokens"])
        w.writeheader()
        for i in range(50):
            w.writerow({"Request Id": i, "arrived_at_ms": i * 4.0, "completed_at_ms": i * 4.0 + 40.0, "ttft": 10.0, "tpot": 2.0, "request_e2e_time": 40.0, "request_num_decode_tokens": 64})
    new_win = capacity_analysis.SteadyStateWindowConfig(window_start_ms=40.0, window_end_ms=160.0)
    refreshed = runner.refresh_row_steady_window(cached_50_row, exp_50, new_win, tmp_path)
    assert refreshed is not None
    assert refreshed["window_start_ms"] == pytest.approx(40.0) and refreshed["window_end_ms"] == pytest.approx(160.0)
    assert refreshed["steady_window_fingerprint"] == new_win.fingerprint()


def test_metrics_hardening_prefill_util_and_effective_max_tokens(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pdaf = next(c for c in runner.build_all_configs() if c.name == "p4d4_tp2")
    coloc = next(c for c in runner.build_all_configs() if c.name == "h200_coloc_4x_tp2")
    monkeypatch.setattr(runner, "METRICS_ROOT", tmp_path)

    _write_run(
        tmp_path / pdaf.name,
        run_cfg={"cluster_config": {"prefill_replica_scheduler_config_type": "vllm_v1", "prefill_replica_scheduler_config_max_tokens_in_batch": None,
                                    "decode_attn_replica_scheduler_config_type": "vllm_v1", "decode_attn_replica_scheduler_config_max_tokens_in_batch": None,
                                    "replica_scheduler_config": {"name": "sarathi"}}},
    )
    row = runner.extract_metrics(pdaf)
    assert row and row["effective_prefill_max_tokens"] == 16384 and row["effective_decode_attn_max_tokens"] == 16384
    assert math.isnan(row["effective_colocated_max_tokens"]) and math.isnan(row["prefill_util"])

    # Co-location: prefill_e2e falls back directly to ttft (same physical quantity),
    # PD-AF-only effective_prefill/decode_attn stay NaN, effective_colocated resolves 8192.
    _write_run(
        tmp_path / coloc.name, sys_arch="co-location", ttft=17.5, prefill_vals=[0.0],
        extra_sys={"effective_replica_scheduler_configs": {"MONOLITHIC": {"max_tokens_in_batch": 8192}},
                   "cluster_utilization": {"MONOLITHIC": {"avg_memory_usage_percent": 45.0}, "PREFILL": {"mean": True}}},
    )
    crow = runner.extract_metrics(coloc)
    assert crow and crow["effective_colocated_max_tokens"] == 8192
    assert math.isnan(crow["effective_prefill_max_tokens"]) and math.isnan(crow["effective_decode_attn_max_tokens"])
    assert crow["prefill_e2e_mean_ms"] == pytest.approx(17.5)
    assert crow["colocated_util"] == pytest.approx(0.45) and math.isnan(crow["prefill_util"])

    _write_run(tmp_path / pdaf.name, ttft=20.0, req_rows=[{"Request Id": 0, "prefill_e2e_time": 0.0}])
    with pytest.raises(runner.IncompleteRunError, match="prefill_e2e_mean_ms"):
        runner.extract_metrics(pdaf)


def _sample_report_rows() -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    rows: list[dict[str, object]] = [
        {"name": "p4d4_tp2", "stage": "parallelism", "sys_arch": "pd-af-disaggregation", "p_rep": 2, "p_tp": 2, "d_rep": 2, "d_tp": 2, "af_mb": 1, "h200_total_cards": 8, "hpp2_total_cards": 8, "ttft_mean_ms": 21.5, "tpot_mean_ms": 8.25, "e2e_mean_ms": 541.3, "decode_tokens_per_second": 6118.0, "decode_tps_per_gpu": 764.8, "run_fingerprint": "f1"},
        {"name": "p4d4_tp2_af2", "stage": "parallelism", "sys_arch": "pd-af-disaggregation", "p_rep": 2, "p_tp": 2, "d_rep": 2, "d_tp": 2, "af_mb": 2, "h200_total_cards": 8, "hpp2_total_cards": 8, "ttft_mean_ms": 21.5, "tpot_mean_ms": 11.4, "e2e_mean_ms": 740.0, "decode_tokens_per_second": 4800.0, "decode_tps_per_gpu": 600.0, "run_fingerprint": "f2"},
        {"name": "h200_coloc_4x_tp2", "stage": "h200_colocated", "sys_arch": "co-location", "p_rep": 4, "p_tp": 2, "d_rep": 0, "d_tp": 0, "af_mb": 1, "batch_size_cap": 128, "replica_scheduler_type": "vllm", "h200_total_cards": 8, "hpp2_total_cards": 0, "ttft_mean_ms": 17.35, "tpot_mean_ms": 15.05, "e2e_mean_ms": 965.5, "prefill_e2e_mean_ms": 17.35, "decode_tokens_per_second": 6525.0, "decode_tps_per_gpu": 815.6, "run_fingerprint": "f3"},
        {"name": "m2n_hostbounce_144_lat0us", "stage": "comm_m2n", "m2n_bw_gbps": 144.0, "m2n_latency_ms": 0.0, "m2n_total_ms": 165.0, "tpot_mean_ms": 8.25, "e2e_mean_ms": 541.3, "decode_tokens_per_second": 6118.0, "run_fingerprint": "f4"},
        {"name": "ar_superlink_ring_lat0us", "stage": "comm_allreduce", "cc_intra_node_bandwidth_gbps": 144.0, "cc_latency_us": 0.0, "af_ffn_active_ms": 726.7, "tpot_mean_ms": 8.25, "e2e_mean_ms": 541.3, "decode_tokens_per_second": 6118.0, "run_fingerprint": "f5"},
    ]
    cap_summary: list[dict[str, object]] = [{
        "capacity_group": "p4d4_tp2", "sys_arch": "pd-af-disaggregation", "n_seeds": 5, "requests_per_seed": 2000,
        "window_start_ms_mean": 1200.0, "window_end_ms_mean": 6800.0, "window_ttft_mean_ms_mean": 21.5, "window_ttft_mean_ms_ci95_half": 0.4,
        "window_tpot_mean_ms_mean": 8.25, "window_tpot_mean_ms_ci95_half": 0.12, "window_e2e_mean_ms_mean": 541.3, "window_e2e_mean_ms_ci95_half": 8.5,
        "window_e2e_p99_ms_mean": 885.0, "window_achieved_completion_rps_mean": 96.0, "window_completion_ratio_mean": 0.384,
        "window_completion_ratio_ci95_half": 0.01, "window_peak_inflight_mean": 310.0, "window_backlog_slope_req_per_s_mean": 152.0,
        "window_backlog_slope_req_per_s_ci95_half": 4.2, "drain_duration_ms_mean": 870.0, "stationary_seeds": 0,
    }]
    return rows, cap_summary


def test_linux_portability_and_summary(tmp_path: Path) -> None:
    pattern = re.compile(r"([A-Za-z]:\\|/data/ycfeng|/home/|C:/|E:/|D:/|Users\\)")
    for d in (EXP_DIR, REPO_ROOT / "tests" / "performance" / "qwen3_4b_pdaf"):
        for f in d.rglob("*"):
            if f.is_file() and "__pycache__" not in f.parts and f.suffix in {".py", ".sh", ".md", ".csv"}:
                assert not pattern.search(f.read_text(encoding="utf-8", errors="replace")), f"Hardcoded path in {f}"

    rows, cap_summary = _sample_report_rows()
    sum_md = tmp_path / "summary.md"
    runner.write_summary(rows, sum_md, {"valid_current_names": [r["name"] for r in rows], "invalid_current_names": [], "pending": [], "git": {}}, [], capacity_summary=cap_summary)
    text = sum_md.read_text(encoding="utf-8")
    assert "纯 H200 Co-location 端到端基线" in text and "PD-AF + HPP2 vs 纯 H200 Co-location 端到端对比" in text and "多种子在线容量与稳态窗口分析" in text


def test_headless_plot_generation(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    import generate_report_plots

    rows, cap_summary = _sample_report_rows()
    res_csv, cap_csv = tmp_path / "current_results.csv", tmp_path / "online_capacity_summary.csv"
    runner.save_csv(rows, res_csv)
    capacity_analysis.export_online_capacity_csv(cap_summary, cap_csv)
    figs = generate_report_plots.generate_plots(results_csv=res_csv, capacity_csv=cap_csv, output_dir=tmp_path / "figures")
    assert len(figs) == 4 and all(p.is_file() and p.stat().st_size > 5000 for p in figs)
    with pytest.raises(SystemExit) as exc:
        generate_report_plots.main(["--run-dir", str(tmp_path / "nonexistent_dir")])
    assert exc.value.code != 0


def test_explicit_window_out_of_arrival_range_and_group_guards() -> None:
    # Arrivals span [100.0, 896.0], completions extend into drain up to 2096.0.
    reqs = [
        {"Request Id": i, "arrived_at_ms": 100.0 + i * 4.0, "completed_at_ms": 150.0 + i * 10.0,
         "ttft": 10.0, "tpot": 5.0, "request_e2e_time": 50.0 + i * 6.0, "request_num_decode_tokens": 64}
        for i in range(200)
    ]
    # window_end_ms > a_max (896.0) would contaminate rate/slope with drain phase => invalid.
    past_end = capacity_analysis.analyze_steady_state_requests(
        reqs, offered_qps=250.0,
        window_config=capacity_analysis.SteadyStateWindowConfig(window_start_ms=200.0, window_end_ms=1500.0),
    )
    assert past_end["steady_window_valid"] is False
    assert past_end["steady_window_status"] == "out_of_arrival_range"
    assert past_end["is_stationary"] is False
    assert math.isnan(past_end["window_completion_ratio"]) and math.isnan(past_end["window_backlog_slope_req_per_s"])

    # window_start_ms < a_min (100.0) => invalid.
    before_start = capacity_analysis.analyze_steady_state_requests(
        reqs, offered_qps=250.0,
        window_config=capacity_analysis.SteadyStateWindowConfig(window_start_ms=50.0, window_end_ms=500.0),
    )
    assert before_start["steady_window_valid"] is False and before_start["steady_window_status"] == "out_of_arrival_range"

    # Valid window strictly inside [a_min, a_max].
    valid = capacity_analysis.analyze_steady_state_requests(
        reqs, offered_qps=250.0,
        window_config=capacity_analysis.SteadyStateWindowConfig(window_start_ms=200.0, window_end_ms=700.0),
    )
    assert valid["steady_window_valid"] is True and valid["steady_window_status"] == "ok"

    # Invalid-window seed must be excluded from multi-seed summary and significance tests.
    fp = capacity_analysis.SteadyStateWindowConfig(window_start_ms=200.0, window_end_ms=700.0).fingerprint()
    rows: list[dict[str, object]] = []
    for s in (1, 2, 3, 4, 5):
        rows.append({
            "name": f"cap_p4d4_tp2_qps250_seed{s}", "stage": "online_capacity", "sys_arch": "pd-af-disaggregation",
            "capacity_group": "p4d4_tp2", "h200_total_cards": 8, "hpp2_total_cards": 8, "num_req": 200, "qps": 250.0, "seed": s,
            "steady_window_fingerprint": fp, "steady_window_valid": s != 5,
            "steady_window_status": "ok" if s != 5 else "out_of_arrival_range",
            "window_start_ms": 200.0 if s != 5 else float("nan"), "window_end_ms": 700.0 if s != 5 else float("nan"),
            "window_request_count": 125 if s != 5 else 0, "window_e2e_mean_ms": 500.0 + s * 10.0 if s != 5 else float("nan"),
            "drain_duration_ms": 9999.0 if s == 5 else 500.0, "is_stationary": False,
        })
        rows.append({
            "name": f"cap_h200_coloc_4x_tp2_qps250_seed{s}", "stage": "online_capacity", "sys_arch": "co-location",
            "capacity_group": "h200_coloc_4x_tp2", "h200_total_cards": 8, "hpp2_total_cards": 0, "num_req": 200, "qps": 250.0, "seed": s,
            "steady_window_fingerprint": fp, "steady_window_valid": True, "steady_window_status": "ok",
            "window_start_ms": 200.0, "window_end_ms": 700.0, "window_request_count": 125,
            "window_e2e_mean_ms": 900.0 + s * 10.0, "drain_duration_ms": 800.0, "is_stationary": False,
        })
    agg = {r["capacity_group"]: r for r in capacity_analysis.aggregate_multiseed_capacity(rows)}
    assert agg["p4d4_tp2"]["n_seeds"] == 4 and agg["p4d4_tp2"]["seeds"] == "1,2,3,4"
    assert agg["p4d4_tp2"]["excluded_invalid_window_seeds"] == 1
    assert agg["p4d4_tp2"]["drain_duration_ms_mean"] == pytest.approx(500.0)
    cmp_drain = capacity_analysis.compare_capacity_groups(rows, "p4d4_tp2", "h200_coloc_4x_tp2", metric="drain_duration_ms")
    assert cmp_drain is not None and cmp_drain["n_samples"] == 4 and cmp_drain["baseline_mean"] == pytest.approx(500.0)

    # All seeds invalid => group excluded (no bogus all_stationary=True).
    all_bad = [dict(r, steady_window_valid=False, steady_window_status="out_of_arrival_range") for r in rows[:5]]
    assert capacity_analysis.aggregate_multiseed_capacity(all_bad) == []

    # Reject duplicate seeds, missing seeds, and mismatched steady_window_fingerprint.
    with pytest.raises(ValueError, match="Duplicate seed"):
        capacity_analysis.aggregate_multiseed_capacity([rows[0], dict(rows[0])])
    with pytest.raises(ValueError, match="seed"):
        capacity_analysis.aggregate_multiseed_capacity([dict(rows[0], seed="")])
    with pytest.raises(ValueError, match="steady_window_fingerprint"):
        capacity_analysis.aggregate_multiseed_capacity([rows[0], dict(rows[2], steady_window_fingerprint='{"other":1}')])


def test_cross_stage_resume_preserves_custom_capacity_requests_and_cleans_stale_summary(tmp_path: Path) -> None:
    cfgs_200 = runner.build_all_configs(capacity_requests=200)
    cap_200 = [c for c in cfgs_200 if c.stage == "online_capacity"]
    rows_by_name = {
        c.name: {
            "name": c.name, "stage": c.stage, "capacity_group": c.capacity_group, "sys_arch": c.sys_arch,
            "h200_total_cards": c.h200_total_cards, "hpp2_total_cards": c.hpp2_total_cards,
            "num_req": str(c.num_req), "completed_requests": str(c.num_req), "qps": str(c.qps), "seed": str(c.seed),
            "config_fingerprint": runner.config_fingerprint(c),
            "window_start_ms": "100.0", "window_end_ms": "600.0", "window_e2e_mean_ms": "500.0",
            "steady_window_valid": "True", "steady_window_status": "ok", "is_stationary": "False",
        }
        for c in cap_200
    }

    # Appending another stage without --capacity-requests must preserve all 200-req capacity rows.
    all_default = runner.build_all_configs(capacity_requests=2000)
    selected_other = [c for c in all_default if c.stage == "comm_m2n"]
    resolved = runner.resolve_validation_configs(all_default, selected_other, rows_by_name, capacity_requests_explicit=False)
    for c in cap_200:
        exp_v = resolved[c.name]
        assert exp_v.num_req == 200
        assert runner.row_matches_experiment(rows_by_name[c.name], exp_v, expected_config_fp=runner.config_fingerprint(exp_v))

    # Selecting one capacity seed at default 2000 invalidates its entire group (preventing mixed num_req),
    # while preserving unselected groups at 200.
    selected_one_cap = [next(c for c in all_default if c.name == "cap_p4d4_tp2_qps250_seed1")]
    resolved_partial = runner.resolve_validation_configs(all_default, selected_one_cap, rows_by_name, capacity_requests_explicit=False)
    for c in cap_200:
        expected_n = 2000 if c.capacity_group == "p4d4_tp2" else 200
        assert resolved_partial[c.name].num_req == expected_n

    # Explicitly passing --capacity-requests overrides unselected groups too.
    all_64 = runner.build_all_configs(capacity_requests=64)
    resolved_explicit = runner.resolve_validation_configs(all_64, selected_other, rows_by_name, capacity_requests_explicit=True)
    assert all(resolved_explicit[c.name].num_req == 64 for c in cap_200)

    # Corrupted mixed num_req in an unselected group is not preserved.
    corrupt_rows = dict(rows_by_name)
    corrupt_rows["cap_p4d4_tp2_qps250_seed1"] = dict(corrupt_rows["cap_p4d4_tp2_qps250_seed1"], num_req="64")
    resolved_corrupt = runner.resolve_validation_configs(all_default, selected_other, corrupt_rows, capacity_requests_explicit=False)
    assert resolved_corrupt["cap_p4d4_tp2_qps250_seed1"].num_req == 2000
    assert resolved_corrupt["cap_p4d4_tp2_qps250_seed2"].num_req == 2000
    assert resolved_corrupt["cap_p4d4_tp1_qps250_seed1"].num_req == 200

    # Stale online_capacity_summary.csv must be removed when current capacity rows become empty.
    cap_csv = tmp_path / "online_capacity_summary.csv"
    summary = runner.publish_capacity_summary(list(rows_by_name.values()), cap_csv)
    assert len(summary) == 4 and cap_csv.is_file()
    empty_summary = runner.publish_capacity_summary([], cap_csv)
    assert empty_summary == [] and not cap_csv.exists()


def test_plot_deduplication_stale_summary_guard_and_default_outdir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import generate_report_plots

    # Append-only sweep_results.csv with repeated --force attempts and updated num_req (32 -> 64).
    sweep_rows = [
        {"name": "cap_p4d4_tp2_qps250_seed1", "stage": "online_capacity", "capacity_group": "p4d4_tp2",
         "sys_arch": "pd-af-disaggregation", "h200_total_cards": 8, "hpp2_total_cards": 8,
         "num_req": 32, "qps": 250.0, "seed": 1, "window_start_ms": 10.0, "window_end_ms": 80.0,
         "window_e2e_mean_ms": 999.0, "steady_window_valid": True, "is_stationary": False},
        {"name": "cap_p4d4_tp2_qps250_seed1", "stage": "online_capacity", "capacity_group": "p4d4_tp2",
         "sys_arch": "pd-af-disaggregation", "h200_total_cards": 8, "hpp2_total_cards": 8,
         "num_req": 64, "qps": 250.0, "seed": 1, "window_start_ms": 20.0, "window_end_ms": 160.0,
         "window_e2e_mean_ms": 510.0, "steady_window_valid": True, "is_stationary": False},
        {"name": "cap_p4d4_tp2_qps250_seed2", "stage": "online_capacity", "capacity_group": "p4d4_tp2",
         "sys_arch": "pd-af-disaggregation", "h200_total_cards": 8, "hpp2_total_cards": 8,
         "num_req": 64, "qps": 250.0, "seed": 2, "window_start_ms": 20.0, "window_end_ms": 160.0,
         "window_e2e_mean_ms": 530.0, "steady_window_valid": True, "is_stationary": False},
        {"name": "p4d4_tp2", "stage": "parallelism", "e2e_mean_ms": 900.0},
        {"name": "p4d4_tp2", "stage": "parallelism", "e2e_mean_ms": 540.0},
    ]
    deduped = generate_report_plots._dedupe_latest_by_name(sweep_rows)
    assert len(deduped) == 3
    assert {r["name"]: r["e2e_mean_ms"] for r in deduped if r["stage"] == "parallelism"} == {"p4d4_tp2": 540.0}
    cap_agg = capacity_analysis.aggregate_multiseed_capacity([r for r in deduped if r["stage"] == "online_capacity"])
    assert len(cap_agg) == 1 and cap_agg[0]["n_seeds"] == 2 and cap_agg[0]["requests_per_seed"] == 64
    assert cap_agg[0]["window_e2e_mean_ms_mean"] == pytest.approx(520.0)

    # --run-dir with current_results.csv (no capacity rows) must NOT load a stale online_capacity_summary.csv;
    # --results-csv without --output-dir must resolve out_dir before printing.
    rows, cap_summary = _sample_report_rows()
    run_dir = tmp_path / "run_stale"
    run_dir.mkdir()
    res_csv = run_dir / "current_results.csv"
    stale_cap_csv = run_dir / "online_capacity_summary.csv"
    runner.save_csv(rows, res_csv)
    capacity_analysis.export_online_capacity_csv(cap_summary, stale_cap_csv)

    calls: list[dict[str, object]] = []
    monkeypatch.setattr(generate_report_plots, "_require_matplotlib", lambda: None)

    def _fake_generate_plots(*, results_csv, capacity_csv, output_dir, fmt):
        calls.append({"results_csv": results_csv, "capacity_csv": capacity_csv, "output_dir": output_dir, "fmt": fmt})
        return []

    monkeypatch.setattr(generate_report_plots, "generate_plots", _fake_generate_plots)
    assert generate_report_plots.main(["--run-dir", str(run_dir)]) == 0
    assert calls[-1]["results_csv"] == res_csv.resolve()
    assert calls[-1]["capacity_csv"] is None
    assert calls[-1]["output_dir"] == (run_dir / "figures").resolve()

    # Without --run-dir or --output-dir, out_dir is resolved before printing (never "in None").
    import io
    buf = io.StringIO()
    monkeypatch.setattr(sys, "stdout", buf)
    assert generate_report_plots.main(["--results-csv", str(res_csv)]) == 0
    out_text = buf.getvalue()
    assert "in None" not in out_text and str((res_csv.resolve().parent / "figures")) in out_text

    # --run-dir containing only online_capacity_summary.csv still loads it.
    cap_only_dir = tmp_path / "cap_only"
    cap_only_dir.mkdir()
    only_cap_csv = cap_only_dir / "online_capacity_summary.csv"
    capacity_analysis.export_online_capacity_csv(cap_summary, only_cap_csv)
    assert generate_report_plots.main(["--run-dir", str(cap_only_dir)]) == 0
    assert calls[-1]["results_csv"] is None and calls[-1]["capacity_csv"] == only_cap_csv.resolve()


def test_main_cross_stage_resume_and_stale_capacity_summary_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for attr in ("OUT_ROOT", "METRICS_ROOT", "ATTEMPTS_ROOT", "RESULTS_CSV"):
        monkeypatch.setattr(runner, attr, getattr(runner, attr))
    run_dir = tmp_path / "run_e2e"
    fake_source = {"git_head": "abc123", "source_diff_hash": "0" * 16}
    monkeypatch.setattr(runner, "preflight", lambda *a, **kw: None)
    monkeypatch.setattr(runner, "git_info", lambda **kw: {"head": "abc123", "short_head": "abc123", "branch": "qwen3-4b-pd-af-simulator", "dirty": False})
    monkeypatch.setattr(runner, "current_source", lambda *a, **kw: fake_source)
    monkeypatch.setattr(runner, "resolve_predictor_cache", lambda out, create=True: out / "cache")

    fail_all = False

    def _fake_run_one(exp, timeout_s, source, run_fp, output_dir, training_threads=1, cache_dir=None, window_config=None):
        if fail_all:
            return exp.name, None, "simulated failure", 0.1
        attempt_dir = output_dir / "attempts" / f"{exp.name}_{exp.num_req}" / "metrics"
        published_dir = runner.METRICS_ROOT / exp.name
        req_rows = [
            {
                "Request Id": i, "arrived_at_ms": i * 4.0, "completed_at_ms": i * 4.0 + 40.0,
                "prefill_e2e_time": 10.0, "ttft": 10.0, "ttft_kv_transfer": 0.2,
                "tpot": 2.0, "tpot_transfer": 0.1, "request_e2e_time": 40.0,
                "cluster_decode_attn_e2e_time": 20.0, "cluster_decode_ffn_e2e_time": 10.0,
                "request_num_decode_tokens": 64,
            }
            for i in range(exp.num_req)
        ]
        _write_run(attempt_dir / exp.name, num_req=exp.num_req, sys_arch=exp.sys_arch, ttft=10.0, req_rows=req_rows)
        row = runner.extract_metrics(exp, metrics_root=attempt_dir, window_config=window_config)
        assert row is not None
        row.update({
            "metrics_dir": str(attempt_dir / exp.name),
            "published_dir": str(published_dir),
            "config_fingerprint": runner.config_fingerprint(exp),
            "run_fingerprint": run_fp,
        })
        return exp.name, row, None, 0.1

    monkeypatch.setattr(runner, "run_one", _fake_run_one)

    # 1) Run 2 seeds of online_capacity at custom --capacity-requests 64.
    monkeypatch.setattr(
        sys, "argv",
        ["run_pdaf_experiments.py", "--name", "cap_p4d4_tp2_qps250_seed1", "--name", "cap_p4d4_tp2_qps250_seed2",
         "--capacity-requests", "64", "--output-dir", str(run_dir), "--workers", "1"],
    )
    assert runner.main() == 0
    cap_csv = run_dir / "online_capacity_summary.csv"
    assert cap_csv.is_file()
    with cap_csv.open(encoding="utf-8", newline="") as f:
        cap_rows = list(csv.DictReader(f))
    assert len(cap_rows) == 1 and int(cap_rows[0]["requests_per_seed"]) == 64 and int(cap_rows[0]["n_seeds"]) == 2

    # 2) Append another stage without passing --capacity-requests: custom 64-req capacity rows must remain intact!
    monkeypatch.setattr(
        sys, "argv",
        ["run_pdaf_experiments.py", "--name", "m2n_hostbounce_144_lat0us", "--output-dir", str(run_dir), "--workers", "1"],
    )
    assert runner.main() == 0
    with (run_dir / "current_results.csv").open(encoding="utf-8", newline="") as f:
        cur_names = {r["name"] for r in csv.DictReader(f)}
    assert {"cap_p4d4_tp2_qps250_seed1", "cap_p4d4_tp2_qps250_seed2", "m2n_hostbounce_144_lat0us"} <= cur_names
    assert cap_csv.is_file()
    assert (run_dir / "outputs" / "qwen3_4b" / "offline_batch" / "cap_p4d4_tp2_qps250_seed1" / "system_metrics.json").is_file()

    # 3) Switch --capacity-requests 64 -> 128 and fail before any seed succeeds: stale online_capacity_summary.csv must be removed!
    fail_all = True
    monkeypatch.setattr(
        sys, "argv",
        ["run_pdaf_experiments.py", "--name", "cap_p4d4_tp2_qps250_seed1", "--name", "cap_p4d4_tp2_qps250_seed2",
         "--capacity-requests", "128", "--output-dir", str(run_dir), "--workers", "1"],
    )
    assert runner.main() == 1
    assert not cap_csv.exists()
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["online_capacity_summary_csv"] is None
    with (run_dir / "current_results.csv").open(encoding="utf-8", newline="") as f:
        cur_names_after = {r["name"] for r in csv.DictReader(f)}
    assert cur_names_after == {"m2n_hostbounce_144_lat0us"}
