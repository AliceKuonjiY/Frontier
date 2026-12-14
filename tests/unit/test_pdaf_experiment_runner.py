"""Regression tests for examples/run_experiments/run_pdaf_experiments.py."""

from __future__ import annotations

import concurrent.futures
import csv
import dataclasses
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from frontier.cc_backend.backends.analytical_cc_backend import AnalyticalCCBackend
from frontier.cc_backend.cc_backend_config import AnalyticalCCBackendConfig
from frontier.types import ClusterType

RUNNER_PATH = (
    Path(__file__).resolve().parents[2]
    / "examples"
    / "run_experiments"
    / "run_pdaf_experiments.py"
)
_SPEC = importlib.util.spec_from_file_location("pdaf_run_experiments", RUNNER_PATH)
runner = importlib.util.module_from_spec(_SPEC)
assert _SPEC and _SPEC.loader
sys.modules[_SPEC.name] = runner
_SPEC.loader.exec_module(runner)


def _experiment(name: str = "p4d4_tp2") -> runner.Experiment:
    return next(c for c in runner.build_all_configs() if c.name == name)


def _source() -> dict[str, object]:
    return {
        "source_commit": "a" * 40,
        "source_short_commit": "a" * 7,
        "source_branch": "main",
        "source_dirty": False,
        "source_status_hash": "0" * 16,
        "source_diff_hash": "1" * 16,
        "source_untracked_hash": "2" * 16,
    }


def test_save_csv_is_atomic_and_publishes_header_only_on_empty(tmp_path: Path) -> None:
    path = tmp_path / "sweep.csv"
    runner.save_csv([{"name": "x", "value": 1.0}], path)
    assert next(csv.reader(path.open())) == ["name", "value"]

    runner.save_csv([], path)
    assert next(csv.reader(path.open())) == ["name", "value"]
    assert list(tmp_path.glob(".*.tmp")) == []


def test_fingerprints_change_with_config_and_source() -> None:
    exp = _experiment()
    source = _source()
    config_fp = runner.config_fingerprint(exp)
    run_fp = runner.run_fingerprint(exp, source)

    assert config_fp == runner.config_fingerprint(exp)
    assert run_fp == runner.run_fingerprint(exp, source)
    assert config_fp != runner.config_fingerprint(dataclasses.replace(exp, af_mb=2))
    assert run_fp != runner.run_fingerprint(exp, {**source, "source_diff_hash": "3" * 16})
    assert run_fp != runner.run_fingerprint(
        exp, {**source, "source_environment_fingerprint": "4" * 16}
    )


@pytest.mark.parametrize(
    ("request_scale", "expected_scale"),
    [(1.0, 1.0), (0.001, 1000.0)],
)
def test_extract_metrics_converts_request_times_to_ms(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    request_scale: float,
    expected_scale: float,
) -> None:
    exp = _experiment("p4d4_tp2")
    base = tmp_path / exp.name
    base.mkdir()
    system = {
        "simulation_metadata": {"total_requests": 128, "completed_requests": 128},
        "ttft_statistics": {"mean": 21.3, "p50": 21.3, "p90": 21.3, "p99": 21.3},
        "tpot_statistics": {"mean": 1.7, "p50": 1.7, "p90": 1.7, "p99": 1.7},
        "request_e2e_time_statistics": {
            "mean": 128.6,
            "p90": 128.6,
            "max": 128.6,
        },
        "throughput_metrics": {
            "total_duration_ms": 128.6,
            "requests_per_second": 62.2,
            "tokens_per_second": 35818.0,
            "decode_tokens_per_second": 3979.8,
        },
    }
    (base / "system_metrics.json").write_text(json.dumps(system))
    (base / "request_metrics.csv").write_text(
        "Request Id,prefill_e2e_time,cluster_decode_attn_e2e_time,"
        "cluster_decode_ffn_e2e_time,ttft_kv_transfer,tpot_transfer\n"
        f"0,{21.3 * request_scale},{10.0 * request_scale},"
        f"{2.0 * request_scale},{0.2 * request_scale},{0.1 * request_scale}\n"
    )
    monkeypatch.setattr(runner, "METRICS_ROOT", tmp_path)

    row = runner.extract_metrics(exp)
    assert row is not None
    assert row["request_time_scale"] == expected_scale
    assert row["prefill_e2e_mean_ms"] == pytest.approx(21.3)
    assert row["decode_attn_e2e_mean_ms"] == pytest.approx(10.0)
    assert row["decode_ffn_e2e_mean_ms"] == pytest.approx(2.0)
    assert row["ttft_kv_transfer_mean_ms"] == pytest.approx(0.2)
    assert row["tpot_transfer_mean_ms"] == pytest.approx(0.1)


def test_extract_metrics_rejects_incomplete_requests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    exp = _experiment("p4d4_tp2")
    base = tmp_path / exp.name
    base.mkdir()
    (base / "system_metrics.json").write_text(
        json.dumps(
            {
                "simulation_metadata": {
                    "total_requests": 128,
                    "completed_requests": 127,
                }
            }
        )
    )
    (base / "request_metrics.csv").write_text("Request Id\n")
    monkeypatch.setattr(runner, "METRICS_ROOT", tmp_path)

    with pytest.raises(runner.IncompleteRunError, match="completed 127/128"):
        runner.extract_metrics(exp)


def test_extract_metrics_rejects_error_statistics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    exp = _experiment("p4d4_tp2")
    base = tmp_path / exp.name
    base.mkdir()
    (base / "system_metrics.json").write_text(
        json.dumps(
            {
                "simulation_metadata": {
                    "total_requests": 128,
                    "completed_requests": 128,
                },
                "ttft_statistics": {"error": "no samples"},
            }
        )
    )
    (base / "request_metrics.csv").write_text("Request Id\n")
    monkeypatch.setattr(runner, "METRICS_ROOT", tmp_path)
    with pytest.raises(runner.IncompleteRunError, match="ttft_statistics error"):
        runner.extract_metrics(exp)


def test_preflight_rejects_missing_streamed_cpu_overhead_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / ".git").mkdir()
    (tmp_path / "frontier").mkdir()
    (tmp_path / "frontier" / "main.py").write_text("")
    for rel in runner.REQUIRED_DATA:
        target = tmp_path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("")

    monkeypatch.setattr(runner, "REPO_ROOT", tmp_path)
    exp = _experiment("mem_stream3_p4d4_tp2")
    with pytest.raises(SystemExit):
        runner.preflight("core", {exp.stage}, [exp])


def test_git_info_excludes_output_dir_from_status_and_diff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(
        ["git", "-c", "user.email=t@example.com", "-c", "user.name=t", "commit", "--allow-empty", "-qm", "base"],
        cwd=repo,
        check=True,
    )
    tracked = repo / "src" / "tracked.py"
    tracked.parent.mkdir()
    tracked.write_text("x = 1\n")
    subprocess.run(["git", "add", "src/tracked.py"], cwd=repo, check=True)
    subprocess.run(
        ["git", "-c", "user.email=t@example.com", "-c", "user.name=t", "commit", "-qm", "source"],
        cwd=repo,
        check=True,
    )

    monkeypatch.setattr(runner, "REPO_ROOT", repo)
    baseline = runner.git_info()
    assert baseline["status_porcelain"] == ""

    out = repo / "src" / "out"
    out.mkdir()
    (out / "manifest.json").write_text("{}")
    filtered = runner.git_info(exclude_paths=[out])
    assert filtered["status_porcelain"] == ""
    assert filtered["diff_hash"] == baseline["diff_hash"]
    assert filtered["untracked_hash"] == baseline["untracked_hash"]


def test_runtime_dependency_preflight_includes_plotly() -> None:
    assert "plotly" in runner.RUNTIME_MODULES
    assert "ddsketch" in runner.RUNTIME_MODULES


def test_predictor_cache_prefers_output_then_shared(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    shared = repo / "cache"
    shared.mkdir(parents=True)
    (shared / "shared.pkl").write_text("shared")
    monkeypatch.setattr(runner, "REPO_ROOT", repo)

    out = tmp_path / "run"
    assert runner.resolve_predictor_cache(out, create=False) == shared

    own = out / "predictor_cache"
    own.mkdir(parents=True)
    (own / "own.pkl").write_text("own")
    assert runner.resolve_predictor_cache(out, create=False) == own


def test_environment_identity_includes_venv_prefix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = runner.environment_identity()
    assert first["source_python_prefix"]
    assert first["source_sklearn_location"]
    monkeypatch.setattr(runner.sys, "prefix", "/tmp/other-venv")
    second = runner.environment_identity()
    assert second["source_python_prefix"] == os.path.abspath("/tmp/other-venv")
    assert first["source_environment_fingerprint"] != second["source_environment_fingerprint"]


def test_latest_by_name_skips_blank_rows() -> None:
    rows = [
        {"name": None, "run_fingerprint": None},
        {"name": "", "run_fingerprint": "fp"},
        {"name": "x", "run_fingerprint": "fp"},
    ]
    latest = runner.latest_by_name(rows)
    assert set(latest) == {"x"}


def test_git_info_is_serialized_across_workers() -> None:
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        snapshots = list(pool.map(lambda _: runner.git_info(), range(8)))
    assert all(snapshot["available"] for snapshot in snapshots)
    assert len({snapshot["head"] for snapshot in snapshots}) == 1


def test_git_info_marks_missing_repository_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runner, "REPO_ROOT", tmp_path)
    info = runner.git_info()
    assert info["available"] is False
    source = runner.current_source(info)
    assert source["source_git_available"] is False
    assert source["source_commit"].startswith("nogit-")
    assert source["source_nogit_session"]


def test_summary_reuses_valid_rows_regardless_of_fingerprint(
    tmp_path: Path,
) -> None:
    rows = [
        {
            "name": "case",
            "stage": "parallelism",
            "run_fingerprint": "old-source",
            "ttft_mean_ms": "1",
            "tpot_mean_ms": "1",
            "e2e_mean_ms": "1",
            "decode_tokens_per_second": "1",
            "wall_seconds": "1",
        }
    ]
    manifest = {
        "current_fingerprints": {"case": "new-source"},
        "valid_current_names": ["case"],
        "invalid_current_names": [],
        "pending": [],
        "experiments": [],
        "git": {},
        "selection_mode": "profile",
        "profile_requested": "core",
        "workers": 1,
        "num_run": 0,
        "num_cached": 1,
        "num_cancelled": 0,
        "num_attempts": 1,
    }
    out = tmp_path / "summary.md"
    runner.write_summary(rows, out, manifest, [])
    text = out.read_text()
    assert "| case |" in text
    assert "可复用" in text


def test_summary_handles_na_and_empty_numeric_fields(tmp_path: Path) -> None:
    rows = [
        {
            "name": "case",
            "stage": "parallelism",
            "run_fingerprint": "fp",
            "ttft_mean_ms": "NA",
            "tpot_mean_ms": "",
            "e2e_mean_ms": "NA",
            "decode_tokens_per_second": "NA",
            "wall_seconds": "",
        }
    ]
    manifest = {
        "current_fingerprints": {"case": "fp"},
        "valid_current_names": ["case"],
        "invalid_current_names": [],
        "pending": [],
        "experiments": [],
        "selection_mode": "profile",
        "profile_requested": "core",
        "git": {},
        "workers": 1,
        "num_run": 0,
        "num_cached": 1,
        "num_cancelled": 0,
    }
    out = tmp_path / "summary.md"
    runner.write_summary(rows, out, manifest, [])
    text = out.read_text()
    assert "NaN" in text
    assert "case" in text


def test_synthetic_generator_seed_changes_arrivals() -> None:
    from frontier.config.request_generator_config import (
        FixedRequestLengthGeneratorConfig,
        PoissonRequestIntervalGeneratorConfig,
        SyntheticRequestGeneratorConfig,
    )
    from frontier.request_generator.synthetic_request_generator import (
        SyntheticRequestGenerator,
    )

    def arrivals(seed: int) -> list[float]:
        cfg = SyntheticRequestGeneratorConfig(
            seed=seed,
            num_requests=8,
            interval_generator_config=PoissonRequestIntervalGeneratorConfig(
                qps=250, seed=seed
            ),
            length_generator_config=FixedRequestLengthGeneratorConfig(
                prefill_tokens=512, decode_tokens=64, seed=seed
            ),
        )
        requests = SyntheticRequestGenerator(cfg).generate_requests()
        return [round(request.arrived_at, 9) for request in requests]

    assert arrivals(1) == arrivals(1)
    assert arrivals(1) != arrivals(2)


def test_build_command_passes_synthetic_seed() -> None:
    exp = _experiment("long_p4d4_tp2_qps250_req400_seed3")
    cmd = runner.build_command(exp)
    idx = cmd.index("--synthetic_request_generator_config_seed")
    assert cmd[idx + 1] == "3"
    idx = cmd.index("--poisson_request_interval_generator_config_seed")
    assert cmd[idx + 1] == "3"
    idx = cmd.index(
        "--random_forrest_execution_time_predictor_config_num_training_job_threads"
    )
    assert cmd[idx + 1] == "1"
    cmd = runner.build_command(exp, training_threads=2, cache_dir=Path("/tmp/cache"))
    idx = cmd.index(
        "--random_forrest_execution_time_predictor_config_num_training_job_threads"
    )
    assert cmd[idx + 1] == "2"
    idx = cmd.index("--metrics_config_cache_dir")
    assert cmd[idx + 1] == str(Path("/tmp/cache"))


def test_build_command_pins_hpp2_base_cpu_table_for_non_streaming() -> None:
    exp = dataclasses.replace(
        _experiment(), weight_stream_layers=0, skip_cpu_overhead=False
    )
    cmd = runner.build_command(exp)
    flag = (
        "--random_forrest_execution_time_predictor_config_"
        "cpu_overhead_kernel_only_input_file"
    )
    assert cmd[cmd.index(flag) + 1] == (
        "./data/profiling/cpu_overhead/hpp2_16rank/{MODEL}/"
        "cpu_overheads_kernel_only.csv"
    )


def test_default_output_dirs_are_unique(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runner, "RUNS_ROOT", tmp_path)
    first = runner.resolve_output_dir(None, create=True)
    second = runner.resolve_output_dir(None, create=True)
    assert first != second
    assert first.is_dir() and second.is_dir()


def test_run_one_terminates_if_cancel_arrives_during_spawn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runner, "ATTEMPTS_ROOT", tmp_path / "attempts")
    monkeypatch.setattr(runner, "METRICS_ROOT", tmp_path / "metrics")
    terminated: list[object] = []

    class FakePopen:
        def __init__(self, *args, **kwargs) -> None:
            self.pid = 12345
            runner.CANCEL_EVENT.set()

        def poll(self):
            return None

        def wait(self, timeout=None):
            raise AssertionError("run_one must not wait after cancellation")

    monkeypatch.setattr(runner.subprocess, "Popen", FakePopen)
    monkeypatch.setattr(runner, "_terminate_proc", lambda proc: terminated.append(proc))
    monkeypatch.setattr(runner, "current_source", lambda exclude_paths=(): _source())

    try:
        name, row, err, _ = runner.run_one(
            _experiment(), 1, _source(), "fingerprint", tmp_path / "out"
        )
    finally:
        runner.CANCEL_EVENT.clear()
        runner._RUNNING_PROCS.clear()

    assert (name, row, err) == ("p4d4_tp2", None, "cancelled")
    assert len(terminated) == 1


def test_ensure_published_rejects_empty_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "run"
    exp = _experiment()
    monkeypatch.setattr(
        runner, "METRICS_ROOT", out / "outputs" / "qwen3_4b" / "offline_batch"
    )
    published = out / "outputs" / "qwen3_4b" / "offline_batch" / exp.name
    assert not runner.published_matches({}, out, exp)
    assert not runner.ensure_published({}, out, exp)
    assert not runner.ensure_published(
        {"metrics_dir": "", "published_dir": str(published)}, out, exp
    )
    assert not runner.ensure_published(
        {"metrics_dir": None, "published_dir": str(published)}, out, exp
    )
    assert not published.exists()

    partial = out / "attempts" / "partial" / "metrics"
    partial.mkdir(parents=True)
    (partial / "system_metrics.json").write_text("{}")
    assert not runner.ensure_published(
        {"metrics_dir": str(partial), "published_dir": str(published)}, out, exp
    )
    assert not published.exists()

    external = tmp_path / "external" / "metrics"
    external.mkdir(parents=True)
    (external / "system_metrics.json").write_text("{}")
    (external / "request_metrics.csv").write_text("Request Id\n")
    assert not runner.ensure_published(
        {"metrics_dir": str(external), "published_dir": str(published)}, out, exp
    )
    assert not published.exists()


def test_ensure_published_restores_matching_attempt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "run"
    metrics_root = out / "outputs" / "qwen3_4b" / "offline_batch"
    monkeypatch.setattr(runner, "METRICS_ROOT", metrics_root)
    exp = _experiment()
    attempt_a = out / "attempts" / "a" / "metrics"
    attempt_b = out / "attempts" / "b" / "metrics"
    for attempt, value in ((attempt_a, "A"), (attempt_b, "B")):
        attempt.mkdir(parents=True)
        (attempt / "value.txt").write_text(value)
        (attempt / "system_metrics.json").write_text("{}")
        (attempt / "request_metrics.csv").write_text("Request Id\n")
    published = metrics_root / exp.name
    row_a = {
        "metrics_dir": str(attempt_a),
        "published_dir": str(published),
        "run_fingerprint": "fp-a",
    }
    row_b = {
        "metrics_dir": str(attempt_b),
        "published_dir": str(published),
        "run_fingerprint": "fp-b",
    }

    assert runner.ensure_published(row_b, out, exp)
    assert (published / "value.txt").read_text() == "B"
    assert runner.ensure_published(row_a, out, exp)
    assert (published / "value.txt").read_text() == "A"
    assert runner.published_matches(row_a, out, exp)
    assert not runner.published_matches(row_b, out, exp)

    (published / "request_metrics.csv").unlink()
    assert not runner.published_matches(row_a, out, exp)
    assert runner.ensure_published(row_a, out, exp)
    assert (published / "request_metrics.csv").is_file()


def test_withdraw_published_moves_fixed_metrics_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    metrics_root = tmp_path / "metrics"
    monkeypatch.setattr(runner, "METRICS_ROOT", metrics_root)
    exp = _experiment()
    published = metrics_root / exp.name
    published.mkdir(parents=True)
    (published / "system_metrics.json").write_text("{}")

    out = tmp_path / "out"
    runner.withdraw_published(exp, out)

    assert not published.exists()
    assert list((out / "withdrawn").rglob("system_metrics.json"))


def test_run_one_rejects_result_if_source_changes_during_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runner, "ATTEMPTS_ROOT", tmp_path / "attempts")
    monkeypatch.setattr(runner, "METRICS_ROOT", tmp_path / "metrics")
    source = _source()
    changed = {**source, "source_diff_hash": "9" * 16}
    calls = iter((source, changed))
    monkeypatch.setattr(
        runner, "current_source", lambda exclude_paths=(): next(calls)
    )

    class FakePopen:
        def __init__(self, *args, **kwargs) -> None:
            self.pid = 12345

        def wait(self, timeout=None):
            return 0

    monkeypatch.setattr(runner.subprocess, "Popen", FakePopen)
    name, row, err, _ = runner.run_one(
        _experiment(), 1, source, "fingerprint", tmp_path / "out"
    )
    assert (name, row) == ("p4d4_tp2", None)
    assert "source changed during run" in (err or "")


def test_run_one_honours_cancellation_before_spawn(tmp_path: Path) -> None:
    runner.CANCEL_EVENT.set()
    try:
        name, row, err, elapsed = runner.run_one(
            _experiment(), 1, _source(), "fingerprint", tmp_path / "out"
        )
    finally:
        runner.CANCEL_EVENT.clear()
    assert (name, row, err, elapsed) == ("p4d4_tp2", None, "cancelled", 0.0)


def test_comm_allreduce_covers_superlink_latency_sweep() -> None:
    cfgs = [
        c for c in runner.build_all_configs() if c.stage == "comm_allreduce"
    ]
    assert len(cfgs) == 3
    assert {c.cc_latency_us for c in cfgs} == {0.0, 5.0, 20.0}
    assert {c.cc_intra_node_bandwidth_gbps for c in cfgs} == {144.0}
    assert {c.cc_model for c in cfgs} == {"ring"}
    for cfg in cfgs:
        assert cfg.num_req == 128
        assert (cfg.p_rep, cfg.p_tp, cfg.d_rep, cfg.d_tp) == (2, 2, 2, 2)
        assert cfg.cc_allreduce_scale == 1.0


def test_build_command_passes_allreduce_latency_and_bandwidth() -> None:
    exp = next(
        c
        for c in runner.build_all_configs()
        if c.name == "ar_superlink_ring_lat5us"
    )
    cmd = runner.build_command(exp)

    latency_flag = "--cluster_config_decode_ffn_cc_backend_config_network_latency_us"
    scale_flag = "--cluster_config_decode_ffn_cc_backend_config_all_reduce_time_scale"
    intra_flag = (
        "--cluster_config_decode_ffn_cc_backend_config_intra_node_bandwidth_gbps"
    )
    assert cmd[cmd.index(latency_flag) + 1] == "5.0"
    assert cmd[cmd.index(scale_flag) + 1] == "1.0"
    assert cmd[cmd.index(intra_flag) + 1] == "144.0"
    assert cmd[cmd.index("--analytical_cc_backend_config_network_latency_us") + 1] == "0.0"
    assert cmd[cmd.index("--analytical_cc_backend_config_all_reduce_time_scale") + 1] == "1.0"


def test_runner_superlink_allreduce_reproduces_lut() -> None:
    exp = next(
        c
        for c in runner.build_all_configs()
        if c.name == "ar_superlink_ring_lat0us"
    )
    path = (
        runner.REPO_ROOT
        / "data/profiling/network/hpp2_16rank/all_reduce_superlink.csv"
    )
    with path.open(encoding="utf-8", newline="") as handle:
        row = next(
            row
            for row in csv.DictReader(handle)
            if row["num_workers"] == "16" and row["size"] == "5120"
        )

    backend = AnalyticalCCBackend(
        AnalyticalCCBackendConfig(
            network_bandwidth_gbps=exp.cc_network_bandwidth_gbps,
            network_latency_us=exp.cc_latency_us,
            intra_node_bandwidth_gbps=exp.cc_intra_node_bandwidth_gbps,
            all_reduce_time_scale=exp.cc_allreduce_scale,
        ),
        ClusterType.DECODE_FFN,
        "hpp2",
        "hpp2_16rank",
        16,
    )
    assert backend.predict_allreduce(5120, 16) == pytest.approx(
        float(row["time_stats.all_reduce.median"]), rel=1e-9
    )


def test_all_experiments_use_eight_cards_and_poisson() -> None:
    cfgs = runner.build_all_configs()
    assert cfgs
    for cfg in cfgs:
        assert cfg.h200_total_cards == 8, cfg.name
        assert cfg.hpp2_total_cards == 8, cfg.name
        assert cfg.arrival_pattern == "poisson", cfg.name
        assert cfg.qps == 250.0, cfg.name
        if cfg.stage == "poisson_long":
            assert cfg.num_req == 400, cfg.name
        else:
            assert cfg.num_req == 128, cfg.name


def test_calibration8_names_cover_exactly_eight_experiments() -> None:
    names = {c.name for c in runner.build_all_configs()}
    assert len(runner.CALIBRATION8_NAMES) == 8
    assert runner.CALIBRATION8_NAMES <= names


def test_sol_attainment_is_compute_only_all_resident_directrdma() -> None:
    cfgs = [
        c for c in runner.build_all_configs() if c.stage == "sol_attainment"
    ]
    assert len(cfgs) == 32
    assert {c.sol_attainment for c in cfgs} == {
        0.3,
        0.4,
        0.5,
        0.6,
        0.7,
        0.8,
        0.9,
        1.0,
    }
    assert {
        (c.p_rep, c.p_tp, c.d_rep, c.d_tp) for c in cfgs
    } == {
        (2, 1, 6, 1),
        (4, 1, 4, 1),
        (2, 2, 2, 2),
        (1, 2, 3, 2),
    }
    for cfg in cfgs:
        assert cfg.weight_stream_layers == 0
        assert cfg.hpp2_usable_memory_mb == pytest.approx(170.0)
        assert cfg.hpp2_planning_overhead_mb == pytest.approx(0.0)
        assert cfg.m2n_protocol == "rdma"
        assert cfg.m2n_bw_gbps == pytest.approx(144.0)
        assert cfg.m2n_latency_ms == pytest.approx(0.0)
        assert cfg.cc_allreduce_scale == pytest.approx(1.0 / cfg.sol_attainment)


def test_comm_m2n_is_m2n_only_all_resident_directrdma() -> None:
    cfgs = [c for c in runner.build_all_configs() if c.stage == "comm_m2n"]
    assert len(cfgs) == 5
    assert {c.m2n_bw_gbps for c in cfgs} == {144.0, 100.0, 50.0}
    assert {c.m2n_latency_ms for c in cfgs} == {0.0, 0.020, 0.050}
    for cfg in cfgs:
        assert (cfg.p_rep, cfg.p_tp, cfg.d_rep, cfg.d_tp) == (2, 1, 6, 1)
        assert cfg.weight_stream_layers == 0
        assert cfg.hpp2_usable_memory_mb == pytest.approx(170.0)
        assert cfg.hpp2_planning_overhead_mb == pytest.approx(0.0)
        assert cfg.sol_attainment == pytest.approx(1.0)
        assert cfg.cc_allreduce_scale == pytest.approx(1.0)
        assert cfg.m2n_protocol == "rdma"
        assert cfg.skip_cpu_overhead is True


def test_joint_attainment_m2n_matrix_is_direct_3x3() -> None:
    cfgs = [
        c for c in runner.build_all_configs()
        if c.stage == "joint_attainment_m2n"
    ]
    assert len(cfgs) == 9
    assert {c.sol_attainment for c in cfgs} == {1.0, 0.7, 0.4}
    assert {c.m2n_latency_ms for c in cfgs} == {0.0, 0.020, 0.050}
    for cfg in cfgs:
        assert (cfg.p_rep, cfg.p_tp, cfg.d_rep, cfg.d_tp) == (2, 1, 6, 1)
        assert cfg.m2n_protocol == "rdma"
        assert cfg.m2n_bw_gbps == pytest.approx(144.0)
        assert cfg.skip_cpu_overhead is True
        assert cfg.weight_stream_layers == 0
        assert cfg.cc_allreduce_scale == pytest.approx(1.0 / cfg.sol_attainment)


def test_cross_topology_m2n_20us_stage_has_three_missing_topologies() -> None:
    cfgs = [
        c for c in runner.build_all_configs()
        if c.stage == "m2n_topology_20us"
    ]
    assert {c.name for c in cfgs} == {
        "m2n_top20_p2d6_tp2",
        "m2n_top20_p4d4_tp1",
        "m2n_top20_p4d4_tp2",
    }
    assert all(c.m2n_latency_ms == pytest.approx(0.020) for c in cfgs)
    assert all(c.m2n_bw_gbps == pytest.approx(144.0) for c in cfgs)
    assert all(c.m2n_protocol == "rdma" for c in cfgs)
    assert all(c.skip_cpu_overhead is True for c in cfgs)
    assert all(c.weight_stream_layers == 0 for c in cfgs)
    assert all(c.sol_attainment == 1.0 for c in cfgs)


def test_hpp2_memory_stage_keeps_streaming_diagnostic_budget() -> None:
    cfgs = [c for c in runner.build_all_configs() if c.stage == "hpp2_memory"]
    assert {c.weight_stream_layers for c in cfgs} == {2, 3}
    for cfg in cfgs:
        assert cfg.tier == "full"
        assert cfg.hpp2_usable_memory_mb == pytest.approx(170.0)
        assert cfg.hpp2_planning_overhead_mb == pytest.approx(10.0)
        assert cfg.m2n_protocol == "host_bounce"
        assert cfg.skip_cpu_overhead is False


def test_build_command_passes_all_resident_memory_and_directrdma() -> None:
    exp = next(c for c in runner.build_all_configs() if c.name == "sol100_p2d6_tp1")
    cmd = runner.build_command(exp)

    stream_flag = "--cluster_config_decode_ffn_replica_config_streamed_ffn_layers"
    usable_flag = "--cluster_config_decode_ffn_replica_config_usable_memory_mb"
    overhead_flag = "--cluster_config_decode_ffn_replica_config_planning_overhead_mb"
    protocol_flag = "--analytical_m2_n_transfer_config_p2p_protocol"
    bw_flag = "--analytical_m2_n_transfer_config_memory_bandwidth_gbps"

    assert cmd[cmd.index(stream_flag) + 1] == "0"
    assert cmd[cmd.index(usable_flag) + 1] == "170.0"
    assert cmd[cmd.index(overhead_flag) + 1] == "0.0"
    assert cmd[cmd.index(protocol_flag) + 1] == "rdma"
    assert cmd[cmd.index(bw_flag) + 1] == "144.0"
    assert "--random_forrest_execution_time_predictor_config_sol_attainment" in cmd
    assert (
        "--random_forrest_execution_time_predictor_config_skip_cpu_overhead_modeling"
        in cmd
    )
    assert (
        "--random_forrest_execution_time_predictor_config_cpu_overhead_kernel_only_input_file"
        not in cmd
    )


def test_pp_hostpath_warning_detects_skip_cpu_with_pp() -> None:
    base = _experiment("p2d6_tp1")
    risky = dataclasses.replace(base, attn_pp=2, skip_cpu_overhead=True)
    safe_skip = dataclasses.replace(base, attn_pp=2, skip_cpu_overhead=False)
    safe_pp1 = dataclasses.replace(base, attn_pp=1, skip_cpu_overhead=True)
    assert runner.pp_hostpath_warning_configs([risky]) == [risky]
    assert runner.pp_hostpath_warning_configs([safe_skip]) == []
    assert runner.pp_hostpath_warning_configs([safe_pp1]) == []
    assert runner.pp_hostpath_warning_configs(runner.build_all_configs()) == []
