"""Unit tests for the Qwen3-4B event-DAG reference validation helpers."""

from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

import pytest

from examples.run_experiments.event_dag_sweep import (
    DEFAULT_CASES,
    KV_EDGE,
    M2N_EDGE,
    M2N_P2P_DISABLED_FLAG,
    REPO_ROOT,
    _apply_reference_args,
    _case_reference_args,
    _combined_fingerprint,
    _compressed_is_stale,
    _reference_command,
    _run_reference_record,
    _select_reference_cases,
    _fingerprint_matches,
    _format_error_ms,
    _load_cases,
    _safe_name,
    _within_tolerance,
    _write_sweep_html_if_available,
    compare_case_to_reference,
    write_reference_validation_csv,
)
from frontier.analysis.event_dag import (
    EventDAG,
    EventEdge,
    EventNode,
    duration_overrides_from_case,
    simulation_fingerprint,
)


def _node(
    node_id: int,
    event_type: str,
    time: float,
    *,
    order: int,
    request_ids: list[int] | None = None,
) -> EventNode:
    details = {} if request_ids is None else {"request_ids": request_ids}
    return EventNode(
        id=node_id,
        type=event_type,
        time=time,
        target="MONOLITHIC",
        details=details,
        order=order,
    )


def _completion_dag(completion_time: float) -> EventDAG:
    nodes = {
        1: _node(1, "GlobalScheduleEvent", 0.0, order=0),
        2: _node(2, "KVCacheTransferStartEvent", 1.0, order=1),
        3: _node(3, "KVCacheTransferEndEvent", completion_time, order=2),
        4: _node(
            4,
            "GlobalBatchEndEvent",
            completion_time,
            order=3,
            request_ids=[7],
        ),
    }
    edges = [
        EventEdge(1, 2, 1.0),
        EventEdge(2, 3, completion_time - 1.0),
        EventEdge(3, 4, 0.0),
    ]
    return EventDAG(
        nodes=nodes,
        edges=edges,
        roots=[1],
        request_arrivals={7: 0.0},
        request_completions={7: completion_time},
    )


def _two_request_dag(completion_time: float = 1.0) -> EventDAG:
    nodes = {
        1: _node(1, "GlobalScheduleEvent", 0.0, order=0),
        2: _node(
            2,
            "GlobalBatchEndEvent",
            completion_time,
            order=1,
            request_ids=[7, 8],
        ),
    }
    return EventDAG(
        nodes=nodes,
        edges=[EventEdge(1, 2, completion_time)],
        roots=[1],
        request_arrivals={7: 0.0, 8: 0.1},
        request_completions={7: completion_time, 8: completion_time},
    )


def test_apply_reference_args_replaces_and_appends() -> None:
    args = ["--a", "1", "--flag", "--keep", "x"]
    result = _apply_reference_args(
        args,
        ["--a", "2", "--b", "3", "--flag", "--keep=z"],
    )

    assert result == ["--a", "2", "--flag", "--keep", "z", "--b", "3"]


def _reference_frontier_args(
    *,
    m2n_latency_ms: float = 0.05,
    kv_latency_ms: float = 0.0208,
    m2n_type: str = "analytical",
    kv_type: str = "analytical",
    p2p_disabled: bool = True,
) -> list[str]:
    args = [
        "--m2n_transfer_config_type", m2n_type,
        "--analytical_m2_n_transfer_config_network_latency_ms",
        str(m2n_latency_ms),
        "--kv_cache_transfer_config_type", kv_type,
        "--analytical_kv_cache_transfer_config_network_latency_ms",
        str(kv_latency_ms),
    ]
    if p2p_disabled:
        args.append(M2N_P2P_DISABLED_FLAG)
    return args


def test_case_reference_args_maps_m2n_and_kv() -> None:
    args = _reference_frontier_args()

    m2n = _case_reference_args(
        {"name": "m2n", "add_edge_ms": {M2N_EDGE: 0.1}},
        args,
    )
    assert m2n == [
        "--analytical_m2_n_transfer_config_network_latency_ms",
        "0.15000000000000002",
    ]

    m2n_p2p = _case_reference_args(
        {"name": "m2n", "add_edge_ms": {M2N_EDGE: 0.1}},
        _reference_frontier_args(p2p_disabled=False),
    )
    assert m2n_p2p == [
        "--analytical_m2_n_transfer_config_network_latency_ms",
        "0.16999999999999998",
    ]

    kv = _case_reference_args(
        {"name": "kv", "add_edge_ms": {KV_EDGE: 0.1}},
        args,
    )
    assert kv == [
        "--analytical_kv_cache_transfer_config_network_latency_ms",
        "0.1208",
    ]


def test_case_reference_args_uses_actual_command_latency() -> None:
    args = _reference_frontier_args(
        m2n_latency_ms=0.2,
        kv_latency_ms=0.5,
    )

    assert _case_reference_args(
        {"name": "m2n", "add_edge_ms": {M2N_EDGE: 0.01}},
        args,
    ) == [
        "--analytical_m2_n_transfer_config_network_latency_ms",
        "0.21000000000000002",
    ]
    assert _case_reference_args(
        {"name": "kv", "add_edge_ms": {KV_EDGE: 0.01}},
        args,
    ) == [
        "--analytical_kv_cache_transfer_config_network_latency_ms",
        "0.51",
    ]


def test_case_reference_args_explicit_and_unsupported() -> None:
    explicit = _case_reference_args(
        {
            "name": "custom",
            "scale_all": 1.05,
            "reference_args": ["--dummy-execution-time-ms", "2"],
        },
        [],
    )
    assert explicit == ["--dummy-execution-time-ms", "2"]

    assert (
        _case_reference_args(
            {"name": "compute", "scale_all": 1.05},
            [],
        )
        is None
    )
    assert (
        _case_reference_args(
            {"name": "kv", "add_edge_ms": {KV_EDGE: 0.1}},
            _reference_frontier_args(kv_type="vidur"),
        )
        is None
    )


def test_reference_command_replaces_run_paths() -> None:
    args = [
        "--metrics_config_output_dir",
        "/tmp/base/simulation",
        "--metrics_config_run_id",
        "base",
        "--metrics_config_cache_dir",
        "/tmp/base/cache",
        "--analytical_m2_n_transfer_config_network_latency_ms",
        "0.0",
    ]

    command = _reference_command(
        args,
        ["--analytical_m2_n_transfer_config_network_latency_ms", "0.1"],
        Path("/tmp/ref"),
        "ref_run",
    )

    assert command == [
        "--metrics_config_output_dir",
        "/tmp/ref/simulation",
        "--metrics_config_run_id",
        "ref_run",
        "--metrics_config_cache_dir",
        "/tmp/base/cache",
        "--analytical_m2_n_transfer_config_network_latency_ms",
        "0.1",
    ]


def test_select_reference_cases_uses_default_mappings() -> None:
    args = _reference_frontier_args()
    selected, skipped = _select_reference_cases(
        DEFAULT_CASES,
        None,
        args,
    )

    assert [name for name, _case in selected] == [
        "m2n_latency_plus_20us",
        "m2n_latency_plus_100us",
        "kv_latency_plus_100us",
    ]
    assert skipped == [
        "baseline",
        "compute_plus_5pct",
        "compute_plus_10pct",
        "all_duration_plus_5pct",
    ]

    requested, requested_skipped = _select_reference_cases(
        DEFAULT_CASES,
        "kv_latency_plus_100us",
        args,
    )
    assert [name for name, _case in requested] == ["kv_latency_plus_100us"]
    assert requested_skipped == []

    with pytest.raises(SystemExit, match="no real-config mapping"):
        _select_reference_cases(
            DEFAULT_CASES,
            "compute_plus_5pct",
            args,
        )


def test_compare_case_to_reference_matches_full_run() -> None:
    baseline = _completion_dag(3.5)
    reference = _completion_dag(3.75)
    case = {
        "name": "kv",
        "add_edge_ms": {KV_EDGE: 250.0},
    }

    comparison = compare_case_to_reference(baseline, case, reference)

    assert comparison["structure_equal"] is True
    assert comparison["event_id_aligned"] is True
    assert comparison["event_type_counts_equal"] is True
    assert comparison["event_type_count_differences"] == {}
    assert comparison["max_event_time_error_ms"] == pytest.approx(0.0)
    assert comparison["max_request_completion_error_ms"] == pytest.approx(0.0)
    assert comparison["simulation_end_error_ms"] == pytest.approx(0.0)
    assert comparison["order_changed"] is False
    assert comparison["baseline_request_count"] == 1
    assert comparison["reference_request_count"] == 1
    assert comparison["baseline_completed_request_count"] == 1
    assert comparison["reference_completed_request_count"] == 1
    assert comparison["common_completed_request_count"] == 1
    assert comparison["request_completion_status_mismatch_count"] == 0
    assert _within_tolerance(comparison, 1e-3) is True


def test_within_tolerance_requires_full_request_coverage() -> None:
    baseline = _two_request_dag()
    reference = _two_request_dag()
    reference.request_completions[8] = None

    comparison = compare_case_to_reference(
        baseline,
        {"name": "noop", "scale_all": 1.0},
        reference,
    )

    assert comparison["baseline_request_count"] == 2
    assert comparison["reference_request_count"] == 2
    assert comparison["baseline_completed_request_count"] == 2
    assert comparison["reference_completed_request_count"] == 1
    assert comparison["request_completion_status_mismatch_count"] == 1
    assert _within_tolerance(comparison, 1e-3) is False

    missing = _two_request_dag()
    missing.request_arrivals = {7: 0.0}
    missing.request_completions = {7: 1.0}
    missing_comparison = compare_case_to_reference(
        baseline,
        {"name": "noop", "scale_all": 1.0},
        missing,
    )
    assert missing_comparison["request_ids_missing_in_reference"] == [8]
    assert missing_comparison["common_request_count"] == 1
    assert missing_comparison["common_completed_request_count"] == 1
    assert _within_tolerance(missing_comparison, 1e-3) is False

    extra = _two_request_dag()
    extra.request_arrivals[9] = 0.2
    extra.request_completions[9] = 1.0
    extra_comparison = compare_case_to_reference(
        baseline,
        {"name": "noop", "scale_all": 1.0},
        extra,
    )
    assert extra_comparison["request_ids_extra_in_reference"] == [9]
    assert _within_tolerance(extra_comparison, 1e-3) is False


def test_compressed_is_stale_uses_source_mtime(tmp_path) -> None:
    dag_path = tmp_path / "event_dag.json"
    compressed_path = tmp_path / "event_dag_motifs.json"
    dag_path.write_text("{}", encoding="utf-8")
    compressed_path.write_text("{}", encoding="utf-8")

    os.utime(compressed_path, (1000, 1000))
    os.utime(dag_path, (2000, 2000))
    assert _compressed_is_stale(dag_path, compressed_path) is True

    os.utime(dag_path, (500, 500))
    assert _compressed_is_stale(dag_path, compressed_path) is False
    assert _compressed_is_stale(dag_path, None) is False
    compressed_path.unlink()
    assert _compressed_is_stale(dag_path, compressed_path) is False


def test_sweep_html_is_optional(tmp_path, monkeypatch) -> None:
    def fail(*_args, **_kwargs):
        raise RuntimeError("Pareto HTML requires plotly")

    monkeypatch.setattr(
        "examples.run_experiments.event_dag_sweep.write_sweep_pareto_html",
        fail,
    )

    path = tmp_path / "sweep_pareto.html"
    assert _write_sweep_html_if_available([], path) is None
    assert not path.exists()


def _two_type_dag(first_type: str, second_type: str) -> EventDAG:
    nodes = {
        1: _node(1, first_type, 0.0, order=0),
        2: _node(2, second_type, 1.0, order=1),
        3: _node(
            3,
            "GlobalBatchEndEvent",
            1.0,
            order=2,
            request_ids=[7],
        ),
    }
    edges = [
        EventEdge(1, 2, 1.0),
        EventEdge(2, 3, 0.0),
    ]
    return EventDAG(
        nodes=nodes,
        edges=edges,
        roots=[1],
        request_arrivals={7: 0.0},
        request_completions={7: 1.0},
    )


def test_reordered_event_ids_use_request_level_verdict() -> None:
    baseline = _two_type_dag("A", "B")
    reference = _two_type_dag("B", "A")

    comparison = compare_case_to_reference(
        baseline,
        {"name": "noop", "scale_all": 1.0},
        reference,
    )

    assert comparison["structure_equal"] is False
    assert comparison["event_id_aligned"] is False
    assert comparison["event_type_counts_equal"] is True
    assert comparison["event_type_count_differences"] == {}
    assert comparison["event_type_mismatch_count"] == 2
    assert comparison["node_count_delta"] == 0
    assert comparison["edge_count_delta"] == 0
    assert comparison["max_event_time_error_ms"] is None
    assert comparison["event_time_error_by_id_ms"] == pytest.approx(0.0)
    assert comparison["max_request_completion_error_ms"] == pytest.approx(0.0)
    assert comparison["simulation_end_error_ms"] == pytest.approx(0.0)
    assert _within_tolerance(comparison, 1e-3) is True


def test_different_event_type_counts_fail_validation() -> None:
    baseline = _two_type_dag("A", "B")
    reference = _two_type_dag("A", "A")

    comparison = compare_case_to_reference(
        baseline,
        {"name": "noop", "scale_all": 1.0},
        reference,
    )

    assert comparison["event_id_aligned"] is False
    assert comparison["event_type_counts_equal"] is False
    assert comparison["event_type_count_differences"] == {
        "A": {"baseline": 1, "reference": 2},
        "B": {"baseline": 1, "reference": 0},
    }
    assert _within_tolerance(comparison, 1e-3) is False


def test_reference_validation_csv(tmp_path) -> None:
    baseline = _completion_dag(3.5)
    reference = _completion_dag(3.75)
    comparison = compare_case_to_reference(
        baseline,
        {"name": "kv", "add_edge_ms": {KV_EDGE: 250.0}},
        reference,
    )
    results = [
        {
            "name": "kv",
            "status": "ok",
            "reference_graph": "/tmp/ref/event_dag.json",
            "comparison": comparison,
            "within_tolerance": True,
            "error": None,
        },
        {
            "name": "failed",
            "status": "error",
            "reference_graph": "/tmp/ref2/event_dag.json",
            "comparison": None,
            "within_tolerance": False,
            "error": "RuntimeError: boom",
        },
    ]

    path = tmp_path / "reference_validation.csv"
    write_reference_validation_csv(results, path)

    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["name"] for row in rows] == ["kv", "failed"]
    assert rows[0]["within_tolerance"] == "True"
    assert rows[0]["structure_equal"] == "True"
    assert rows[0]["event_id_aligned"] == "True"
    assert rows[0]["event_alignment"] == "event_id"
    assert rows[0]["event_type_counts_equal"] == "True"
    assert rows[0]["baseline_request_count"] == "1"
    assert rows[0]["reference_request_count"] == "1"
    assert rows[1]["status"] == "error"
    assert rows[1]["error"] == "RuntimeError: boom"


def test_run_reference_record_writes_command_log(tmp_path, monkeypatch) -> None:
    captured = {}

    class Completed:
        returncode = 0

    def fake_run(command, cwd, stdout, stderr):
        captured["command"] = command
        captured["cwd"] = cwd
        stdout.write("recorded\n")
        return Completed()

    monkeypatch.setattr(
        "examples.run_experiments.event_dag_sweep.subprocess.run",
        fake_run,
    )

    dag_path = tmp_path / "reference" / "event_dag.json"
    log_path = tmp_path / "reference" / "record.log"
    returncode = _run_reference_record(
        ["--simulation_mode", "offline"],
        dag_path,
        log_path,
        "abc123",
    )

    assert returncode == 0
    assert captured["command"][:4] == [
        sys.executable,
        "-m",
        "frontier.analysis.event_dag",
        "record",
    ]
    assert captured["command"][4:8] == [
        "--graph",
        str(dag_path),
        "--fingerprint",
        "abc123",
    ]
    assert captured["command"][-3:] == [
        "--",
        "--simulation_mode",
        "offline",
    ]
    assert captured["cwd"] == REPO_ROOT
    assert "recorded" in log_path.read_text(encoding="utf-8")


def test_public_duration_overrides_wrapper() -> None:
    overrides = duration_overrides_from_case(
        {"add_edge_ms": {M2N_EDGE: 0.5}}
    )

    assert overrides.edge_delay(
        "M2NTransferStartEvent",
        "M2NTransferEndEvent",
        1.0,
    ) == pytest.approx(1.0005)


def test_format_error_ms_handles_missing_values() -> None:
    assert _format_error_ms(None) == "n/a"
    assert _format_error_ms(0.0) == "0ms"
    assert _format_error_ms(1.25) == "1.25ms"


def test_simulation_fingerprint_tracks_config_not_output_paths() -> None:
    base = [
        "--simulation_mode", "offline",
        "--metrics_config_output_dir", "/tmp/a",
        "--metrics_config_cache_dir", "/tmp/cache-a",
        "--metrics_config_run_id", "run-a",
        "--random_forrest_execution_time_predictor_config_dummy_execution_time_ms",
        "1.0",
    ]
    other_paths = [
        "--simulation_mode", "offline",
        "--metrics_config_output_dir", "/tmp/b",
        "--metrics_config_cache_dir", "/tmp/cache-b",
        "--metrics_config_run_id", "run-b",
        "--random_forrest_execution_time_predictor_config_dummy_execution_time_ms",
        "1.0",
    ]
    changed_dummy = list(other_paths)
    changed_dummy[-1] = "2.0"

    assert simulation_fingerprint(base) == simulation_fingerprint(other_paths)
    assert simulation_fingerprint(base) != simulation_fingerprint(changed_dummy)


def test_fingerprint_matches_requires_an_exact_recorded_hash() -> None:
    assert _fingerprint_matches({"simulation_fingerprint": "abc"}, "abc")
    assert not _fingerprint_matches({}, "abc")
    assert not _fingerprint_matches({"simulation_fingerprint": "old"}, "abc")


def test_within_tolerance_rejects_missing_completion_error() -> None:
    comparison = {
        "event_type_counts_equal": True,
        "event_id_aligned": False,
        "baseline_request_count": 1,
        "reference_request_count": 1,
        "baseline_completed_request_count": 1,
        "reference_completed_request_count": 1,
        "common_completed_request_count": 0,
        "request_completion_status_mismatch_count": 1,
        "max_request_completion_error_ms": None,
        "simulation_end_error_ms": 0.0,
    }

    assert _within_tolerance(comparison, 1e-3) is False


def test_safe_name_cannot_escape_the_reference_directory() -> None:
    assert _safe_name("..") == "case"
    assert _safe_name("../x") == "x"
    assert _safe_name("a/b") == "a_b"
    assert _safe_name("m2n+20us") == "m2n_20us"


def test_reference_case_name_collisions_are_rejected() -> None:
    args = _reference_frontier_args()
    cases = [
        {
            "name": "m2n+20us",
            "add_edge_ms": {M2N_EDGE: 0.02},
        },
        {
            "name": "m2n 20us",
            "add_edge_ms": {M2N_EDGE: 0.02},
        },
    ]

    with pytest.raises(SystemExit, match="collide"):
        _select_reference_cases(cases, None, args)


def test_duplicate_sweep_case_names_are_rejected(tmp_path) -> None:
    path = tmp_path / "cases.json"
    path.write_text(
        json.dumps(
            {
                "cases": [
                    {"name": "same", "scale_all": 1.0},
                    {"name": "same", "scale_all": 1.01},
                ]
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(SystemExit, match="duplicate case names"):
        _load_cases(path)


def test_combined_fingerprint_tracks_args_source_and_data() -> None:
    base = _combined_fingerprint("args", "source", "data")

    assert base == _combined_fingerprint("args", "source", "data")
    assert base != _combined_fingerprint("args2", "source", "data")
    assert base != _combined_fingerprint("args", "source2", "data")
    assert base != _combined_fingerprint("args", "source", "data2")


def test_apply_reference_args_keeps_multi_value_options() -> None:
    result = _apply_reference_args(
        ["--cudagraph_capture_sizes", "4", "8", "--keep", "x"],
        ["--cudagraph_capture_sizes", "8", "16", "32"],
    )
    assert result == [
        "--cudagraph_capture_sizes", "8", "16", "32",
        "--keep", "x",
    ]


def test_apply_reference_args_removes_opposite_boolean_flag() -> None:
    result = _apply_reference_args(
        [M2N_P2P_DISABLED_FLAG, "--keep", "x"],
        ["--analytical_m2_n_transfer_config_enable_p2p_optimization"],
    )
    assert result == [
        "--keep",
        "x",
        "--analytical_m2_n_transfer_config_enable_p2p_optimization",
    ]
