"""Unit tests for the Qwen3-4B event-DAG reference validation helpers."""

from __future__ import annotations

import csv
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from examples.run_experiments.event_dag_sweep import (
    DEFAULT_CASES,
    KV_CACHE_BASE_LATENCY_MS,
    KV_EDGE,
    M2N_EDGE,
    M2N_P2P_DISABLED_FLAG,
    REPO_ROOT,
    _apply_reference_args,
    _case_reference_args,
    _reference_command,
    _run_reference_record,
    _select_reference_cases,
    _within_tolerance,
    compare_case_to_reference,
    write_reference_validation_csv,
)
from frontier.analysis.event_dag import (
    EventDAG,
    EventEdge,
    EventNode,
    duration_overrides_from_case,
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


def test_apply_reference_args_replaces_and_appends() -> None:
    args = ["--a", "1", "--flag", "--keep", "x"]
    result = _apply_reference_args(
        args,
        ["--a", "2", "--b", "3", "--flag", "--keep=z"],
    )

    assert result == ["--a", "2", "--flag", "--keep", "z", "--b", "3"]


def test_case_reference_args_maps_m2n_and_kv() -> None:
    experiment = SimpleNamespace(m2n_latency_ms=0.05)
    p2p_disabled = [M2N_P2P_DISABLED_FLAG]

    m2n = _case_reference_args(
        {"name": "m2n", "add_edge_ms": {M2N_EDGE: 0.1}},
        experiment,
        p2p_disabled,
    )
    assert m2n == [
        "--analytical_m2_n_transfer_config_network_latency_ms",
        "0.15000000000000002",
    ]

    m2n_p2p = _case_reference_args(
        {"name": "m2n", "add_edge_ms": {M2N_EDGE: 0.1}},
        experiment,
        [],
    )
    assert m2n_p2p == [
        "--analytical_m2_n_transfer_config_network_latency_ms",
        "0.16999999999999998",
    ]

    kv = _case_reference_args(
        {"name": "kv", "add_edge_ms": {KV_EDGE: 0.1}},
        experiment,
        p2p_disabled,
    )
    assert kv == [
        "--analytical_kv_cache_transfer_config_network_latency_ms",
        str(KV_CACHE_BASE_LATENCY_MS + 0.1),
    ]


def test_case_reference_args_explicit_and_unsupported() -> None:
    experiment = SimpleNamespace(m2n_latency_ms=0.0)

    explicit = _case_reference_args(
        {
            "name": "custom",
            "scale_all": 1.05,
            "reference_args": ["--dummy-execution-time-ms", "2"],
        },
        experiment,
        [],
    )
    assert explicit == ["--dummy-execution-time-ms", "2"]

    assert (
        _case_reference_args(
            {"name": "compute", "scale_all": 1.05},
            experiment,
            [],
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
    experiment = SimpleNamespace(m2n_latency_ms=0.0)
    selected, skipped = _select_reference_cases(
        DEFAULT_CASES,
        None,
        experiment,
        [M2N_P2P_DISABLED_FLAG],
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
        experiment,
        [M2N_P2P_DISABLED_FLAG],
    )
    assert [name for name, _case in requested] == ["kv_latency_plus_100us"]
    assert requested_skipped == []

    with pytest.raises(SystemExit, match="no real-config mapping"):
        _select_reference_cases(
            DEFAULT_CASES,
            "compute_plus_5pct",
            experiment,
            [M2N_P2P_DISABLED_FLAG],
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
    assert _within_tolerance(comparison, 1e-3) is True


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
    assert rows[0]["event_type_counts_equal"] == "True"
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
    )

    assert returncode == 0
    assert captured["command"][:4] == [
        sys.executable,
        "-m",
        "frontier.analysis.event_dag",
        "record",
    ]
    assert captured["command"][4:6] == ["--graph", str(dag_path)]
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
