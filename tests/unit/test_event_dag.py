"""Unit tests for event-DAG sampling and duration-only replay."""

from __future__ import annotations

import copy
import csv
import json

import pytest

from frontier.analysis.event_dag import (
    DurationOverrides,
    EventDAG,
    EventEdge,
    EventNode,
    compare_replay_to_reference,
    compress_event_dag,
    load_sweep_cases,
    pareto_frontier,
    replay_compressed_event_dag,
    replay_event_dag,
    summarize_sweep_results,
    sweep_event_dag,
    write_sweep_csv,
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


def _chain_dag() -> EventDAG:
    nodes = {
        1: _node(1, "GlobalScheduleEvent", 0.0, order=0),
        2: _node(2, "ReplicaScheduleEvent", 1.0, order=1),
        3: _node(3, "BatchStageEndEvent", 3.0, order=2),
        4: _node(4, "KVCacheTransferStartEvent", 3.0, order=3),
        5: _node(5, "KVCacheTransferEndEvent", 3.5, order=4),
        6: _node(6, "GlobalBatchEndEvent", 3.5, order=5, request_ids=[7]),
    }
    edges = [
        EventEdge(1, 2, 1.0),
        EventEdge(2, 3, 2.0),
        EventEdge(3, 4, 0.0),
        EventEdge(4, 5, 0.5),
        EventEdge(5, 6, 0.0),
    ]
    return EventDAG(
        nodes=nodes,
        edges=edges,
        roots=[1],
        request_arrivals={7: 0.0},
        request_completions={7: 3.5},
    )


def test_baseline_replay_is_exact_and_maps_request_completion() -> None:
    dag = _chain_dag()

    result = replay_event_dag(dag)

    assert result.baseline_valid is True
    assert result.order_changed is False
    assert result.event_times == {
        1: 0.0,
        2: 1.0,
        3: 3.0,
        4: 3.0,
        5: 3.5,
        6: 3.5,
    }
    assert result.request_completions == {7: 3.5}
    assert result.request_e2e == {7: 3.5}


def test_scale_parent_and_edge_overrides() -> None:
    dag = _chain_dag()

    scaled = replay_event_dag(
        dag,
        DurationOverrides(scale_parent={"ReplicaScheduleEvent": 3.0}),
    )
    assert scaled.event_times[3] == pytest.approx(7.0)
    assert scaled.event_times[5] == pytest.approx(7.5)
    assert scaled.request_completions[7] == pytest.approx(7.5)

    edge_scaled = replay_event_dag(
        dag,
        DurationOverrides(
            add_edge_ms={("KVCacheTransferStartEvent", "KVCacheTransferEndEvent"): 250.0}
        ),
    )
    assert edge_scaled.event_times[5] == pytest.approx(3.75)
    assert edge_scaled.request_completions[7] == pytest.approx(3.75)


def test_serialization_round_trip(tmp_path) -> None:
    dag = _chain_dag()
    dag.edges.append(EventEdge(2, 4, 0.0, "resource"))
    path = tmp_path / "dag.json"
    dag.save(path)

    loaded = EventDAG.load(path)

    assert loaded.to_dict() == dag.to_dict()
    assert any(edge.kind == "resource" for edge in loaded.edges)
    assert replay_event_dag(loaded).event_times == replay_event_dag(dag).event_times


def _repeated_motif_dag() -> EventDAG:
    nodes = {}
    edges = []
    for group in range(4):
        base = group * 3 + 1
        start_time = float(group * 10)
        nodes[base] = EventNode(
            base,
            "M2NTransferStartEvent",
            start_time,
            "DECODE_FFN",
            {"batch_id": group},
            base,
        )
        nodes[base + 1] = EventNode(
            base + 1,
            "M2NTransferEndEvent",
            start_time + 1.0,
            "DECODE_FFN",
            {"batch_id": group},
            base + 1,
        )
        nodes[base + 2] = EventNode(
            base + 2,
            "ClusterScheduleEvent",
            start_time + 2.0,
            "DECODE_FFN",
            {"batch_id": group},
            base + 2,
        )
        edges.append(EventEdge(base, base + 1, 1.0))
        edges.append(EventEdge(base + 1, base + 2, 1.0))
    return EventDAG(
        nodes=nodes,
        edges=edges,
        roots=[1],
        request_arrivals={7: 0.0},
        request_completions={7: 8.0},
    )


def test_motif_compression_is_lossless_and_load_expands(tmp_path) -> None:
    dag = _repeated_motif_dag()

    compressed = compress_event_dag(dag, motif_size=3, min_occurrences=3)
    expanded = compressed.expand()

    assert compressed.motifs
    assert compressed.instances
    assert expanded.to_dict() == dag.to_dict()
    assert compressed.compression_stats()["expanded_nodes"] == len(dag.nodes)
    summary = compressed.summary_stats()
    assert summary["expanded_nodes"] == len(dag.nodes)
    assert summary["expanded_edges"] == len(dag.edges)
    assert summary["motifs"] == len(compressed.motifs)
    assert summary["instances"] == len(compressed.instances)
    assert replay_compressed_event_dag(compressed).event_times == replay_event_dag(dag).event_times

    path = tmp_path / "compressed.json"
    compressed.save(path)
    loaded = EventDAG.load(path)
    assert loaded.to_dict() == dag.to_dict()


def test_sweep_replays_each_case() -> None:
    dag = _chain_dag()
    results = sweep_event_dag(
        dag,
        [
            {"name": "double", "scale_all": 2.0},
            {
                "name": "kv",
                "add_edge_ms": {
                    "KVCacheTransferStartEvent->KVCacheTransferEndEvent": 250.0
                },
            },
            {"name": "bad", "scale_all": "not-a-number"},
        ],
    )

    assert results[0]["status"] == "ok"
    assert results[0]["simulation_end_time"] == pytest.approx(7.0)
    assert results[1]["status"] == "ok"
    assert results[1]["simulation_end_time"] == pytest.approx(3.75)
    assert results[2]["status"] == "error"
    assert "scale_all" in results[2]["error"]


def test_sweep_table_csv_and_pareto(tmp_path) -> None:
    dag = _chain_dag()
    results = sweep_event_dag(
        dag,
        [
            {"name": "double", "scale_all": 2.0},
            {"name": "single", "scale_all": 1.0},
            {"name": "bad", "scale_all": "nan"},
        ],
    )
    table = summarize_sweep_results(results)
    assert [row["status"] for row in table] == ["ok", "ok", "error"]
    assert table[0]["mean_request_e2e"] == pytest.approx(7.0)

    path = tmp_path / "sweep.csv"
    write_sweep_csv(results, path)
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["name"] for row in rows] == ["double", "single", "bad"]

    frontier = pareto_frontier(
        [("a", 1.0, 3.0), ("b", 2.0, 2.0), ("c", 3.0, 3.0)]
    )
    assert [point[0] for point in frontier] == ["a", "b"]


def test_load_sweep_cases_from_document(tmp_path) -> None:
    path = tmp_path / "cases.json"
    path.write_text(
        json.dumps(
            {
                "cases": [
                    {"name": "one", "scale_all": 1.5},
                    {"scale_all": 2.0},
                ]
            }
        ),
        encoding="utf-8",
    )

    cases = load_sweep_cases(path)

    assert [case["name"] for case in cases] == ["one", "case_001"]


def test_inconsistent_baseline_is_rejected() -> None:
    dag = _chain_dag()
    # The edge no longer explains node 5's saved timestamp.  Baseline replay
    # must not silently accept an incomplete dependency graph.
    dag.edges = [
        edge if edge.child != 5 else EventEdge(4, 5, 0.0)
        for edge in dag.edges
    ]

    with pytest.raises(ValueError, match="baseline replay mismatch"):
        replay_event_dag(dag)


def test_compare_replay_to_reference() -> None:
    dag = _chain_dag()
    reference = copy.deepcopy(dag)
    reference.nodes[5] = EventNode(
        5,
        "KVCacheTransferEndEvent",
        4.0,
        "MONOLITHIC",
        {},
        4,
    )
    reference.nodes[6] = EventNode(
        6,
        "GlobalBatchEndEvent",
        4.0,
        "MONOLITHIC",
        {"request_ids": [7]},
        5,
    )
    reference.request_completions = {7: 4.0}

    result = replay_event_dag(dag)
    comparison = compare_replay_to_reference(dag, result, reference)

    assert comparison["structure_equal"] is True
    assert comparison["max_event_time_error_ms"] == pytest.approx(500.0)
    assert comparison["max_request_completion_error_ms"] == pytest.approx(500.0)
    assert comparison["simulation_end_error_ms"] == pytest.approx(-500.0)


def test_order_change_is_reported() -> None:
    nodes = {
        1: _node(1, "GlobalScheduleEvent", 0.0, order=0),
        2: _node(2, "ReplicaScheduleEvent", 1.0, order=1),
        3: _node(3, "BatchStageEndEvent", 2.0, order=2),
        4: _node(4, "GlobalBatchEndEvent", 4.0, order=3, request_ids=[7]),
    }
    dag = EventDAG(
        nodes=nodes,
        edges=[
            EventEdge(1, 3, 2.0),
            EventEdge(2, 4, 3.0),
        ],
        roots=[1, 2],
        request_arrivals={7: 0.0},
        request_completions={7: 4.0},
    )

    result = replay_event_dag(
        dag,
        DurationOverrides(scale_parent={"GlobalScheduleEvent": 10.0}),
    )

    assert result.event_times[3] == pytest.approx(20.0)
    assert result.order_changed is True
    assert result.first_order_change == (3, 4)
