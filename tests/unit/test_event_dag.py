"""Unit tests for event-DAG sampling and duration-only replay."""

from __future__ import annotations

import copy
import csv
import json
from types import SimpleNamespace

import pytest

from frontier.analysis.event_dag import (
    DurationOverrides,
    EventDAG,
    EventEdge,
    EventNode,
    compare_replay_to_reference,
    compress_event_dag,
    load_sweep_cases,
    pareto_eligible_rows,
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
    assert result.resource_order_conflict is False


def test_resource_edges_ignore_duration_overrides_and_keep_kind() -> None:
    nodes = {}
    edges = []
    for group in range(4):
        start = group * 2 + 1
        end = start + 1
        time = float(group * 10)
        nodes[start] = _node(start, "ResourceStartEvent", time, order=start)
        nodes[end] = _node(end, "ResourceEndEvent", time, order=end)
        edges.append(EventEdge(start, end, 0.0, "resource"))
        if group:
            edges.append(EventEdge(start - 1, start, 10.0, "causal"))
    dag = EventDAG(
        nodes=nodes,
        edges=edges,
        roots=[1],
        request_arrivals={},
        request_completions={},
    )

    full = replay_event_dag(
        dag,
        DurationOverrides(add_all_ms=100.0),
        validate_baseline=False,
    )
    for group in range(4):
        start = group * 2 + 1
        end = start + 1
        assert full.event_times[start] == pytest.approx(full.event_times[end])

    compressed = compress_event_dag(
        dag,
        motif_size=2,
        min_occurrences=4,
    )
    assert compressed.motifs
    assert compressed.instances
    assert any(
        edge.kind == "resource"
        for motif in compressed.motifs
        for edge in motif.internal_edges
    )
    compressed_result = replay_compressed_event_dag(
        compressed,
        DurationOverrides(add_all_ms=100.0),
        validate_baseline=False,
    )
    for group in range(4):
        start = group * 2 + 1
        end = start + 1
        assert compressed_result.event_times[start] == pytest.approx(
            compressed_result.event_times[end]
        )


def test_negative_causal_delay_is_rejected() -> None:
    with pytest.raises(ValueError, match="negative causal edge delay"):
        replay_event_dag(
            _chain_dag(),
            DurationOverrides(add_all_ms=-100000.0),
        )


def _completion_mapping_dag() -> EventDAG:
    nodes = {
        1: _node(1, "GlobalScheduleEvent", 0.0, order=0),
        2: _node(
            2,
            "GlobalBatchEndEvent",
            1.0,
            order=1,
            request_ids=[7],
        ),
        3: _node(3, "ReplicaScheduleEvent", 2.0, order=2),
    }
    return EventDAG(
        nodes=nodes,
        edges=[EventEdge(1, 2, 1.0), EventEdge(2, 3, 1.0)],
        roots=[1],
        request_arrivals={7: 0.0},
        request_completions={7: 2.0},
        request_completion_events={7: 3},
    )


def test_completion_uses_the_event_that_applied_the_output() -> None:
    dag = _completion_mapping_dag()

    baseline = replay_event_dag(dag)
    assert baseline.request_completions[7] == pytest.approx(2.0)
    assert baseline.request_e2e[7] == pytest.approx(2.0)

    delayed = replay_event_dag(
        dag,
        DurationOverrides(
            add_edge_ms={("GlobalBatchEndEvent", "ReplicaScheduleEvent"): 100.0}
        ),
    )
    assert delayed.request_completions[7] == pytest.approx(2.1)
    assert delayed.simulation_end_time == pytest.approx(2.1)


def test_baseline_completion_mismatch_is_rejected() -> None:
    dag = _completion_mapping_dag()
    dag.request_completion_events = {7: 2}

    with pytest.raises(ValueError, match="baseline completion mismatch"):
        replay_event_dag(dag)


def test_incomplete_request_stays_incomplete() -> None:
    dag = _completion_mapping_dag()
    dag.request_completions = {7: None}
    dag.request_completion_events = {}

    result = replay_event_dag(dag)

    assert result.request_completions[7] is None
    assert result.request_e2e[7] is None


def test_finalize_does_not_access_completed_at_for_pending_request() -> None:
    class FakeRequest:
        id = 7
        arrived_at = 0.0
        completed = False

        @property
        def completed_at(self):
            raise AssertionError("completed_at must not be read for pending requests")

    class FakeSimulator:
        _all_requests = [FakeRequest()]
        _time = 10.0
        _config = SimpleNamespace(
            sys_arch="co-location",
            simulation_mode="offline",
        )

    from frontier.analysis.event_dag import EventDAGRecorder

    dag = EventDAGRecorder().finalize(FakeSimulator())

    assert dag.request_completions[7] is None


def test_unhandled_events_are_excluded_from_end_time() -> None:
    nodes = {
        1: _node(1, "HandledEvent", 0.0, order=0),
        2: _node(2, "QueuedArrivalEvent", 100.0, order=1),
    }
    dag = EventDAG(
        nodes=nodes,
        edges=[],
        roots=[1, 2],
        request_arrivals={},
        request_completions={},
        unhandled_event_ids=[2],
    )

    result = replay_event_dag(dag)

    assert result.simulation_end_time == pytest.approx(0.0)


def test_same_type_events_with_different_identity_are_not_id_aligned() -> None:
    baseline = EventDAG(
        nodes={
            1: _node(1, "GlobalScheduleEvent", 0.0, order=0),
            2: EventNode(
                2,
                "M2NTransferStartEvent",
                1.0,
                "DECODE_ATTN",
                {"replica_id": 0, "request_ids": [7]},
                1,
            ),
            3: _node(
                3,
                "GlobalBatchEndEvent",
                1.0,
                order=2,
                request_ids=[7],
            ),
        },
        edges=[EventEdge(1, 2, 1.0), EventEdge(2, 3, 0.0)],
        roots=[1],
        request_arrivals={7: 0.0},
        request_completions={7: 1.0},
        request_completion_events={7: 3},
    )
    reference = copy.deepcopy(baseline)
    reference.nodes[2] = EventNode(
        2,
        "M2NTransferStartEvent",
        1.0,
        "DECODE_ATTN",
        {"replica_id": 1, "request_ids": [7]},
        1,
    )

    result = replay_event_dag(baseline)
    comparison = compare_replay_to_reference(baseline, result, reference)

    assert comparison["structure_equal"] is True
    assert comparison["event_id_aligned"] is False
    assert comparison["event_identity_mismatch_count"] == 1
    assert comparison["max_event_time_error_ms"] is None
    assert comparison["max_request_completion_error_ms"] == pytest.approx(0.0)


def test_compare_without_common_requests_reports_no_completion_error() -> None:
    baseline = EventDAG(
        nodes={
            1: _node(
                1,
                "GlobalBatchEndEvent",
                1.0,
                order=0,
                request_ids=[1],
            )
        },
        edges=[],
        roots=[1],
        request_arrivals={1: 0.0},
        request_completions={1: 1.0},
        request_completion_events={1: 1},
    )
    reference = EventDAG(
        nodes={
            1: _node(
                1,
                "GlobalBatchEndEvent",
                1.0,
                order=0,
                request_ids=[2],
            )
        },
        edges=[],
        roots=[1],
        request_arrivals={2: 0.0},
        request_completions={2: 1.0},
        request_completion_events={2: 1},
    )

    result = replay_event_dag(baseline)
    comparison = compare_replay_to_reference(baseline, result, reference)

    assert comparison["common_request_count"] == 0
    assert comparison["max_request_completion_error_ms"] is None
    assert comparison["request_ids_missing_in_reference"] == [1]
    assert comparison["request_ids_extra_in_reference"] == [2]


def test_compressed_validation_rejects_bad_payloads() -> None:
    from frontier.analysis.event_dag_motifs import CompressedEventDAG

    dag = _repeated_motif_dag()
    compressed = compress_event_dag(dag, motif_size=3, min_occurrences=3)

    bad_schema = compressed.to_dict()
    bad_schema["schema_version"] = 999
    with pytest.raises(ValueError, match="schema_version"):
        CompressedEventDAG.from_dict(bad_schema)

    bad_motif = compressed.to_dict()
    bad_motif["instances"][0]["motif_index"] = 999
    with pytest.raises(ValueError, match="missing motif_index"):
        CompressedEventDAG.from_dict(bad_motif)

    duplicate = compressed.to_dict()
    node_id = duplicate["instances"][0]["node_ids"][0]
    duplicate["loose_nodes"].append(
        {
            "id": node_id,
            "type": "DuplicateEvent",
            "time": 0.0,
            "target": "MONOLITHIC",
            "details": {},
            "order": 999,
        }
    )
    with pytest.raises(ValueError, match="duplicate node id"):
        CompressedEventDAG.from_dict(duplicate)

    bad_edge = compressed.to_dict()
    bad_edge["loose_edges"].append(
        {
            "parent": 999,
            "child": duplicate["instances"][0]["node_ids"][0],
            "delay": 0.0,
            "kind": "causal",
        }
    )
    with pytest.raises(ValueError, match="missing node"):
        CompressedEventDAG.from_dict(bad_edge)


def test_record_promoted_events_adds_explicit_dependency() -> None:
    from frontier.analysis.event_dag import EventDAGRecorder

    class FakeEvent:
        def __init__(self, event_id: int, event_type: str, time: float) -> None:
            self.id = event_id
            self.time = time
            self._event_type = event_type

        def get_target_cluster(self):
            return None

        def to_dict(self):
            return {"event_type": self._event_type}

    recorder = EventDAGRecorder()
    parent = FakeEvent(1, "ParentEvent", 0.0)
    promoted = FakeEvent(2, "ClusterScheduleEvent", 0.0)

    recorder.record_event(parent, [])
    recorder.record_promoted_events(parent, [promoted])

    dag = recorder.finalize()
    assert EventEdge(1, 2, 0.0, "anchor") in dag.edges
    assert dag.unhandled_event_ids == [2]

    recorder.record_event(promoted, [])
    handled_dag = recorder.finalize()
    assert handled_dag.unhandled_event_ids == []


def test_recorder_maps_completion_to_the_event_that_applied_it() -> None:
    from frontier.analysis.event_dag import EventDAGRecorder

    class FakeEvent:
        def __init__(self, event_id: int, event_type: str, time: float) -> None:
            self.id = event_id
            self.time = time
            self._event_type = event_type

        def get_target_cluster(self):
            return None

        def to_dict(self):
            return {"event_type": self._event_type}

    class FakeRequest:
        def __init__(self):
            self.id = 7
            self.arrived_at = 0.0
            self.completed = False
            self.completed_at = 0.0
            self.observer = None

        def set_completion_observer(self, observer):
            self.observer = observer

    class FakeSimulator:
        _all_requests = [FakeRequest()]
        _time = 2.0
        _config = SimpleNamespace(
            sys_arch="pd-af-disaggregation",
            simulation_mode="offline",
        )

    simulator = FakeSimulator()
    request = simulator._all_requests[0]
    recorder = EventDAGRecorder()
    recorder.attach_simulator(simulator)

    first = FakeEvent(1, "GlobalBatchEndEvent", 1.0)
    second = FakeEvent(2, "ReplicaScheduleEvent", 2.0)
    recorder.begin_event(first)
    recorder.record_event(first, [])
    recorder.begin_event(second)
    request.completed = True
    request.completed_at = 2.0
    request.observer(request, 2.0)
    recorder.record_event(second, [])

    dag = recorder.finalize(simulator)

    assert dag.request_completion_events == {7: 2}
    assert dag.request_completions == {7: 2.0}


def test_terminal_pdaf_promotion_returns_injected_events() -> None:
    from collections import deque

    from frontier.simulator import Simulator
    from frontier.types import ClusterType

    class FakeDecodeFfnScheduler:
        _m2n_waiting_by_layer = {}
        _m2n_ready_groups = deque([object(), object()])

        def _promote_incomplete_m2n_groups_with_idle_lanes(self, logger):
            return 0

    class FakeSimulator:
        _global_scheduler = SimpleNamespace(
            _cluster_schedulers={
                ClusterType.DECODE_FFN: FakeDecodeFfnScheduler(),
            }
        )
        _time = 5.0
        _event_queue = []
        _event_dag_recorder = None

        def _add_event(self, event):
            self._event_queue.append(event)

    simulator = FakeSimulator()
    events = Simulator._try_promote_terminal_pdaf_scheduler_work(simulator)

    assert len(events) == 2
    assert len(simulator._event_queue) == 2
    assert all(
        event.__class__.__name__ == "ClusterScheduleEvent"
        for event in events
    )


def test_compressed_replay_uses_completion_event_mapping() -> None:
    dag = _completion_mapping_dag()
    compressed = compress_event_dag(
        dag,
        motif_size=2,
        min_occurrences=2,
    )

    baseline = replay_compressed_event_dag(compressed)
    assert baseline.request_completions[7] == pytest.approx(2.0)

    delayed = replay_compressed_event_dag(
        compressed,
        DurationOverrides(
            add_edge_ms={("GlobalBatchEndEvent", "ReplicaScheduleEvent"): 100.0}
        ),
    )
    assert delayed.request_completions[7] == pytest.approx(2.1)


def test_resource_order_conflict_is_reported_before_resource_constraints() -> None:
    dag = EventDAG(
        nodes={
            1: _node(1, "ParentEvent", 0.0, order=0),
            2: _node(2, "AEvent", 1.0, order=1),
            3: _node(3, "BEvent", 2.0, order=2),
        },
        edges=[
            EventEdge(1, 2, 1.0, "causal"),
            EventEdge(2, 3, 0.0, "resource"),
        ],
        roots=[1, 3],
        request_arrivals={},
        request_completions={},
    )
    overrides = DurationOverrides(
        add_edge_ms={("ParentEvent", "AEvent"): 2000.0}
    )

    baseline = replay_event_dag(dag)
    assert baseline.resource_order_conflict is False

    delayed = replay_event_dag(dag, overrides)
    assert delayed.event_times[2] == pytest.approx(3.0)
    # B is an initial queue event with its own time; the resource edge from A
    # must not replace it.  The real queue would run B before delayed A.
    assert delayed.event_times[3] == pytest.approx(2.0)
    assert delayed.resource_order_conflict is True
    assert delayed.first_resource_order_change == (2, 3)
    assert delayed.order_changed is True

    compressed = compress_event_dag(dag, motif_size=2, min_occurrences=2)
    compressed_delayed = replay_compressed_event_dag(compressed, overrides)
    assert compressed_delayed.resource_order_conflict is True
    assert compressed_delayed.first_resource_order_change == (2, 3)


def test_child_events_remain_unhandled_until_dispatched() -> None:
    from frontier.analysis.event_dag import EventDAGRecorder

    class FakeEvent:
        def __init__(self, event_id: int, event_type: str, time: float) -> None:
            self.id = event_id
            self.time = time
            self._event_type = event_type

        def get_target_cluster(self):
            return None

        def to_dict(self):
            return {"event_type": self._event_type}

    recorder = EventDAGRecorder()
    parent = FakeEvent(1, "ParentEvent", 0.0)
    child = FakeEvent(2, "ChildEvent", 10.0)

    recorder.record_event(parent, [child])
    pending = recorder.finalize()
    assert pending.unhandled_event_ids == [2]
    assert replay_event_dag(pending).simulation_end_time == pytest.approx(0.0)

    recorder.record_event(child, [])
    handled = recorder.finalize()
    assert handled.unhandled_event_ids == []
    assert replay_event_dag(handled).simulation_end_time == pytest.approx(10.0)


def test_skipped_baseline_validation_is_reported() -> None:
    dag = _chain_dag()
    assert replay_event_dag(dag, validate_baseline=False).baseline_valid is False

    compressed = compress_event_dag(dag, motif_size=2, min_occurrences=2)
    assert (
        replay_compressed_event_dag(
            compressed,
            validate_baseline=False,
        ).baseline_valid
        is False
    )


def test_compare_reference_end_fallback_excludes_unhandled_events() -> None:
    baseline = _chain_dag()
    reference = copy.deepcopy(baseline)
    reference.metadata.pop("simulation_time", None)
    reference.nodes[99] = _node(99, "QueuedEvent", 100.0, order=99)
    reference.unhandled_event_ids = [99]

    result = replay_event_dag(baseline)
    comparison = compare_replay_to_reference(baseline, result, reference)

    assert comparison["reference_simulation_end_time"] == pytest.approx(3.5)
    assert comparison["simulation_end_error_ms"] == pytest.approx(0.0)


def test_dispatch_order_detects_sub_nanosecond_reorder() -> None:
    dag = EventDAG(
        nodes={
            1: _node(1, "ParentEvent", 0.0, order=0),
            2: _node(2, "AEvent", 1.0000000001, order=1),
            3: _node(3, "BEvent", 1.0000000002, order=2),
        },
        edges=[EventEdge(1, 2, 1.0000000001, "causal")],
        roots=[1, 3],
        request_arrivals={},
        request_completions={},
        dispatch_order=[1, 2, 3],
    )

    result = replay_event_dag(
        dag,
        DurationOverrides(
            add_edge_ms={("ParentEvent", "AEvent"): 0.0000003}
        ),
    )

    assert result.event_times[2] == pytest.approx(1.0000000004)
    assert result.event_times[3] == pytest.approx(1.0000000002)
    assert result.order_changed is True
    assert result.first_order_change == (2, 3)


def test_truncation_guard_preserves_the_overshoot_event() -> None:
    dag = EventDAG(
        nodes={
            1: _node(1, "ParentEvent", 0.0, order=0),
            2: _node(
                2,
                "GlobalBatchEndEvent",
                4.0,
                order=1,
                request_ids=[7],
            ),
            3: _node(
                3,
                "ClusterBatchEndEvent",
                6.0,
                order=2,
                request_ids=[8],
            ),
        },
        edges=[
            EventEdge(1, 2, 4.0, "causal"),
            EventEdge(1, 3, 6.0, "causal"),
        ],
        roots=[1],
        metadata={"time_limit": 5.0, "time_limit_reached": True},
        request_arrivals={7: 0.0, 8: 0.0},
        request_completions={7: 4.0, 8: 6.0},
        request_completion_events={7: 2, 8: 3},
        dispatch_order=[1, 2, 3],
    )

    baseline = replay_event_dag(dag)
    assert baseline.truncation_invalid is False
    assert baseline.request_completions[7] == pytest.approx(4.0)
    assert baseline.request_completions[8] == pytest.approx(6.0)
    assert baseline.simulation_end_time == pytest.approx(6.0)

    delayed = replay_event_dag(
        dag,
        DurationOverrides(
            add_edge_ms={("ParentEvent", "GlobalBatchEndEvent"): 3000.0}
        ),
    )

    assert delayed.event_times[2] == pytest.approx(7.0)
    assert delayed.event_times[3] == pytest.approx(6.0)
    assert delayed.truncation_invalid is True
    assert delayed.truncation_reason
    assert delayed.request_completions[7] is None
    assert delayed.request_completions[8] == pytest.approx(6.0)
    assert delayed.simulation_end_time == pytest.approx(6.0)


def test_pareto_eligible_rows_excludes_invalid_cases() -> None:
    from frontier.analysis.event_dag import pareto_eligible_rows

    rows = [
        {
            "name": "valid",
            "order_changed": False,
            "truncation_invalid": False,
        },
        {
            "name": "reordered",
            "order_changed": True,
            "truncation_invalid": False,
        },
        {
            "name": "truncated",
            "order_changed": False,
            "truncation_invalid": True,
        },
        {
            "name": "resource_conflict",
            "order_changed": False,
            "resource_order_conflict": True,
            "truncation_invalid": False,
        },
    ]

    assert [row["name"] for row in pareto_eligible_rows(rows)] == ["valid"]


def test_record_simulation_applies_the_config_seed(monkeypatch) -> None:
    from frontier.analysis.event_dag import record_simulation

    seeds = []

    class FakeSimulator:
        def __init__(self, config):
            self._config = config
            self._time = 0.0
            self._event_queue = []
            self._all_requests = []

        def set_event_dag_recorder(self, recorder):
            return None

        def run(self):
            return None

    monkeypatch.setattr(
        "frontier.utils.random.set_seeds",
        lambda seed: seeds.append(seed),
    )
    monkeypatch.setattr("frontier.simulator.Simulator", FakeSimulator)
    config = SimpleNamespace(
        seed=123,
        sys_arch="co-location",
        simulation_mode="offline",
    )

    record_simulation(config)

    assert seeds == [123]


def test_dispatch_order_round_trips_and_validates(tmp_path) -> None:
    dag = _chain_dag()
    dag.dispatch_order = [1, 2, 3, 4, 5, 6]
    path = tmp_path / "dag.json"
    dag.save(path)

    loaded = EventDAG.load(path)
    assert loaded.dispatch_order == [1, 2, 3, 4, 5, 6]

    loaded.dispatch_order = [1, 1]
    with pytest.raises(ValueError, match="dispatch_order contains duplicate"):
        loaded.validate()


def test_completion_status_mismatch_uses_replay_not_baseline() -> None:
    baseline = _chain_dag()
    reference = copy.deepcopy(baseline)
    replay = replay_event_dag(baseline)
    replay.request_completions[7] = None
    replay.request_e2e[7] = None

    comparison = compare_replay_to_reference(baseline, replay, reference)

    assert comparison["replay_completed_request_count"] == 0
    assert comparison["reference_completed_request_count"] == 1
    assert comparison["request_completion_status_mismatches"] == [7]
    assert comparison["request_completion_status_mismatch_count"] == 1
    assert comparison["common_completed_request_count"] == 0
    assert comparison["max_request_completion_error_ms"] is None


def test_anchor_edge_participates_in_causal_order_diagnostics() -> None:
    dag = EventDAG(
        nodes={
            1: _node(1, "ParentEvent", 0.0, order=0),
            2: _node(2, "AEvent", 1.0, order=1),
            3: _node(3, "ClusterScheduleEvent", 1.0, order=2),
        },
        edges=[
            EventEdge(1, 2, 1.0, "causal"),
            EventEdge(2, 3, 0.0, "anchor"),
        ],
        roots=[1],
        request_arrivals={},
        request_completions={},
        dispatch_order=[1, 2, 3],
    )

    result = replay_event_dag(
        dag,
        DurationOverrides(
            add_edge_ms={("ParentEvent", "AEvent"): 1000.0}
        ),
    )

    assert result.event_times[2] == pytest.approx(2.0)
    assert result.event_times[3] == pytest.approx(2.0)
    assert result.order_changed is False
    assert result.resource_order_conflict is False


def test_motif_compression_preserves_dispatch_order() -> None:
    dag = _repeated_motif_dag()
    dag.dispatch_order = sorted(dag.nodes)

    compressed = compress_event_dag(dag, motif_size=3, min_occurrences=3)

    assert compressed.motifs
    assert compressed.dispatch_order == dag.dispatch_order
    assert compressed.expand().dispatch_order == dag.dispatch_order


def test_time_limit_applies_when_baseline_finished_before_limit() -> None:
    dag = EventDAG(
        nodes={
            1: _node(1, "ParentEvent", 0.0, order=0),
            2: _node(
                2, "GlobalBatchEndEvent", 1.0, order=1, request_ids=[7]
            ),
            3: _node(
                3, "GlobalBatchEndEvent", 2.0, order=2, request_ids=[8]
            ),
            4: _node(
                4, "GlobalBatchEndEvent", 3.0, order=3, request_ids=[9]
            ),
        },
        edges=[
            EventEdge(1, 2, 1.0, "causal"),
            EventEdge(1, 3, 2.0, "causal"),
            EventEdge(1, 4, 3.0, "causal"),
        ],
        roots=[1],
        metadata={"time_limit": 4.0, "time_limit_reached": False},
        request_arrivals={7: 0.0, 8: 0.0, 9: 0.0},
        request_completions={7: 1.0, 8: 2.0, 9: 3.0},
        request_completion_events={7: 2, 8: 3, 9: 4},
        dispatch_order=[1, 2, 3, 4],
    )

    baseline = replay_event_dag(dag)
    assert baseline.truncation_invalid is False
    assert baseline.simulation_end_time == pytest.approx(3.0)

    scaled = replay_event_dag(dag, DurationOverrides(scale_all=3.0))
    assert scaled.event_times[3] == pytest.approx(6.0)
    assert scaled.truncation_invalid is True
    assert scaled.request_completions[7] == pytest.approx(3.0)
    assert scaled.request_completions[8] == pytest.approx(6.0)
    assert scaled.request_completions[9] is None
    assert scaled.simulation_end_time == pytest.approx(6.0)


def test_sweep_reports_unmatched_explicit_overrides() -> None:
    dag = _chain_dag()
    results = sweep_event_dag(
        dag,
        [
            {
                "name": "bad",
                "scale_parent": {"NoSuchEvent": 1.1},
            },
            {
                "name": "good",
                "scale_parent": {"ReplicaScheduleEvent": 1.1},
            },
        ],
    )

    assert results[0]["unmatched_overrides"] == [
        "scale_parent:NoSuchEvent"
    ]
    assert results[1]["unmatched_overrides"] == []

    rows = summarize_sweep_results(results)
    assert [
        row["name"] for row in pareto_eligible_rows(rows)
    ] == ["good"]

    compressed = compress_event_dag(
        dag,
        motif_size=2,
        min_occurrences=2,
    )
    compressed_results = sweep_event_dag(
        compressed,
        [{"name": "bad", "scale_edge": {"NoSuch->Edge": 1.1}}],
    )
    assert compressed_results[0]["unmatched_overrides"] == [
        "scale_edge:NoSuch->Edge"
    ]
