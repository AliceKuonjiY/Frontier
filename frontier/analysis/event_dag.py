"""Event-DAG sampling and duration-only replay for Frontier.

This module records the causal event graph of one sequential simulation.  A
saved graph can be replayed with new edge delays when only durations change;
the replay recomputes event timestamps along the original causal DAG.  It does
not re-run scheduling, so it is valid only while event order and resource
ordering stay unchanged.

Usage::

    python -m frontier.analysis.event_dag record --graph run.json -- \
        --simulation_mode offline --sys_arch co-location ...

    python -m frontier.analysis.event_dag replay --graph run.json \
        --scale-parent ReplicaStageScheduleEvent=1.2 \
        --add-edge-ms KVCacheTransferStartEvent->KVCacheTransferEndEvent=4.5
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

SCHEMA_VERSION = 1
_EVENT_TIME_EPS = 1e-9

# These flags choose where artifacts are written, not what the simulation
# computes.  They are excluded from the reuse fingerprint so a baseline and
# its reference run share the same base configuration hash.
_FINGERPRINT_IGNORED_VALUE_FLAGS = {
    "--metrics_config_output_dir",
    "--metrics_config_cache_dir",
    "--metrics_config_run_id",
    "--log_level",
}


def simulation_fingerprint(frontier_args: Sequence[str]) -> str:
    """Return a stable hash of the simulation-affecting Frontier arguments."""

    normalized: List[str] = []
    tokens = [str(token) for token in frontier_args]
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if token in _FINGERPRINT_IGNORED_VALUE_FLAGS:
            index += 2
            continue
        if token.startswith("--") and "=" in token:
            flag, _value = token.split("=", 1)
            if flag in _FINGERPRINT_IGNORED_VALUE_FLAGS:
                index += 1
                continue
        normalized.append(token)
        index += 1
    payload = json.dumps(
        normalized,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _jsonable(value: Any, depth: int = 0) -> Any:
    if depth > 8:
        return repr(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Mapping):
        return {
            str(key): _jsonable(item, depth + 1)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_jsonable(item, depth + 1) for item in value]
    return repr(value)


def _event_details(event: Any) -> Dict[str, Any]:
    """Return a compact, JSON-safe description of one event."""

    try:
        details = event.to_dict()
    except Exception as exc:  # pragma: no cover - diagnostic fallback
        details = {"to_dict_error": f"{type(exc).__name__}: {exc}"}
    if not isinstance(details, dict):
        details = {"to_dict": details}
    details = _jsonable(details)

    # GlobalBatchEndEvent inherits the base to_dict, which carries no request
    # identity.  Preserve the batch/request identity needed for completion
    # mapping without storing the mutable Batch object itself.
    for attr_name, detail_name in (
        ("_cluster_type", "cluster_type"),
        ("_replica_id", "replica_id"),
        ("_replica_local_id", "replica_local_id"),
        ("_stage_id", "stage_id"),
        ("_source_cluster_type", "source_cluster_type"),
        ("_target_cluster_type", "target_cluster_type"),
        ("_source_replica_id", "source_replica_id"),
        ("_source_replica_local_id", "source_replica_local_id"),
        ("_target_execution_replica_id", "target_execution_replica_id"),
        ("_target_execution_replica_local_id", "target_execution_replica_local_id"),
        ("_afd_stage_idx", "afd_stage_idx"),
        ("_layer_id", "layer_id"),
    ):
        value = _detail_scalar(getattr(event, attr_name, None))
        if value is not None:
            details.setdefault(detail_name, value)

    batch = getattr(event, "_batch", None)
    if batch is not None:
        details.setdefault("batch_id", getattr(batch, "id", None))
        details.setdefault("batch_global_id", getattr(batch, "global_id", None))
        requests = getattr(batch, "requests", None)
        if isinstance(requests, (list, tuple)):
            details.setdefault(
                "request_ids",
                [int(request.id) for request in requests],
            )

    transfer_info = getattr(event, "_transfer_info", None)
    if transfer_info is not None:
        for attr_name in (
            "source_cluster_type",
            "target_cluster_type",
            "source_replica_id",
            "source_replica_local_id",
            "target_execution_replica_id",
            "target_execution_replica_local_id",
            "layer_id",
            "pipeline_stage",
            "afd_stage_idx",
        ):
            value = _detail_scalar(getattr(transfer_info, attr_name, None))
            if value is not None:
                details.setdefault(attr_name, value)
    return details


def _detail_scalar(value: Any) -> Any:
    if value is None:
        return None
    name = getattr(value, "name", None)
    if isinstance(name, str):
        return name
    return value


def _int_or_none(value: Any) -> Optional[int]:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _event_resource_scope(
    event: Any,
    details: Optional[Mapping[str, Any]] = None,
) -> Optional[Tuple[Any, ...]]:
    """Return the execution scope an event occupies, when it has one.

    Scope keys intentionally include only durable execution identity (cluster,
    replica, lane, stage), never a batch or request.  Consecutive events on one
    scope get a zero-delay resource edge, which lets replay propagate a delayed
    predecessor even when the scheduler queue had no explicit causal edge.
    """

    if details is None:
        details = _event_details(event)
    target_cluster = details.get("target_cluster_type")
    target_replica = _int_or_none(details.get("target_execution_replica_id"))
    if target_cluster and target_replica is not None:
        return (
            "target",
            target_cluster,
            target_replica,
            _int_or_none(details.get("target_execution_replica_local_id")),
            details.get("pipeline_stage"),
            details.get("layer_id"),
        )

    cluster = details.get("cluster_type") or details.get("source_cluster_type")
    replica = _int_or_none(
        details.get("replica_id", details.get("source_replica_id"))
    )
    if cluster is None or replica is None:
        return None
    lane = _int_or_none(
        details.get(
            "replica_local_id",
            details.get("source_replica_local_id"),
        )
    )
    return (
        "event",
        cluster,
        replica,
        lane,
        _int_or_none(details.get("stage_id")),
    )


@dataclass(frozen=True)
class EventNode:
    id: int
    type: str
    time: float
    target: Optional[str]
    details: Mapping[str, Any]
    order: int


@dataclass(frozen=True)
class EventEdge:
    parent: int
    child: int
    delay: float
    kind: str = "causal"


@dataclass
class EventDAG:
    nodes: Dict[int, EventNode]
    edges: List[EventEdge]
    roots: List[int]
    metadata: Dict[str, Any] = field(default_factory=dict)
    request_arrivals: Dict[int, float] = field(default_factory=dict)
    request_completions: Dict[int, Optional[float]] = field(default_factory=dict)
    request_completion_events: Dict[int, int] = field(default_factory=dict)
    unhandled_event_ids: List[int] = field(default_factory=list)
    dispatch_order: List[int] = field(default_factory=list)
    schema_version: int = SCHEMA_VERSION

    def validate(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported EventDAG schema_version={self.schema_version!r}; "
                f"expected {SCHEMA_VERSION}"
            )
        for node_id, node in self.nodes.items():
            if int(node_id) != node.id:
                raise ValueError(f"EventDAG node key/id mismatch: {node_id} != {node.id}")
            if not math.isfinite(node.time):
                raise ValueError(f"EventDAG node {node.id} has non-finite time")
        for edge in self.edges:
            if edge.parent not in self.nodes or edge.child not in self.nodes:
                raise ValueError(
                    "EventDAG edge references a missing node: "
                    f"{edge.parent} -> {edge.child}"
                )
            if not math.isfinite(edge.delay):
                raise ValueError(
                    f"EventDAG edge {edge.parent}->{edge.child} has non-finite delay"
                )
            if edge.kind not in {"causal", "resource", "anchor"}:
                raise ValueError(
                    f"EventDAG edge {edge.parent}->{edge.child} has unknown kind "
                    f"{edge.kind!r}"
                )
        for root in self.roots:
            if root not in self.nodes:
                raise ValueError(f"EventDAG root references a missing node: {root}")
        dispatched = set()
        for raw_node_id in self.dispatch_order:
            node_id = int(raw_node_id)
            if node_id not in self.nodes:
                raise ValueError(
                    "EventDAG dispatch_order references a missing node: "
                    f"{node_id}"
                )
            if node_id in dispatched:
                raise ValueError(
                    "EventDAG dispatch_order contains duplicate node "
                    f"{node_id}"
                )
            dispatched.add(node_id)
        unhandled = set()
        for raw_node_id in self.unhandled_event_ids:
            node_id = int(raw_node_id)
            if node_id not in self.nodes:
                raise ValueError(
                    "EventDAG unhandled_event_ids references a missing node: "
                    f"{node_id}"
                )
            if node_id in unhandled:
                raise ValueError(
                    f"EventDAG unhandled_event_ids contains duplicate node {node_id}"
                )
            if node_id in dispatched:
                raise ValueError(
                    "EventDAG node appears in both dispatch_order and "
                    f"unhandled_event_ids: {node_id}"
                )
            unhandled.add(node_id)
        for request_id, raw_event_id in self.request_completion_events.items():
            event_id = int(raw_event_id)
            if int(request_id) != request_id:
                raise ValueError(
                    "EventDAG request_completion_events key must be an int: "
                    f"{request_id!r}"
                )
            if int(request_id) not in self.request_arrivals:
                raise ValueError(
                    "EventDAG request_completion_events references an unknown "
                    f"request: {request_id}"
                )
            if event_id not in self.nodes:
                raise ValueError(
                    "EventDAG request_completion_events references a missing "
                    f"event: request={request_id}, event={event_id}"
                )
            if event_id in unhandled:
                raise ValueError(
                    "EventDAG request_completion_events references an unhandled "
                    f"event: request={request_id}, event={event_id}"
                )

    def structure_equal(self, other: "EventDAG") -> bool:
        """Return whether two DAGs have the same event and edge topology."""

        if set(self.nodes) != set(other.nodes):
            return False
        if any(
            self.nodes[node_id].type != other.nodes[node_id].type
            for node_id in self.nodes
        ):
            return False
        self_edges = {(edge.parent, edge.child, edge.kind) for edge in self.edges}
        other_edges = {(edge.parent, edge.child, edge.kind) for edge in other.edges}
        return self_edges == other_edges

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "metadata": _jsonable(self.metadata),
            "nodes": [
                {
                    "id": node.id,
                    "type": node.type,
                    "time": node.time,
                    "target": node.target,
                    "details": _jsonable(node.details),
                    "order": node.order,
                }
                for node in sorted(self.nodes.values(), key=lambda item: item.id)
            ],
            "edges": [
                {
                    "parent": edge.parent,
                    "child": edge.child,
                    "delay": edge.delay,
                    "kind": edge.kind,
                }
                for edge in self.edges
            ],
            "roots": list(self.roots),
            "request_arrivals": {
                str(key): value for key, value in sorted(self.request_arrivals.items())
            },
            "request_completions": {
                str(key): value for key, value in sorted(self.request_completions.items())
            },
            "request_completion_events": {
                str(key): int(value)
                for key, value in sorted(self.request_completion_events.items())
            },
            "unhandled_event_ids": sorted(int(value) for value in self.unhandled_event_ids),
            "dispatch_order": [int(value) for value in self.dispatch_order],
        }

    def save(self, path: str | Path) -> None:
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(self.to_dict(), indent=2, sort_keys=True),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> "EventDAG":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(payload)

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "EventDAG":
        if not isinstance(payload, Mapping):
            raise ValueError("EventDAG file must contain a JSON object")
        if payload.get("format") == "frontier.event_dag.compressed":
            from frontier.analysis.event_dag_motifs import CompressedEventDAG

            return CompressedEventDAG.from_dict(payload).expand()
        nodes = {}
        for raw in payload.get("nodes", []):
            node = EventNode(
                id=int(raw["id"]),
                type=str(raw["type"]),
                time=float(raw["time"]),
                target=None if raw.get("target") is None else str(raw["target"]),
                details=dict(raw.get("details") or {}),
                order=int(raw.get("order", raw["id"])),
            )
            if node.id in nodes:
                raise ValueError(f"Duplicate EventDAG node id={node.id}")
            nodes[node.id] = node
        edges = [
            EventEdge(
                parent=int(raw["parent"]),
                child=int(raw["child"]),
                delay=float(raw["delay"]),
                kind=str(raw.get("kind", "causal")),
            )
            for raw in payload.get("edges", [])
        ]
        dag = cls(
            nodes=nodes,
            edges=edges,
            roots=[int(value) for value in payload.get("roots", [])],
            metadata=dict(payload.get("metadata") or {}),
            request_arrivals={
                int(key): float(value)
                for key, value in (payload.get("request_arrivals") or {}).items()
            },
            request_completions={
                int(key): None if value is None else float(value)
                for key, value in (payload.get("request_completions") or {}).items()
            },
            request_completion_events={
                int(key): int(value)
                for key, value in (
                    payload.get("request_completion_events") or {}
                ).items()
            },
            unhandled_event_ids=[
                int(value) for value in payload.get("unhandled_event_ids", [])
            ],
            dispatch_order=[
                int(value) for value in payload.get("dispatch_order", [])
            ],
            schema_version=int(payload.get("schema_version", SCHEMA_VERSION)),
        )
        dag.validate()
        return dag


class EventDAGRecorder:
    """Record handled events and their returned child events."""

    def __init__(
        self,
        metadata: Optional[Mapping[str, Any]] = None,
        *,
        record_resource_edges: bool = True,
    ) -> None:
        self._nodes: Dict[int, EventNode] = {}
        self._edges: List[EventEdge] = []
        self._edge_keys: set[Tuple[int, int]] = set()
        self._roots: List[int] = []
        self._next_order = 0
        self._record_resource_edges = bool(record_resource_edges)
        self._last_event_by_resource: Dict[Tuple[Any, ...], int] = {}
        self._completion_events: Dict[int, int] = {}
        self._dispatch_order: List[int] = []
        self._simulator: Any = None
        self._current_event_id: Optional[int] = None
        self.metadata: Dict[str, Any] = dict(metadata or {})

    def attach_simulator(self, simulator: Any) -> None:
        """Attach the running simulator and subscribe to completion transitions."""

        self._simulator = simulator
        for request in getattr(simulator, "_all_requests", ()) or ():
            setter = getattr(request, "set_completion_observer", None)
            if callable(setter):
                setter(self._on_request_completed)

    def begin_event(self, event: Any) -> None:
        """Remember which event is currently being handled."""

        self._current_event_id = int(event.id)

    def _on_request_completed(self, request: Any, _time: float) -> None:
        """Bind a request completion to the event that applied it."""

        if self._current_event_id is None:
            return
        self._completion_events[int(request.id)] = self._current_event_id

    def _record_node(
        self,
        event: Any,
        *,
        refresh_details: bool = False,
    ) -> Mapping[str, Any]:
        event_id = int(event.id)
        if event_id in self._nodes:
            if refresh_details:
                previous = self._nodes[event_id]
                details = _event_details(event)
                self._nodes[event_id] = EventNode(
                    id=previous.id,
                    type=previous.type,
                    time=previous.time,
                    target=previous.target,
                    details=details,
                    order=previous.order,
                )
                return details
            return self._nodes[event_id].details
        details = _event_details(event)
        self._nodes[event_id] = EventNode(
            id=event_id,
            type=type(event).__name__,
            time=float(event.time),
            target=getattr(event.get_target_cluster(), "name", None),
            details=details,
            order=self._next_order,
        )
        self._next_order += 1
        return details

    def record_roots(self, event_queue: Iterable[Any]) -> None:
        for _priority, event in event_queue:
            self._record_node(event)
            event_id = int(event.id)
            if event_id not in self._roots:
                self._roots.append(event_id)

    def record_event(self, event: Any, children: Optional[Sequence[Any]]) -> None:
        event_id = int(event.id)
        details = self._record_node(event, refresh_details=True)
        self._dispatch_order.append(event_id)
        self._record_resource_edge(event, details=details)
        for child in children or ():
            self._record_node(child)
            child_id = int(child.id)
            key = (event_id, child_id)
            if key in self._edge_keys:
                continue
            self._edge_keys.add(key)
            self._edges.append(
                EventEdge(
                    parent=event_id,
                    child=child_id,
                    delay=float(child.time) - float(event.time),
                    kind="causal",
                )
            )

    def record_promoted_events(
        self,
        parent_event: Any,
        promoted_events: Sequence[Any],
        *,
        delay: Optional[float] = None,
    ) -> None:
        """Record queue-drain promotion events with an explicit dependency.

        PD-AF terminal promotion injects a ``ClusterScheduleEvent`` after the
        event queue drains.  That event has no causal parent and no replica
        scope, so without this edge replay would pin it at its saved time.
        """

        parent_id = None
        if parent_event is not None:
            self._record_node(parent_event)
            parent_id = int(parent_event.id)
        for child in promoted_events:
            self._record_node(child)
            child_id = int(child.id)
            if parent_id is None:
                if child_id not in self._roots:
                    self._roots.append(child_id)
                continue
            key = (parent_id, child_id)
            if key in self._edge_keys:
                continue
            self._edge_keys.add(key)
            edge_delay = float(delay) if delay is not None else 0.0
            self._edges.append(
                EventEdge(
                    parent=parent_id,
                    child=child_id,
                    delay=edge_delay,
                    # The promotion anchor is a queue-drain trigger, not a
                    # physical duration.  Anchor kind keeps duration overrides
                    # from injecting a fake wait while still contributing to
                    # causal-order checks.
                    kind="anchor",
                )
            )

    def _record_resource_edge(
        self,
        event: Any,
        details: Optional[Mapping[str, Any]] = None,
    ) -> None:
        if not self._record_resource_edges:
            return
        scope = _event_resource_scope(event, details=details)
        if scope is None:
            return
        current_id = int(event.id)
        previous_id = self._last_event_by_resource.get(scope)
        self._last_event_by_resource[scope] = current_id
        if previous_id is None or previous_id == current_id:
            return
        key = (previous_id, current_id)
        if key in self._edge_keys:
            return
        self._edge_keys.add(key)
        self._edges.append(
            EventEdge(
                parent=previous_id,
                child=current_id,
                delay=0.0,
                kind="resource",
            )
        )

    def finalize(self, simulator: Any = None) -> EventDAG:
        metadata = dict(self.metadata)
        metadata.setdefault("event_count", len(self._nodes))
        metadata.setdefault("edge_count", len(self._edges))
        if simulator is not None:
            metadata.setdefault("simulation_time", float(simulator._time))
            time_limit = getattr(simulator, "_time_limit", None)
            if time_limit is not None and math.isfinite(float(time_limit)):
                metadata.setdefault("time_limit", float(time_limit))
            metadata.setdefault(
                "sys_arch",
                getattr(simulator._config, "sys_arch", None),
            )
            metadata.setdefault(
                "simulation_mode",
                getattr(simulator._config, "simulation_mode", None),
            )

        arrivals: Dict[int, float] = {}
        completions: Dict[int, Optional[float]] = {}
        requests = getattr(simulator, "_all_requests", None) if simulator is not None else None
        if requests is not None:
            for request in requests:
                request_id = int(request.id)
                arrivals[request_id] = float(request.arrived_at)
                completed = bool(getattr(request, "completed", False))
                # ``completed_at`` is guarded by @check_completed and raises for
                # requests still pending at a time-limit cutoff.
                completions[request_id] = (
                    float(request.completed_at) if completed else None
                )

        completion_events = {
            request_id: event_id
            for request_id, event_id in self._completion_events.items()
            if request_id in arrivals and completions.get(request_id) is not None
        }
        return EventDAG(
            nodes=dict(self._nodes),
            edges=list(self._edges),
            roots=list(self._roots),
            metadata=metadata,
            request_arrivals=arrivals,
            request_completions=completions,
            request_completion_events=completion_events,
            unhandled_event_ids=sorted(
                set(self._nodes) - set(self._dispatch_order)
            ),
            dispatch_order=list(self._dispatch_order),
        )


@dataclass
class DurationOverrides:
    """Percentage/additive delay overrides for one replay."""

    scale_all: float = 1.0
    add_all_ms: float = 0.0
    scale_parent: Dict[str, float] = field(default_factory=dict)
    add_parent_ms: Dict[str, float] = field(default_factory=dict)
    scale_edge: Dict[Tuple[str, str], float] = field(default_factory=dict)
    add_edge_ms: Dict[Tuple[str, str], float] = field(default_factory=dict)

    def validate(self) -> None:
        values = [self.scale_all, self.add_all_ms]
        values.extend(self.scale_parent.values())
        values.extend(self.add_parent_ms.values())
        values.extend(self.scale_edge.values())
        values.extend(self.add_edge_ms.values())
        if any(not math.isfinite(float(value)) for value in values):
            raise ValueError("DurationOverrides values must be finite")
        if any(float(value) < 0.0 for value in self.scale_parent.values()):
            raise ValueError("scale factors must be non-negative")
        if any(float(value) < 0.0 for value in self.scale_edge.values()):
            raise ValueError("scale factors must be non-negative")
        if self.scale_all < 0.0:
            raise ValueError("scale_all must be non-negative")

    def edge_delay(
        self,
        parent_type: str,
        child_type: str,
        base_delay: float,
    ) -> float:
        scale = self.scale_edge.get(
            (parent_type, child_type),
            self.scale_parent.get(parent_type, self.scale_all),
        )
        add_ms = self.add_edge_ms.get(
            (parent_type, child_type),
            self.add_parent_ms.get(parent_type, self.add_all_ms),
        )
        return float(base_delay) * float(scale) + float(add_ms) / 1000.0


@dataclass
class ReplayResult:
    event_times: Dict[int, float]
    request_completions: Dict[int, Optional[float]]
    request_e2e: Dict[int, Optional[float]]
    simulation_end_time: float
    order_changed: bool
    first_order_change: Optional[Tuple[int, int]]
    baseline_valid: bool
    resource_order_conflict: bool = False
    first_resource_order_change: Optional[Tuple[int, int]] = None
    truncation_invalid: bool = False
    truncation_reason: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "simulation_end_time": self.simulation_end_time,
            "order_changed": self.order_changed,
            "first_order_change": (
                None
                if self.first_order_change is None
                else list(self.first_order_change)
            ),
            "resource_order_conflict": self.resource_order_conflict,
            "first_resource_order_change": (
                None
                if self.first_resource_order_change is None
                else list(self.first_resource_order_change)
            ),
            "truncation_invalid": self.truncation_invalid,
            "truncation_reason": self.truncation_reason,
            "baseline_valid": self.baseline_valid,
            "request_completions": {
                str(key): value
                for key, value in sorted(self.request_completions.items())
            },
            "request_e2e": {
                str(key): value for key, value in sorted(self.request_e2e.items())
            },
            "event_times": {
                str(key): value for key, value in sorted(self.event_times.items())
            },
        }

    def save(self, path: str | Path) -> None:
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(self.to_dict(), indent=2, sort_keys=True),
            encoding="utf-8",
        )


def _topological_order(dag: EventDAG) -> List[int]:
    import heapq

    parents: Dict[int, List[int]] = {node_id: [] for node_id in dag.nodes}
    children: Dict[int, List[int]] = {node_id: [] for node_id in dag.nodes}
    for edge in dag.edges:
        parents[edge.child].append(edge.parent)
        children[edge.parent].append(edge.child)

    indegree = {node_id: len(parent_ids) for node_id, parent_ids in parents.items()}
    ready = [
        (dag.nodes[node_id].order, node_id)
        for node_id, degree in indegree.items()
        if degree == 0
    ]
    heapq.heapify(ready)
    order: List[int] = []
    while ready:
        _ordinal, node_id = heapq.heappop(ready)
        order.append(node_id)
        for child in children[node_id]:
            indegree[child] -= 1
            if indegree[child] == 0:
                heapq.heappush(ready, (dag.nodes[child].order, child))
    if len(order) != len(dag.nodes):
        raise ValueError("EventDAG contains a cycle; duration-only replay is invalid")
    return order


def _replay_edge_delay(
    parent_type: str,
    child_type: str,
    base_delay: float,
    kind: str,
    overrides: DurationOverrides,
) -> float:
    """Return the replay delay for one edge.

    Resource edges encode ordering only; duration overrides must not inject a
    fake wait between two events that occupy the same execution scope.
    """

    if kind != "causal":
        return float(base_delay)
    delay = float(
        overrides.edge_delay(parent_type, child_type, base_delay)
    )
    if delay < -_EVENT_TIME_EPS:
        raise ValueError(
            "Duration override produced a negative causal edge delay: "
            f"{parent_type}->{child_type}, base={base_delay}, "
            f"replay={delay}"
        )
    return max(0.0, delay)


def _request_completion_times(
    dag: EventDAG,
    event_times: Mapping[int, float],
    handled_event_ids: Optional[set[int]] = None,
) -> Dict[int, Optional[float]]:
    completions: Dict[int, Optional[float]] = {
        request_id: None for request_id in dag.request_arrivals
    }
    handled = (
        set(dag.nodes)
        if handled_event_ids is None
        else set(handled_event_ids)
    )

    # New recordings map each completed request to the event whose handling
    # actually applied the output.  This covers vLLM DP-sync outputs that are
    # popped in a later scheduling pass than the GlobalBatchEndEvent.
    for request_id, event_id in dag.request_completion_events.items():
        if request_id not in completions:
            continue
        if dag.request_completions.get(request_id) is None:
            continue
        if event_id not in handled or event_id not in event_times:
            continue
        completions[request_id] = float(event_times[event_id])

    # Legacy DAGs (and requests completed before the recorder attached) fall
    # back to the last GlobalBatchEndEvent only when no completion mapping was
    # recorded at all.  A partially mapped DAG is treated as incomplete so the
    # baseline check can surface the problem instead of silently guessing.
    if dag.request_completion_events:
        return completions

    for node in dag.nodes.values():
        if node.id not in handled or node.type != "GlobalBatchEndEvent":
            continue
        raw_request_ids = node.details.get("request_ids")
        if not isinstance(raw_request_ids, (list, tuple)):
            continue
        completion_time = float(event_times[node.id])
        for raw_request_id in raw_request_ids:
            request_id = int(raw_request_id)
            if dag.request_completions.get(request_id) is None:
                # Incomplete requests must stay incomplete even if they passed
                # through an intermediate GlobalBatchEndEvent.
                continue
            current = completions.get(request_id)
            if current is None or completion_time > current:
                completions[request_id] = completion_time
    return completions


def _recorded_time_limit(metadata: Mapping[str, Any]) -> Optional[float]:
    raw = metadata.get("time_limit")
    if raw is None:
        return None
    value = float(raw)
    return value if math.isfinite(value) else None


def _apply_truncation_guard(
    time_limit: Optional[float],
    event_times: Mapping[int, float],
    handled_ids: set[int],
    unhandled_ids: set[int],
    completions: Dict[int, Optional[float]],
) -> tuple[Dict[int, Optional[float]], bool, Optional[str]]:
    """Detect whether replay moved events across the recorded time limit."""

    if time_limit is None:
        return completions, False, None
    limit = float(time_limit)
    reasons = []
    late_handled = sorted(
        node_id
        for node_id in handled_ids
        if event_times[node_id] > limit + _EVENT_TIME_EPS
    )
    if late_handled:
        reasons.append(
            "handled events exceed recorded time limit "
            f"{limit}: {late_handled[:8]}"
        )
    early_unhandled = sorted(
        node_id
        for node_id in unhandled_ids
        if event_times[node_id] <= limit + _EVENT_TIME_EPS
    )
    if early_unhandled:
        reasons.append(
            "queued events would be processed within recorded time limit "
            f"{limit}: {early_unhandled[:8]}"
        )
    if not reasons:
        return completions, False, None

    guarded = dict(completions)
    for request_id, completion in list(guarded.items()):
        if completion is not None and float(completion) > limit + _EVENT_TIME_EPS:
            guarded[request_id] = None
    return guarded, True, "; ".join(reasons)


def replay_event_dag(
    dag: EventDAG,
    overrides: Optional[DurationOverrides] = None,
    *,
    validate_baseline: bool = True,
) -> ReplayResult:
    """Recompute event timestamps on the saved DAG under duration overrides.

    The replay is exact only while the event order and resource ordering stay
    unchanged.  ``order_changed`` reports whether the recomputed timestamps
    reorder the original handling sequence; it is a warning, not a re-schedule.
    """

    dag.validate()
    overrides = overrides or DurationOverrides()
    overrides.validate()
    order = _topological_order(dag)
    handled_ids = set(dag.nodes) - set(dag.unhandled_event_ids)

    incoming: Dict[int, List[EventEdge]] = {node_id: [] for node_id in dag.nodes}
    for edge in dag.edges:
        incoming[edge.child].append(edge)

    def compute_times(
        applied_overrides: DurationOverrides,
        *,
        include_resource: bool = True,
    ) -> Tuple[Dict[int, float], Optional[Tuple[int, float, float]]]:
        times: Dict[int, float] = {}
        mismatch: Optional[Tuple[int, float, float]] = None
        root_ids = set(dag.roots)
        for node_id in order:
            node = dag.nodes[node_id]
            all_edges = incoming[node_id]
            causal_edges = [
                edge for edge in all_edges if edge.kind == "causal"
            ]
            if node_id in root_ids:
                # Initial queue events carry their own scheduled time.  A
                # resource edge from another root must not replace it.
                new_time = node.time
            else:
                edges = (
                    all_edges
                    if include_resource
                    else causal_edges
                )
                if not edges:
                    new_time = node.time
                else:
                    new_time = max(
                        times[edge.parent]
                        + _replay_edge_delay(
                            dag.nodes[edge.parent].type,
                            node.type,
                            edge.delay,
                            edge.kind,
                            applied_overrides,
                        )
                        for edge in edges
                    )
            times[node_id] = new_time
            if mismatch is None and abs(new_time - node.time) > _EVENT_TIME_EPS:
                mismatch = (node_id, node.time, new_time)
        return times, mismatch

    if validate_baseline:
        baseline_times, baseline_mismatch = compute_times(DurationOverrides())
        if baseline_mismatch is not None:
            node_id, saved_time, replay_time = baseline_mismatch
            raise ValueError(
                "EventDAG baseline replay mismatch: "
                f"node={node_id}, saved={saved_time}, replay={replay_time}. "
                "The DAG does not encode enough dependencies for duration replay."
            )
        if dag.request_completion_events:
            baseline_completions = _request_completion_times(
                dag,
                baseline_times,
                handled_ids,
            )
            for request_id, saved_completion in dag.request_completions.items():
                replay_completion = baseline_completions.get(request_id)
                if saved_completion is None:
                    if replay_completion is not None:
                        raise ValueError(
                            "EventDAG baseline completion mismatch: "
                            f"request={request_id}, saved=None, "
                            f"replay={replay_completion}"
                        )
                    continue
                if (
                    replay_completion is None
                    or abs(
                        float(replay_completion) - float(saved_completion)
                    )
                    > _EVENT_TIME_EPS
                ):
                    raise ValueError(
                        "EventDAG baseline completion mismatch: "
                        f"request={request_id}, saved={saved_completion}, "
                        f"replay={replay_completion}. The DAG does not encode "
                        "the event that actually completed the request."
                    )

    event_times, _ = compute_times(overrides)

    # Event priority is (time, event id), so baseline handling order is the
    # time/id order, not the order in which child nodes happened to be created.
    # Queued-but-unhandled events (for example after a time-limit cutoff) do not
    # participate in the handled-event order or the simulation end time.
    if dag.dispatch_order:
        ordered = [
            int(value)
            for value in dag.dispatch_order
            if int(value) in handled_ids
        ]
        if set(ordered) == handled_ids:
            original_order = ordered
        else:
            original_order = sorted(
                handled_ids,
                key=lambda node_id: (
                    dag.nodes[node_id].time,
                    node_id,
                ),
            )
    else:
        original_order = sorted(
            handled_ids,
            key=lambda node_id: (
                dag.nodes[node_id].time,
                node_id,
            ),
        )
    replayed_order = sorted(
        handled_ids,
        key=lambda node_id: (event_times[node_id], node_id),
    )
    first_order_change = None
    if original_order != replayed_order:
        for original_id, replayed_id in zip(original_order, replayed_order):
            if original_id != replayed_id:
                first_order_change = (original_id, replayed_id)
                break

    # Resource edges encode an order, not a duration.  A duration change can
    # make an event causally ready after a later event on the same scope; the
    # real queue would then run the later event first.  Detect that conflict
    # before resource constraints hide it.
    causal_times, _ = compute_times(overrides, include_resource=False)
    causal_order = sorted(
        handled_ids,
        key=lambda node_id: (causal_times[node_id], node_id),
    )
    first_resource_order_change = None
    if original_order != causal_order:
        for original_id, replayed_id in zip(original_order, causal_order):
            if original_id != replayed_id:
                first_resource_order_change = (original_id, replayed_id)
                break

    unhandled_ids = set(dag.unhandled_event_ids)
    completions = _request_completion_times(dag, event_times, handled_ids)
    time_limit = _recorded_time_limit(dag.metadata)
    completions, truncation_invalid, truncation_reason = (
        _apply_truncation_guard(
            time_limit,
            event_times,
            handled_ids,
            unhandled_ids,
            completions,
        )
    )
    e2e: Dict[int, Optional[float]] = {}
    for request_id, arrival in dag.request_arrivals.items():
        completion = completions.get(request_id)
        e2e[request_id] = (
            None if completion is None else float(completion) - float(arrival)
        )

    return ReplayResult(
        event_times=event_times,
        request_completions=completions,
        request_e2e=e2e,
        simulation_end_time=(
            min(
                max(
                    (event_times[node_id] for node_id in handled_ids),
                    default=0.0,
                ),
                time_limit,
            )
            if time_limit is not None
            else max(
                (event_times[node_id] for node_id in handled_ids),
                default=0.0,
            )
        ),
        order_changed=(
            first_order_change is not None
            or first_resource_order_change is not None
        ),
        first_order_change=first_order_change,
        resource_order_conflict=first_resource_order_change is not None,
        first_resource_order_change=first_resource_order_change,
        truncation_invalid=truncation_invalid,
        truncation_reason=truncation_reason,
        baseline_valid=bool(validate_baseline),
    )


def record_simulation(
    config: Any,
    *,
    metadata: Optional[Mapping[str, Any]] = None,
    record_resource_edges: bool = True,
) -> EventDAG:
    """Run one sequential simulation and return its event DAG."""

    from frontier.simulator import Simulator
    from frontier.utils.random import set_seeds

    set_seeds(config.seed)
    simulator = Simulator(config)
    recorder = EventDAGRecorder(
        metadata=metadata,
        record_resource_edges=record_resource_edges,
    )
    simulator.set_event_dag_recorder(recorder)
    simulator.run()
    return recorder.finalize(simulator)


def _semantic_detail_value(value: Any) -> Any:
    if isinstance(value, (list, tuple)):
        normalized = [_semantic_detail_value(item) for item in value]
        try:
            return tuple(sorted(int(item) for item in normalized))
        except (TypeError, ValueError):
            return tuple(sorted(str(item) for item in normalized))
    if isinstance(value, Mapping):
        return tuple(
            sorted(
                (str(key), _semantic_detail_value(item))
                for key, item in value.items()
            )
        )
    return value


_IDENTITY_DETAIL_KEYS = (
    "target_cluster_type",
    "source_cluster_type",
    "cluster_type",
    "target_execution_replica_id",
    "source_execution_replica_id",
    "replica_id",
    "target_execution_replica_local_id",
    "source_execution_replica_local_id",
    "replica_local_id",
    "pipeline_stage",
    "stage_id",
    "layer_id",
    "afd_stage_idx",
    "request_ids",
    "batch_ids",
    "batch_id",
    "batch_global_id",
)


def _event_identity(node: EventNode) -> Tuple[Any, ...]:
    """Return the durable identity fields used to confirm event alignment."""

    details = node.details or {}
    return (
        node.type,
        tuple(
            (key, _semantic_detail_value(details.get(key)))
            for key in _IDENTITY_DETAIL_KEYS
        ),
    )


def compare_replay_to_reference(
    baseline: EventDAG,
    replay: ReplayResult,
    reference: EventDAG,
) -> Dict[str, Any]:
    """Compare one replay with a full-run reference DAG.

    The reference normally comes from a second ``record`` run whose durations
    already include the desired change.  Independent processes start event and
    request id counters from the same point; two recordings made in the same
    process have offset ids, so only common request ids are compared.

    Event timestamps are compared by event id only when the two runs have the
    same node ids, node types, and semantic identity fields (replica, lane,
    layer, request/batch identity).  PD-AF can interleave event creation
    differently after a duration change, so ``max_event_time_error_ms`` is
    ``None`` in that case and the raw id-based value is kept under
    ``event_time_error_by_id_ms`` for debugging.  The request-completion and
    simulation-end errors remain valid regardless of event ordering.
    """

    baseline.validate()
    reference.validate()
    common_nodes = set(baseline.nodes) & set(reference.nodes)
    missing_in_reference = sorted(set(baseline.nodes) - set(reference.nodes))
    extra_in_reference = sorted(set(reference.nodes) - set(baseline.nodes))

    event_errors = {
        node_id: replay.event_times[node_id] - reference.nodes[node_id].time
        for node_id in common_nodes
    }
    max_event_error = max(
        event_errors.items(),
        key=lambda item: abs(item[1]),
        default=(None, 0.0),
    )

    baseline_types: Dict[str, int] = {}
    reference_types: Dict[str, int] = {}
    for node in baseline.nodes.values():
        baseline_types[node.type] = baseline_types.get(node.type, 0) + 1
    for node in reference.nodes.values():
        reference_types[node.type] = reference_types.get(node.type, 0) + 1
    event_type_counts_equal = baseline_types == reference_types
    event_type_count_differences = {
        event_type: {
            "baseline": baseline_types.get(event_type, 0),
            "reference": reference_types.get(event_type, 0),
        }
        for event_type in sorted(set(baseline_types) | set(reference_types))
        if baseline_types.get(event_type, 0)
        != reference_types.get(event_type, 0)
    }
    event_type_mismatch_count = sum(
        1
        for node_id in common_nodes
        if baseline.nodes[node_id].type != reference.nodes[node_id].type
    )
    event_identity_mismatch_count = sum(
        1
        for node_id in common_nodes
        if _event_identity(baseline.nodes[node_id])
        != _event_identity(reference.nodes[node_id])
    )
    event_id_aligned = (
        not missing_in_reference
        and not extra_in_reference
        and event_type_mismatch_count == 0
        and event_identity_mismatch_count == 0
    )
    raw_event_error_ms = abs(max_event_error[1]) * 1e3
    raw_event_error_id = max_event_error[0]

    baseline_request_ids = set(baseline.request_arrivals)
    reference_request_ids = set(reference.request_arrivals)
    baseline_completed_request_ids = {
        request_id
        for request_id, completion in baseline.request_completions.items()
        if completion is not None
    }
    reference_completed_request_ids = {
        request_id
        for request_id, completion in reference.request_completions.items()
        if completion is not None
    }
    request_completion_status_mismatches = sorted(
        (
            baseline_completed_request_ids
            - reference_completed_request_ids
        )
        | (
            reference_completed_request_ids
            - baseline_completed_request_ids
        )
    )

    common_requests = {
        request_id
        for request_id in replay.request_completions
        if request_id in reference.request_completions
        and replay.request_completions[request_id] is not None
        and reference.request_completions[request_id] is not None
    }
    request_errors = {
        request_id: (
            replay.request_completions[request_id]
            - reference.request_completions[request_id]
        )
        for request_id in common_requests
    }
    max_request_error = max(
        request_errors.items(),
        key=lambda item: abs(item[1]),
        default=(None, None),
    )
    reference_end = reference.metadata.get("simulation_time")
    if reference_end is None:
        reference_unhandled = {
            int(value) for value in reference.unhandled_event_ids
        }
        reference_end = max(
            (
                node.time
                for node_id, node in reference.nodes.items()
                if node_id not in reference_unhandled
            ),
            default=0.0,
        )

    return {
        "structure_equal": baseline.structure_equal(reference),
        "event_id_aligned": event_id_aligned,
        "event_alignment": "event_id" if event_id_aligned else "request_level",
        "event_type_counts_equal": event_type_counts_equal,
        "event_type_mismatch_count": event_type_mismatch_count,
        "event_identity_mismatch_count": event_identity_mismatch_count,
        "event_type_count_differences": event_type_count_differences,
        "node_count_delta": len(reference.nodes) - len(baseline.nodes),
        "edge_count_delta": len(reference.edges) - len(baseline.edges),
        "nodes_missing_in_reference": missing_in_reference,
        "nodes_extra_in_reference": extra_in_reference,
        "max_event_time_error_ms": (
            raw_event_error_ms if event_id_aligned else None
        ),
        "max_event_time_error_event_id": (
            raw_event_error_id if event_id_aligned else None
        ),
        "event_time_error_by_id_ms": (
            None if event_id_aligned else raw_event_error_ms
        ),
        "event_time_error_by_id_event_id": (
            None if event_id_aligned else raw_event_error_id
        ),
        "max_request_completion_error_ms": (
            None
            if max_request_error[1] is None
            else abs(max_request_error[1]) * 1e3
        ),
        "max_request_completion_error_request_id": max_request_error[0],
        "common_request_count": len(
            baseline_request_ids & reference_request_ids
        ),
        "common_completed_request_count": len(common_requests),
        "baseline_request_count": len(baseline.request_arrivals),
        "reference_request_count": len(reference.request_arrivals),
        "baseline_completed_request_count": len(
            baseline_completed_request_ids
        ),
        "reference_completed_request_count": len(
            reference_completed_request_ids
        ),
        "request_ids_missing_in_reference": sorted(
            baseline_request_ids - reference_request_ids
        ),
        "request_ids_extra_in_reference": sorted(
            reference_request_ids - baseline_request_ids
        ),
        "request_completion_status_mismatches": (
            request_completion_status_mismatches
        ),
        "request_completion_status_mismatch_count": len(
            request_completion_status_mismatches
        ),
        "request_completion_errors_ms": {
            str(request_id): value * 1e3
            for request_id, value in sorted(request_errors.items())
        },
        "replay_simulation_end_time": replay.simulation_end_time,
        "reference_simulation_end_time": float(reference_end),
        "simulation_end_error_ms": (
            replay.simulation_end_time - float(reference_end)
        )
        * 1e3,
        "order_changed": replay.order_changed,
        "replay_resource_order_conflict": replay.resource_order_conflict,
        "replay_truncation_invalid": replay.truncation_invalid,
        "replay_truncation_reason": replay.truncation_reason,
    }


def _edge_key_from_mapping(raw_key: Any) -> Tuple[str, str]:
    if isinstance(raw_key, (list, tuple)) and len(raw_key) == 2:
        parent, child = raw_key
        return str(parent), str(child)
    text = str(raw_key)
    if "->" not in text:
        raise ValueError(
            f"sweep edge key must be PARENT->CHILD, got {raw_key!r}"
        )
    parent, child = text.split("->", 1)
    return parent.strip(), child.strip()


def _overrides_from_case(case: Mapping[str, Any]) -> DurationOverrides:
    if not isinstance(case, Mapping):
        raise ValueError(f"sweep case must be an object, got {type(case).__name__}")

    def numeric(value: Any, field_name: str) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"sweep {field_name} must be numeric, got {value!r}")
        value = float(value)
        if not math.isfinite(value):
            raise ValueError(f"sweep {field_name} must be finite, got {value!r}")
        return value

    overrides = DurationOverrides(
        scale_all=numeric(case.get("scale_all", 1.0), "scale_all"),
        add_all_ms=numeric(case.get("add_all_ms", 0.0), "add_all_ms"),
    )
    for field_name, target in (
        ("scale_parent", overrides.scale_parent),
        ("add_parent_ms", overrides.add_parent_ms),
    ):
        raw_values = case.get(field_name, {})
        if raw_values is None:
            continue
        if not isinstance(raw_values, Mapping):
            raise ValueError(f"sweep {field_name} must be an object")
        for key, value in raw_values.items():
            target[str(key)] = numeric(value, f"{field_name}[{key!r}]")
    for field_name, target in (
        ("scale_edge", overrides.scale_edge),
        ("add_edge_ms", overrides.add_edge_ms),
    ):
        raw_values = case.get(field_name, {})
        if raw_values is None:
            continue
        if not isinstance(raw_values, Mapping):
            raise ValueError(f"sweep {field_name} must be an object")
        for key, value in raw_values.items():
            target[_edge_key_from_mapping(key)] = numeric(
                value, f"{field_name}[{key!r}]"
            )
    overrides.validate()
    return overrides


def duration_overrides_from_case(
    case: Mapping[str, Any],
) -> DurationOverrides:
    """Build replay overrides from one sweep-case mapping."""

    return _overrides_from_case(case)


def load_sweep_cases(path: str | Path) -> List[Dict[str, Any]]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(payload, Mapping):
        payload = payload.get("cases")
    if not isinstance(payload, list) or not payload:
        raise ValueError("sweep file must contain a non-empty list of cases")
    cases = []
    for index, raw_case in enumerate(payload):
        if not isinstance(raw_case, Mapping):
            raise ValueError(
                f"sweep case {index} must be an object, got {type(raw_case).__name__}"
            )
        case = dict(raw_case)
        case.setdefault("name", f"case_{index:03d}")
        cases.append(case)
    return cases


def sweep_event_dag(
    dag: EventDAG | CompressedEventDAG,
    cases: Sequence[Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    """Replay one DAG for every duration case in ``cases``."""

    if not cases:
        raise ValueError("sweep requires at least one case")
    from frontier.analysis.event_dag_motifs import (
        CompressedEventDAG,
        replay_compressed_event_dag,
    )

    if isinstance(dag, CompressedEventDAG):
        replay_fn = replay_compressed_event_dag
        dag.replay(DurationOverrides())
    else:
        replay_fn = replay_event_dag
        replay_event_dag(dag, DurationOverrides())
    results = []
    for case in cases:
        name = str(case.get("name", f"case_{len(results):03d}"))
        try:
            overrides = _overrides_from_case(case)
            replay = replay_fn(
                dag,
                overrides,
                validate_baseline=False,
            )
            results.append(
                {
                    "name": name,
                    "status": "ok",
                    "simulation_end_time": replay.simulation_end_time,
                    "request_completions": replay.request_completions,
                    "request_e2e": replay.request_e2e,
                    "order_changed": replay.order_changed,
                    "first_order_change": replay.first_order_change,
                    "resource_order_conflict": replay.resource_order_conflict,
                    "first_resource_order_change": (
                        replay.first_resource_order_change
                    ),
                    "truncation_invalid": replay.truncation_invalid,
                    "truncation_reason": replay.truncation_reason,
                }
            )
        except Exception as exc:
            results.append(
                {
                    "name": name,
                    "status": "error",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
    return results


def _split_key_value(raw: str, flag: str) -> Tuple[str, float]:
    if "=" not in raw:
        raise argparse.ArgumentTypeError(f"{flag} must be KEY=VALUE, got {raw!r}")
    key, value = raw.split("=", 1)
    key = key.strip()
    if not key:
        raise argparse.ArgumentTypeError(f"{flag} key must not be empty")
    try:
        return key, float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"{flag} value must be numeric, got {value!r}"
        ) from exc


def _split_edge_value(raw: str, flag: str) -> Tuple[Tuple[str, str], float]:
    if "=" not in raw:
        raise argparse.ArgumentTypeError(f"{flag} must be PARENT->CHILD=VALUE")
    key, value = raw.split("=", 1)
    if "->" not in key:
        raise argparse.ArgumentTypeError(f"{flag} key must be PARENT->CHILD")
    parent, child = (part.strip() for part in key.split("->", 1))
    if not parent or not child:
        raise argparse.ArgumentTypeError(f"{flag} key must be PARENT->CHILD")
    try:
        return (parent, child), float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"{flag} value must be numeric, got {value!r}"
        ) from exc


def _overrides_from_args(args: argparse.Namespace) -> DurationOverrides:
    overrides = DurationOverrides(
        scale_all=float(args.scale_all),
        add_all_ms=float(args.add_all_ms),
    )
    for raw in args.scale_parent or ():
        key, value = _split_key_value(raw, "--scale-parent")
        overrides.scale_parent[key] = value
    for raw in args.add_parent_ms or ():
        key, value = _split_key_value(raw, "--add-parent-ms")
        overrides.add_parent_ms[key] = value
    for raw in args.scale_edge or ():
        key, value = _split_edge_value(raw, "--scale-edge")
        overrides.scale_edge[key] = value
    for raw in args.add_edge_ms or ():
        key, value = _split_edge_value(raw, "--add-edge-ms")
        overrides.add_edge_ms[key] = value
    overrides.validate()
    return overrides


def _load_event_graph(path: str | Path) -> EventDAG | CompressedEventDAG:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(payload, dict) and payload.get("format") == "frontier.event_dag.compressed":
        from frontier.analysis.event_dag_motifs import CompressedEventDAG

        return CompressedEventDAG.from_dict(payload)
    return EventDAG.from_dict(payload)


def _record_cli(args: argparse.Namespace) -> int:
    from frontier.config import SimulationConfig

    frontier_args = list(args.frontier_args)
    if frontier_args and frontier_args[0] == "--":
        frontier_args = frontier_args[1:]
    old_argv = sys.argv
    sys.argv = ["frontier.main", *frontier_args]
    try:
        config = SimulationConfig.create_from_cli_args()
    finally:
        sys.argv = old_argv

    cluster_config = getattr(config, "cluster_config", None)
    replica_config = getattr(cluster_config, "replica_config", None)
    dag = record_simulation(
        config,
        metadata={
            "sys_arch": getattr(config, "sys_arch", None),
            "simulation_mode": getattr(config, "simulation_mode", None),
            "model_name": getattr(replica_config, "model_name", None),
            "simulation_fingerprint": (
                args.fingerprint
                or simulation_fingerprint(frontier_args)
            ),
        },
        record_resource_edges=not args.no_resource_edges,
    )
    dag.validate()
    dag.save(args.graph)
    print(
        f"Recorded {len(dag.nodes)} events and {len(dag.edges)} edges "
        f"to {args.graph}"
    )
    return 0


def _add_duration_override_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--scale-all", type=float, default=1.0)
    parser.add_argument("--add-all-ms", type=float, default=0.0)
    parser.add_argument(
        "--scale-parent",
        action="append",
        metavar="TYPE=FACTOR",
        help="scale all outgoing edge delays of one parent event type",
    )
    parser.add_argument(
        "--add-parent-ms",
        action="append",
        metavar="TYPE=MS",
        help="add a fixed delay to all outgoing edges of one parent event type",
    )
    parser.add_argument(
        "--scale-edge",
        action="append",
        metavar="PARENT->CHILD=FACTOR",
        help="scale one edge type",
    )
    parser.add_argument(
        "--add-edge-ms",
        action="append",
        metavar="PARENT->CHILD=MS",
        help="add a fixed delay to one edge type",
    )
    parser.add_argument(
        "--no-validate-baseline",
        action="store_true",
        help="skip the exact baseline replay check",
    )


def _replay_cli(args: argparse.Namespace) -> int:
    dag = _load_event_graph(args.graph)
    if dag.metadata.get("sys_arch") == "pd-af-disaggregation":
        print(
            "WARNING: PD-AF overlapped pipelines may have resource ordering that "
            "is not encoded by causal edges; validate a duration-only replay "
            "against a full run before relying on it.",
            file=sys.stderr,
        )
    overrides = _overrides_from_args(args)
    from frontier.analysis.event_dag_motifs import CompressedEventDAG

    if isinstance(dag, CompressedEventDAG):
        result = dag.replay(
            overrides,
            validate_baseline=not args.no_validate_baseline,
        )
    else:
        result = replay_event_dag(
            dag,
            overrides,
            validate_baseline=not args.no_validate_baseline,
        )
    if result.order_changed:
        print(
            "WARNING: duration overrides changed the saved event order; "
            "the replayed timestamps are not a valid re-schedule.",
            file=sys.stderr,
        )
    if args.out:
        result.save(args.out)
    summary = {
        "simulation_end_time": result.simulation_end_time,
        "order_changed": result.order_changed,
        "first_order_change": result.first_order_change,
        "request_completions": result.request_completions,
        "request_e2e": result.request_e2e,
    }
    print(json.dumps(summary, indent=2, sort_keys=True, default=str))
    return 0


def _compare_cli(args: argparse.Namespace) -> int:
    baseline = EventDAG.load(args.graph)
    reference = EventDAG.load(args.reference)
    result = replay_event_dag(
        baseline,
        _overrides_from_args(args),
        validate_baseline=not args.no_validate_baseline,
    )
    comparison = compare_replay_to_reference(baseline, result, reference)
    if args.out:
        Path(args.out).write_text(
            json.dumps(comparison, indent=2, sort_keys=True),
            encoding="utf-8",
        )
    print(json.dumps(comparison, indent=2, sort_keys=True))
    return 0


def _compress_cli(args: argparse.Namespace) -> int:
    from frontier.analysis.event_dag_motifs import compress_event_dag

    dag = EventDAG.load(args.graph)
    compressed = compress_event_dag(
        dag,
        motif_size=args.motif_size,
        min_occurrences=args.min_occurrences,
    )
    compressed.save(args.out)
    stats = compressed.summary_stats()
    original_path = Path(args.graph)
    compressed_output_path = Path(args.out)
    if original_path.exists() and compressed_output_path.exists():
        original_bytes = original_path.stat().st_size
        compressed_bytes = compressed_output_path.stat().st_size
        stats["original_file_bytes"] = original_bytes
        stats["compressed_file_bytes"] = compressed_bytes
        stats["file_compression_ratio"] = (
            compressed_bytes / original_bytes if original_bytes else 1.0
        )
    print(json.dumps(stats, indent=2, sort_keys=True))
    return 0


def _expand_cli(args: argparse.Namespace) -> int:
    dag = EventDAG.load(args.graph)
    dag.validate()
    dag.save(args.out)
    print(
        f"Expanded {len(dag.nodes)} events and {len(dag.edges)} edges "
        f"to {args.out}"
    )
    return 0


def summarize_sweep_results(
    results: Sequence[Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    """Flatten sweep results into a stable CSV-friendly table."""

    rows = []
    for case in results:
        if case.get("status") != "ok":
            rows.append(
                {
                    "name": case.get("name"),
                    "status": case.get("status", "error"),
                    "simulation_end_time": None,
                    "mean_request_e2e": None,
                    "max_request_e2e": None,
                    "order_changed": None,
                    "resource_order_conflict": None,
                    "truncation_invalid": None,
                    "truncation_reason": None,
                    "error": case.get("error"),
                }
            )
            continue
        e2e_values = [
            float(value)
            for value in (case.get("request_e2e") or {}).values()
            if value is not None
        ]
        rows.append(
            {
                "name": case["name"],
                "status": "ok",
                "simulation_end_time": float(case["simulation_end_time"]),
                "mean_request_e2e": (
                    statistics.fmean(e2e_values) if e2e_values else None
                ),
                "max_request_e2e": max(e2e_values) if e2e_values else None,
                "order_changed": bool(case.get("order_changed", False)),
                "resource_order_conflict": bool(
                    case.get("resource_order_conflict", False)
                ),
                "truncation_invalid": bool(
                    case.get("truncation_invalid", False)
                ),
                "truncation_reason": case.get("truncation_reason"),
                "error": None,
            }
        )
    return rows


def write_sweep_csv(results: Sequence[Mapping[str, Any]], path: str | Path) -> None:
    rows = summarize_sweep_results(results)
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "name",
        "status",
        "simulation_end_time",
        "mean_request_e2e",
        "max_request_e2e",
        "order_changed",
        "resource_order_conflict",
        "truncation_invalid",
        "truncation_reason",
        "error",
    ]
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def pareto_frontier(
    points: Sequence[Tuple[str, float, float]],
    *,
    minimize_x: bool = True,
    minimize_y: bool = True,
) -> List[Tuple[str, float, float]]:
    """Return non-dominated points for two lower-is-better metrics."""

    if not minimize_x or not minimize_y:
        raise ValueError("pareto_frontier currently supports lower-is-better metrics")
    frontier = []
    for point in points:
        name, x_value, y_value = point
        dominated = False
        for other_name, other_x, other_y in points:
            if other_name == name:
                continue
            if (
                other_x <= x_value
                and other_y <= y_value
                and (other_x < x_value or other_y < y_value)
            ):
                dominated = True
                break
        if not dominated:
            frontier.append(point)
    return sorted(frontier, key=lambda item: (item[1], item[2], item[0]))


def pareto_eligible_rows(
    rows: Sequence[Mapping[str, Any]],
) -> List[Mapping[str, Any]]:
    """Return rows that may participate in the Pareto frontier."""

    return [
        row
        for row in rows
        if not row.get("order_changed")
        and not row.get("truncation_invalid")
    ]


def write_sweep_pareto_html(
    results: Sequence[Mapping[str, Any]],
    path: str | Path,
) -> None:
    try:
        import plotly.graph_objects as go
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError("Pareto HTML requires plotly") from exc

    rows = [
        row
        for row in summarize_sweep_results(results)
        if row["status"] == "ok"
        and row["simulation_end_time"] is not None
        and row["mean_request_e2e"] is not None
    ]
    if not rows:
        raise ValueError("no successful sweep cases to plot")
    eligible = pareto_eligible_rows(rows)
    eligible_names = {str(row["name"]) for row in eligible}
    valid_points = [
        (
            str(row["name"]),
            float(row["simulation_end_time"]),
            float(row["mean_request_e2e"]),
        )
        for row in eligible
    ]
    invalid_points = [
        (
            str(row["name"]),
            float(row["simulation_end_time"]),
            float(row["mean_request_e2e"]),
        )
        for row in rows
        if str(row["name"]) not in eligible_names
    ]
    frontier = pareto_frontier(valid_points)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[point[1] for point in valid_points],
            y=[point[2] for point in valid_points],
            mode="markers+text",
            text=[point[0] for point in valid_points],
            textposition="top center",
            name="sweep cases",
        )
    )
    if invalid_points:
        fig.add_trace(
            go.Scatter(
                x=[point[1] for point in invalid_points],
                y=[point[2] for point in invalid_points],
                mode="markers+text",
                text=[point[0] for point in invalid_points],
                textposition="top center",
                marker={"symbol": "x-open", "size": 10},
                name="needs full simulation (order/truncation)",
            )
        )
    if frontier:
        fig.add_trace(
            go.Scatter(
                x=[point[1] for point in frontier],
                y=[point[2] for point in frontier],
                mode="lines+markers",
                text=[point[0] for point in frontier],
                name="Pareto frontier",
            )
        )
    fig.update_layout(
        title="Event-DAG duration sweep",
        xaxis_title="simulation end time (s, lower is better)",
        yaxis_title="mean request E2E (s, lower is better)",
    )
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(output_path), include_plotlyjs="cdn")


def _sweep_cli(args: argparse.Namespace) -> int:
    dag = _load_event_graph(args.graph)
    cases = load_sweep_cases(args.cases)
    results = sweep_event_dag(dag, cases)
    payload = {
        "graph": args.graph,
        "cases": results,
        "table": summarize_sweep_results(results),
    }
    if args.out:
        Path(args.out).write_text(
            json.dumps(payload, indent=2, sort_keys=True),
            encoding="utf-8",
        )
    if args.csv:
        write_sweep_csv(results, args.csv)
    if args.html:
        write_sweep_pareto_html(results, args.html)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0 if all(case["status"] == "ok" for case in results) else 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    record = subparsers.add_parser("record", help="record one sequential run")
    record.add_argument("--graph", required=True, help="output EventDAG JSON")
    record.add_argument(
        "--no-resource-edges",
        action="store_true",
        help="record only causal edges, not execution-scope resource edges",
    )
    record.add_argument(
        "--fingerprint",
        help="opaque reuse fingerprint to store in DAG metadata",
    )
    record.add_argument(
        "frontier_args",
        nargs=argparse.REMAINDER,
        help="Frontier CLI args after --",
    )
    record.set_defaults(handler=_record_cli)

    replay = subparsers.add_parser(
        "replay",
        help="recompute timestamps under duration overrides",
    )
    replay.add_argument("--graph", required=True)
    replay.add_argument("--out", help="optional ReplayResult JSON")
    _add_duration_override_arguments(replay)
    replay.set_defaults(handler=_replay_cli)

    compare = subparsers.add_parser(
        "compare",
        help="replay one graph and compare it with a full-run reference",
    )
    compare.add_argument("--graph", required=True)
    compare.add_argument("--reference", required=True)
    compare.add_argument("--out", help="optional comparison JSON")
    _add_duration_override_arguments(compare)
    compare.set_defaults(handler=_compare_cli)

    compress = subparsers.add_parser(
        "compress",
        help="replace repeated event subgraphs with motif templates",
    )
    compress.add_argument("--graph", required=True)
    compress.add_argument("--out", required=True)
    compress.add_argument("--motif-size", type=int, default=10)
    compress.add_argument("--min-occurrences", type=int, default=4)
    compress.set_defaults(handler=_compress_cli)

    expand = subparsers.add_parser(
        "expand",
        help="expand a compressed event DAG back to a full DAG",
    )
    expand.add_argument("--graph", required=True)
    expand.add_argument("--out", required=True)
    expand.set_defaults(handler=_expand_cli)

    sweep = subparsers.add_parser(
        "sweep",
        help="replay one graph for every case in a JSON sweep file",
    )
    sweep.add_argument("--graph", required=True)
    sweep.add_argument("--cases", required=True)
    sweep.add_argument("--out", help="optional sweep result JSON")
    sweep.add_argument("--csv", help="optional flattened CSV table")
    sweep.add_argument("--html", help="optional Pareto HTML plot")
    sweep.set_defaults(handler=_sweep_cli)

    args = parser.parse_args(argv)
    return int(args.handler(args))


_MOTIF_REEXPORTS = {
    "CompressedEventDAG",
    "MotifInstance",
    "MotifInternalEdge",
    "MotifTemplate",
    "compress_event_dag",
    "replay_compressed_event_dag",
}


def __getattr__(name: str):
    """Re-export motif APIs for callers that import them from this module."""

    if name in _MOTIF_REEXPORTS:
        from frontier.analysis import event_dag_motifs

        return getattr(event_dag_motifs, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


if __name__ == "__main__":
    raise SystemExit(main())
