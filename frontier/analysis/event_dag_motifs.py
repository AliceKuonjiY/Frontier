"""Motif compression for recorded Frontier event DAGs.

This module is split from :mod:`frontier.analysis.event_dag` so the core
recorder/replay module stays below the repository's 2,000-line soft limit.
"""

from __future__ import annotations

import heapq
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from frontier.analysis.event_dag import (
    DurationOverrides,
    EventDAG,
    EventEdge,
    EventNode,
    ReplayResult,
    SCHEMA_VERSION,
    _EVENT_TIME_EPS,
    _apply_truncation_guard,
    _jsonable,
    _recorded_time_limit,
    _replay_edge_delay,
)

_DETAIL_DELETE = "__frontier_event_dag_delete__"
_MOTIF_RELATIVE_TIME_EPS = 1e-12


def _detail_diff(base: Mapping[str, Any], actual: Mapping[str, Any]) -> Dict[str, Any]:
    diff: Dict[str, Any] = {}
    for key in set(base) | set(actual):
        if key not in actual:
            diff[str(key)] = {_DETAIL_DELETE: True}
        elif key not in base or base[key] != actual[key]:
            diff[str(key)] = _jsonable(actual[key])
    return diff


def _merge_detail_diff(
    base: Mapping[str, Any],
    diff: Mapping[str, Any],
) -> Dict[str, Any]:
    merged = dict(base)
    for key, value in diff.items():
        if isinstance(value, Mapping) and value.get(_DETAIL_DELETE) is True:
            merged.pop(key, None)
        else:
            merged[key] = value
    return merged


@dataclass(frozen=True)
class MotifInternalEdge:
    parent_index: int
    child_index: int
    delay: float
    kind: str = "causal"


@dataclass(frozen=True)
class MotifTemplate:
    types: Tuple[str, ...]
    internal_edges: Tuple[MotifInternalEdge, ...]
    relative_times: Tuple[float, ...]
    details: Tuple[Mapping[str, Any], ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "types": list(self.types),
            "internal_edges": [
                {
                    "parent_index": edge.parent_index,
                    "child_index": edge.child_index,
                    "delay": edge.delay,
                    "kind": edge.kind,
                }
                for edge in self.internal_edges
            ],
            "relative_times": list(self.relative_times),
            "details": [_jsonable(detail) for detail in self.details],
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "MotifTemplate":
        return cls(
            types=tuple(str(value) for value in raw["types"]),
            internal_edges=tuple(
                MotifInternalEdge(
                    parent_index=int(edge["parent_index"]),
                    child_index=int(edge["child_index"]),
                    delay=float(edge["delay"]),
                    kind=str(edge.get("kind", "causal")),
                )
                for edge in raw.get("internal_edges", [])
            ),
            relative_times=tuple(float(value) for value in raw["relative_times"]),
            details=tuple(dict(value) for value in raw.get("details", [])),
        )


@dataclass(frozen=True)
class MotifInstance:
    motif_index: int
    node_ids: Tuple[int, ...]
    base_time: float
    relative_times: Optional[Tuple[float, ...]]
    targets: Tuple[Optional[str], ...]
    orders: Tuple[int, ...]
    detail_diffs: Tuple[Mapping[str, Any], ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "motif_index": self.motif_index,
            "node_ids": list(self.node_ids),
            "base_time": self.base_time,
            "relative_times": (
                None
                if self.relative_times is None
                else list(self.relative_times)
            ),
            "targets": list(self.targets),
            "orders": list(self.orders),
            "detail_diffs": [_jsonable(diff) for diff in self.detail_diffs],
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "MotifInstance":
        raw_relative_times = raw.get("relative_times")
        return cls(
            motif_index=int(raw["motif_index"]),
            node_ids=tuple(int(value) for value in raw["node_ids"]),
            base_time=float(raw["base_time"]),
            relative_times=(
                None
                if raw_relative_times is None
                else tuple(float(value) for value in raw_relative_times)
            ),
            targets=tuple(
                None if value is None else str(value)
                for value in raw.get("targets", [])
            ),
            orders=tuple(int(value) for value in raw["orders"]),
            detail_diffs=tuple(
                dict(value) for value in raw.get("detail_diffs", [])
            ),
        )


@dataclass
class CompressedEventDAG:
    motifs: List[MotifTemplate]
    instances: List[MotifInstance]
    loose_nodes: List[EventNode]
    loose_edges: List[EventEdge]
    roots: List[int]
    metadata: Dict[str, Any] = field(default_factory=dict)
    request_arrivals: Dict[int, float] = field(default_factory=dict)
    request_completions: Dict[int, Optional[float]] = field(default_factory=dict)
    request_completion_events: Dict[int, int] = field(default_factory=dict)
    unhandled_event_ids: List[int] = field(default_factory=list)
    dispatch_order: List[int] = field(default_factory=list)
    original_node_count: int = 0
    original_edge_count: int = 0
    schema_version: int = SCHEMA_VERSION
    format: str = "frontier.event_dag.compressed"

    def validate(self) -> None:
        """Validate a compressed DAG before expansion or replay."""

        if self.schema_version != SCHEMA_VERSION:
            raise ValueError(
                "Unsupported compressed EventDAG schema_version="
                f"{self.schema_version!r}; expected {SCHEMA_VERSION}"
            )
        if not isinstance(self.motifs, list) or not isinstance(
            self.instances, list
        ):
            raise ValueError("Compressed EventDAG motifs/instances must be lists")

        node_ids: set[int] = set()

        def add_node(node: EventNode) -> None:
            if node.id in node_ids:
                raise ValueError(
                    f"Compressed EventDAG contains duplicate node id={node.id}"
                )
            if not math.isfinite(node.time):
                raise ValueError(
                    f"Compressed EventDAG node {node.id} has non-finite time"
                )
            node_ids.add(node.id)

        for node in self.loose_nodes:
            add_node(node)

        for motif_index, motif in enumerate(self.motifs):
            if len(motif.types) != len(motif.relative_times):
                raise ValueError(
                    f"Motif {motif_index} type/relative-time count mismatch"
                )
            if len(motif.types) != len(motif.details):
                raise ValueError(
                    f"Motif {motif_index} type/detail count mismatch"
                )
            if any(not math.isfinite(value) for value in motif.relative_times):
                raise ValueError(
                    f"Motif {motif_index} contains non-finite relative times"
                )
            for edge in motif.internal_edges:
                if not (
                    0 <= edge.parent_index < len(motif.types)
                    and 0 <= edge.child_index < len(motif.types)
                ):
                    raise ValueError(
                        f"Motif {motif_index} internal edge index out of range"
                    )
                if not math.isfinite(edge.delay):
                    raise ValueError(
                        f"Motif {motif_index} internal edge has non-finite delay"
                    )
                if edge.kind not in {"causal", "resource", "anchor"}:
                    raise ValueError(
                        f"Motif {motif_index} internal edge has unknown kind "
                        f"{edge.kind!r}"
                    )

        for instance in self.instances:
            if not 0 <= instance.motif_index < len(self.motifs):
                raise ValueError(
                    "Motif instance references missing motif_index="
                    f"{instance.motif_index}"
                )
            motif = self.motifs[instance.motif_index]
            if len(instance.node_ids) != len(motif.types):
                raise ValueError(
                    "Motif instance node count does not match template"
                )
            relative_times = (
                motif.relative_times
                if instance.relative_times is None
                else instance.relative_times
            )
            if len(relative_times) != len(motif.types):
                raise ValueError(
                    "Motif instance relative-time count mismatch"
                )
            if any(not math.isfinite(float(value)) for value in relative_times):
                raise ValueError(
                    "Motif instance contains non-finite relative times"
                )
            if not math.isfinite(float(instance.base_time)):
                raise ValueError(
                    "Motif instance contains a non-finite base time"
                )
            for local_index, node_id in enumerate(instance.node_ids):
                if node_id in node_ids:
                    raise ValueError(
                        "Compressed EventDAG contains duplicate node id="
                        f"{node_id}"
                    )
                node_ids.add(node_id)

        for edge in self.loose_edges:
            if edge.parent not in node_ids or edge.child not in node_ids:
                raise ValueError(
                    "Compressed EventDAG loose edge references a missing node: "
                    f"{edge.parent} -> {edge.child}"
                )
            if not math.isfinite(edge.delay):
                raise ValueError(
                    "Compressed EventDAG loose edge has non-finite delay: "
                    f"{edge.parent} -> {edge.child}"
                )
            if edge.kind not in {"causal", "resource", "anchor"}:
                raise ValueError(
                    "Compressed EventDAG loose edge has unknown kind "
                    f"{edge.kind!r}"
                )
        for root in self.roots:
            if root not in node_ids:
                raise ValueError(
                    f"Compressed EventDAG root references a missing node: {root}"
                )
        dispatched = set()
        for raw_node_id in self.dispatch_order:
            node_id = int(raw_node_id)
            if node_id not in node_ids:
                raise ValueError(
                    "Compressed EventDAG dispatch_order references a missing "
                    f"node: {node_id}"
                )
            if node_id in dispatched:
                raise ValueError(
                    "Compressed EventDAG dispatch_order contains duplicate "
                    f"node {node_id}"
                )
            dispatched.add(node_id)
        unhandled = set()
        for raw_node_id in self.unhandled_event_ids:
            node_id = int(raw_node_id)
            if node_id not in node_ids:
                raise ValueError(
                    "Compressed EventDAG unhandled_event_ids references a "
                    f"missing node: {node_id}"
                )
            if node_id in unhandled:
                raise ValueError(
                    "Compressed EventDAG unhandled_event_ids contains duplicate "
                    f"node {node_id}"
                )
            if node_id in dispatched:
                raise ValueError(
                    "Compressed EventDAG node appears in both dispatch_order "
                    f"and unhandled_event_ids: {node_id}"
                )
            unhandled.add(node_id)
        for request_id, raw_event_id in self.request_completion_events.items():
            event_id = int(raw_event_id)
            if int(request_id) not in self.request_arrivals:
                raise ValueError(
                    "Compressed EventDAG request_completion_events references "
                    f"an unknown request: {request_id}"
                )
            if event_id not in node_ids:
                raise ValueError(
                    "Compressed EventDAG request_completion_events references "
                    f"a missing event: request={request_id}, event={event_id}"
                )
            if event_id in unhandled:
                raise ValueError(
                    "Compressed EventDAG request_completion_events references "
                    f"an unhandled event: request={request_id}, event={event_id}"
                )

    def expand(self) -> EventDAG:
        self.validate()
        nodes: Dict[int, EventNode] = {
            node.id: node for node in self.loose_nodes
        }
        edges: List[EventEdge] = list(self.loose_edges)
        for instance in self.instances:
            template = self.motifs[instance.motif_index]
            if len(instance.node_ids) != len(template.types):
                raise ValueError("Motif instance node count does not match template")
            relative_times = (
                template.relative_times
                if instance.relative_times is None
                else instance.relative_times
            )
            if len(relative_times) != len(template.types):
                raise ValueError("Motif instance relative-time count mismatch")
            for local_index, node_id in enumerate(instance.node_ids):
                nodes[node_id] = EventNode(
                    id=node_id,
                    type=template.types[local_index],
                    time=instance.base_time + float(relative_times[local_index]),
                    target=(
                        instance.targets[local_index]
                        if local_index < len(instance.targets)
                        else None
                    ),
                    details=_merge_detail_diff(
                        template.details[local_index],
                        (
                            instance.detail_diffs[local_index]
                            if local_index < len(instance.detail_diffs)
                            else {}
                        ),
                    ),
                    order=(
                        instance.orders[local_index]
                        if local_index < len(instance.orders)
                        else local_index
                    ),
                )
            for edge in template.internal_edges:
                edges.append(
                    EventEdge(
                        parent=instance.node_ids[edge.parent_index],
                        child=instance.node_ids[edge.child_index],
                        delay=float(edge.delay),
                        kind=edge.kind,
                    )
                )
        dag = EventDAG(
            nodes=nodes,
            edges=edges,
            roots=list(self.roots),
            metadata=dict(self.metadata),
            request_arrivals=dict(self.request_arrivals),
            request_completions=dict(self.request_completions),
            request_completion_events=dict(self.request_completion_events),
            unhandled_event_ids=list(self.unhandled_event_ids),
            dispatch_order=list(self.dispatch_order),
            schema_version=self.schema_version,
        )
        dag.validate()
        return dag

    def replay(
        self,
        overrides: Optional[DurationOverrides] = None,
        *,
        validate_baseline: bool = True,
    ) -> ReplayResult:
        """Replay the compressed graph without expanding it to an EventDAG."""

        return replay_compressed_event_dag(
            self,
            overrides,
            validate_baseline=validate_baseline,
        )

    def summary_stats(self) -> Dict[str, Any]:
        """Return cheap compression counts without expanding the DAG."""

        return {
            "original_nodes": self.original_node_count,
            "original_edges": self.original_edge_count,
            "motifs": len(self.motifs),
            "instances": len(self.instances),
            "loose_nodes": len(self.loose_nodes),
            "loose_edges": len(self.loose_edges),
            "expanded_nodes": self.original_node_count,
            "expanded_edges": self.original_edge_count,
        }

    def compression_stats(self) -> Dict[str, Any]:
        expanded = self.expand()
        original_payload = json.dumps(expanded.to_dict(), sort_keys=True)
        compressed_payload = json.dumps(self.to_dict(), sort_keys=True)
        return {
            "original_nodes": self.original_node_count,
            "original_edges": self.original_edge_count,
            "motifs": len(self.motifs),
            "instances": len(self.instances),
            "loose_nodes": len(self.loose_nodes),
            "loose_edges": len(self.loose_edges),
            "expanded_nodes": len(expanded.nodes),
            "expanded_edges": len(expanded.edges),
            "original_json_bytes": len(original_payload.encode("utf-8")),
            "compressed_json_bytes": len(compressed_payload.encode("utf-8")),
            "compression_ratio": (
                len(compressed_payload.encode("utf-8"))
                / len(original_payload.encode("utf-8"))
                if original_payload
                else 1.0
            ),
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            "format": self.format,
            "schema_version": self.schema_version,
            "metadata": _jsonable(self.metadata),
            "motifs": [motif.to_dict() for motif in self.motifs],
            "instances": [instance.to_dict() for instance in self.instances],
            "loose_nodes": [
                {
                    "id": node.id,
                    "type": node.type,
                    "time": node.time,
                    "target": node.target,
                    "details": _jsonable(node.details),
                    "order": node.order,
                }
                for node in self.loose_nodes
            ],
            "loose_edges": [
                {
                    "parent": edge.parent,
                    "child": edge.child,
                    "delay": edge.delay,
                    "kind": edge.kind,
                }
                for edge in self.loose_edges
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
            "unhandled_event_ids": sorted(
                int(value) for value in self.unhandled_event_ids
            ),
            "dispatch_order": [int(value) for value in self.dispatch_order],
            "original_node_count": int(self.original_node_count),
            "original_edge_count": int(self.original_edge_count),
        }

    def save(self, path: str | Path) -> None:
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(self.to_dict(), indent=2, sort_keys=True),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> "CompressedEventDAG":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("Compressed EventDAG file must contain a JSON object")
        return cls.from_dict(payload)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "CompressedEventDAG":
        if raw.get("format") != "frontier.event_dag.compressed":
            raise ValueError("Not a compressed EventDAG payload")
        if int(raw.get("schema_version", SCHEMA_VERSION)) != SCHEMA_VERSION:
            raise ValueError(
                "Unsupported compressed EventDAG schema_version="
                f"{raw.get('schema_version')!r}; expected {SCHEMA_VERSION}"
            )
        compressed = cls(
            motifs=[MotifTemplate.from_dict(value) for value in raw.get("motifs", [])],
            instances=[
                MotifInstance.from_dict(value) for value in raw.get("instances", [])
            ],
            loose_nodes=[
                EventNode(
                    id=int(value["id"]),
                    type=str(value["type"]),
                    time=float(value["time"]),
                    target=(
                        None if value.get("target") is None else str(value["target"])
                    ),
                    details=dict(value.get("details") or {}),
                    order=int(value.get("order", value["id"])),
                )
                for value in raw.get("loose_nodes", [])
            ],
            loose_edges=[
                EventEdge(
                    parent=int(value["parent"]),
                    child=int(value["child"]),
                    delay=float(value["delay"]),
                    kind=str(value.get("kind", "causal")),
                )
                for value in raw.get("loose_edges", [])
            ],
            roots=[int(value) for value in raw.get("roots", [])],
            metadata=dict(raw.get("metadata") or {}),
            request_arrivals={
                int(key): float(value)
                for key, value in (raw.get("request_arrivals") or {}).items()
            },
            request_completions={
                int(key): None if value is None else float(value)
                for key, value in (raw.get("request_completions") or {}).items()
            },
            request_completion_events={
                int(key): int(value)
                for key, value in (
                    raw.get("request_completion_events") or {}
                ).items()
            },
            unhandled_event_ids=[
                int(value) for value in raw.get("unhandled_event_ids", [])
            ],
            dispatch_order=[
                int(value) for value in raw.get("dispatch_order", [])
            ],
            original_node_count=int(raw.get("original_node_count", 0)),
            original_edge_count=int(raw.get("original_edge_count", 0)),
            schema_version=int(raw.get("schema_version", SCHEMA_VERSION)),
        )
        compressed.validate()
        return compressed


def _window_signature(
    dag: EventDAG,
    node_ids: Sequence[int],
    outgoing: Optional[Mapping[int, Sequence[EventEdge]]] = None,
) -> Tuple[Any, ...]:
    index = {node_id: position for position, node_id in enumerate(node_ids)}
    internal_edges = []
    if outgoing is None:
        outgoing = {}
        for edge in dag.edges:
            outgoing.setdefault(edge.parent, []).append(edge)
    for parent in node_ids:
        parent_index = index[parent]
        for edge in outgoing.get(parent, ()):
            child_index = index.get(edge.child)
            if child_index is None:
                continue
            internal_edges.append(
                (
                    parent_index,
                    child_index,
                    float(edge.delay),
                    edge.kind,
                )
            )
    return (
        tuple(dag.nodes[node_id].type for node_id in node_ids),
        tuple(sorted(internal_edges)),
    )


def _relative_times(dag: EventDAG, node_ids: Sequence[int]) -> Tuple[float, ...]:
    base_time = float(dag.nodes[node_ids[0]].time)
    return tuple(float(dag.nodes[node_id].time) - base_time for node_id in node_ids)


def compress_event_dag(
    dag: EventDAG,
    *,
    motif_size: int = 10,
    min_occurrences: int = 4,
) -> CompressedEventDAG:
    """Compress repeated contiguous event subgraphs into motif templates.

    The compressor detects windows with the same event-type sequence and the
    same internal edge pattern.  It picks non-overlapping occurrences greedily,
    stores one template for each pattern, and keeps the remaining nodes and all
    edges that cross a motif boundary as loose data.  Expansion is lossless.
    """

    dag.validate()
    if motif_size < 2:
        raise ValueError("motif_size must be >= 2")
    if min_occurrences < 2:
        raise ValueError("min_occurrences must be >= 2")

    outgoing: Dict[int, List[EventEdge]] = {}
    for edge in dag.edges:
        outgoing.setdefault(edge.parent, []).append(edge)

    order = sorted(
        dag.nodes,
        key=lambda node_id: (round(dag.nodes[node_id].time, 9), node_id),
    )
    signatures: Dict[Tuple[Any, ...], List[Tuple[int, ...]]] = {}
    for start in range(len(order) - motif_size + 1):
        node_ids = tuple(order[start:start + motif_size])
        signature = _window_signature(dag, node_ids, outgoing)
        signatures.setdefault(signature, []).append(node_ids)

    candidates = [
        (signature, windows)
        for signature, windows in signatures.items()
        if len(windows) >= min_occurrences
    ]
    candidates.sort(
        key=lambda item: (-len(item[1]) * motif_size, item[0][0]),
    )

    used_node_ids: set[int] = set()
    selected: List[Tuple[Tuple[Any, ...], List[Tuple[int, ...]]]] = []
    for signature, windows in candidates:
        chosen = []
        candidate_used: set[int] = set()
        for window in windows:
            if used_node_ids.intersection(window):
                continue
            if candidate_used.intersection(window):
                continue
            chosen.append(window)
            candidate_used.update(window)
        if len(chosen) >= min_occurrences:
            used_node_ids.update(candidate_used)
            selected.append((signature, chosen))

    if not selected:
        return CompressedEventDAG(
            motifs=[],
            instances=[],
            loose_nodes=sorted(dag.nodes.values(), key=lambda node: node.id),
            loose_edges=list(dag.edges),
            roots=list(dag.roots),
            metadata=dict(dag.metadata),
            request_arrivals=dict(dag.request_arrivals),
            request_completions=dict(dag.request_completions),
            request_completion_events=dict(dag.request_completion_events),
            unhandled_event_ids=list(dag.unhandled_event_ids),
            dispatch_order=list(dag.dispatch_order),
            original_node_count=len(dag.nodes),
            original_edge_count=len(dag.edges),
        )

    motifs: List[MotifTemplate] = []
    instances: List[MotifInstance] = []
    motif_node_ids: set[int] = set()
    for motif_index, (signature, windows) in enumerate(selected):
        node_types, _internal_edge_signature = signature
        first_window = windows[0]
        first_relative_times = _relative_times(dag, first_window)
        template_details = tuple(
            dict(dag.nodes[node_id].details) for node_id in first_window
        )
        first_index = {
            node_id: position
            for position, node_id in enumerate(first_window)
        }
        internal_edges = []
        for parent in first_window:
            for edge in outgoing.get(parent, ()):
                child_index = first_index.get(edge.child)
                if child_index is None:
                    continue
                internal_edges.append(
                    MotifInternalEdge(
                        parent_index=first_index[parent],
                        child_index=child_index,
                        delay=float(edge.delay),
                        kind=edge.kind,
                    )
                )
        motifs.append(
            MotifTemplate(
                types=node_types,
                internal_edges=tuple(internal_edges),
                relative_times=first_relative_times,
                details=template_details,
            )
        )
        for window in windows:
            relative_times = _relative_times(dag, window)
            relative_override = (
                None
                if all(
                    abs(left - right) <= _MOTIF_RELATIVE_TIME_EPS
                    for left, right in zip(relative_times, first_relative_times)
                )
                else relative_times
            )
            instances.append(
                MotifInstance(
                    motif_index=motif_index,
                    node_ids=window,
                    base_time=float(dag.nodes[window[0]].time),
                    relative_times=relative_override,
                    targets=tuple(dag.nodes[node_id].target for node_id in window),
                    orders=tuple(dag.nodes[node_id].order for node_id in window),
                    detail_diffs=tuple(
                        _detail_diff(
                            template_details[local_index],
                            dag.nodes[node_id].details,
                        )
                        for local_index, node_id in enumerate(window)
                    ),
                )
            )
            motif_node_ids.update(window)

    loose_nodes = [
        node for node in dag.nodes.values() if node.id not in motif_node_ids
    ]
    internal_edge_keys: set[Tuple[int, int]] = set()
    for instance in instances:
        template = motifs[instance.motif_index]
        for edge in template.internal_edges:
            internal_edge_keys.add(
                (
                    instance.node_ids[edge.parent_index],
                    instance.node_ids[edge.child_index],
                )
            )
    loose_edges = [
        edge
        for edge in dag.edges
        if (edge.parent, edge.child) not in internal_edge_keys
    ]
    return CompressedEventDAG(
        motifs=motifs,
        instances=instances,
        loose_nodes=sorted(loose_nodes, key=lambda node: node.id),
        loose_edges=loose_edges,
        roots=list(dag.roots),
        metadata=dict(dag.metadata),
        request_arrivals=dict(dag.request_arrivals),
        request_completions=dict(dag.request_completions),
        request_completion_events=dict(dag.request_completion_events),
        unhandled_event_ids=list(dag.unhandled_event_ids),
        dispatch_order=list(dag.dispatch_order),
        original_node_count=len(dag.nodes),
        original_edge_count=len(dag.edges),
    )


def _compressed_node_views(
    compressed: CompressedEventDAG,
) -> tuple[
    Dict[int, str],
    Dict[int, float],
    Dict[int, int],
    Dict[int, List[Tuple[int, float, str]]],
    Dict[int, Tuple[int, ...]],
]:
    types: Dict[int, str] = {}
    times: Dict[int, float] = {}
    orders: Dict[int, int] = {}
    incoming: Dict[int, List[Tuple[int, float, str]]] = {}
    completion_requests: Dict[int, Tuple[int, ...]] = {}
    need_details = not bool(compressed.request_completion_events)

    def add_node(
        node_id: int,
        event_type: str,
        time: float,
        order: int,
        details: Mapping[str, Any],
    ) -> None:
        types[node_id] = event_type
        times[node_id] = float(time)
        orders[node_id] = int(order)
        incoming.setdefault(node_id, [])
        if event_type == "GlobalBatchEndEvent":
            raw_ids = details.get("request_ids")
            if isinstance(raw_ids, (list, tuple)):
                completion_requests[node_id] = tuple(int(value) for value in raw_ids)

    for node in compressed.loose_nodes:
        add_node(
            node.id,
            node.type,
            node.time,
            node.order,
            node.details if need_details else {},
        )

    for instance in compressed.instances:
        template = compressed.motifs[instance.motif_index]
        relative_times = (
            template.relative_times
            if instance.relative_times is None
            else instance.relative_times
        )
        for local_index, node_id in enumerate(instance.node_ids):
            diff = (
                instance.detail_diffs[local_index]
                if local_index < len(instance.detail_diffs)
                else {}
            )
            details = (
                _merge_detail_diff(
                    template.details[local_index],
                    diff,
                )
                if need_details
                else {}
            )
            add_node(
                node_id,
                template.types[local_index],
                instance.base_time + float(relative_times[local_index]),
                (
                    instance.orders[local_index]
                    if local_index < len(instance.orders)
                    else local_index
                ),
                details,
            )
        for edge in template.internal_edges:
            parent = instance.node_ids[edge.parent_index]
            child = instance.node_ids[edge.child_index]
            incoming[child].append(
                (parent, float(edge.delay), edge.kind)
            )

    for edge in compressed.loose_edges:
        incoming[edge.child].append((edge.parent, float(edge.delay), edge.kind))

    return types, times, orders, incoming, completion_requests


def replay_compressed_event_dag(
    compressed: CompressedEventDAG,
    overrides: Optional[DurationOverrides] = None,
    *,
    validate_baseline: bool = True,
) -> ReplayResult:
    """Replay a compressed DAG without materializing a full EventDAG."""

    compressed.validate()
    overrides = overrides or DurationOverrides()
    overrides.validate()
    types, baseline_times, orders, incoming, completion_requests = (
        _compressed_node_views(compressed)
    )
    if not types:
        raise ValueError("Compressed EventDAG contains no nodes")
    handled_ids = set(types) - set(compressed.unhandled_event_ids)

    import heapq

    indegree = {node_id: len(parents) for node_id, parents in incoming.items()}
    ready = [
        (orders.get(node_id, node_id), node_id)
        for node_id, degree in indegree.items()
        if degree == 0
    ]
    heapq.heapify(ready)
    order: List[int] = []
    children: Dict[int, List[int]] = {node_id: [] for node_id in types}
    for child, parents in incoming.items():
        for parent, _delay, _kind in parents:
            children.setdefault(parent, []).append(child)
    while ready:
        _ordinal, node_id = heapq.heappop(ready)
        order.append(node_id)
        for child in children.get(node_id, ()):
            indegree[child] -= 1
            if indegree[child] == 0:
                heapq.heappush(ready, (orders.get(child, child), child))
    if len(order) != len(types):
        raise ValueError("Compressed EventDAG contains a cycle")

    def compute_times(
        applied_overrides: DurationOverrides,
        *,
        include_resource: bool = True,
    ) -> Tuple[Dict[int, float], Optional[Tuple[int, float, float]]]:
        times: Dict[int, float] = {}
        mismatch: Optional[Tuple[int, float, float]] = None
        root_ids = set(compressed.roots)
        for node_id in order:
            all_parents = incoming[node_id]
            dependency_parents = [
                parent for parent in all_parents if parent[2] != "resource"
            ]
            if node_id in root_ids:
                new_time = baseline_times[node_id]
            else:
                parents = (
                    all_parents
                    if include_resource
                    else dependency_parents
                )
                if not parents:
                    new_time = baseline_times[node_id]
                else:
                    new_time = max(
                        times[parent]
                        + _replay_edge_delay(
                            types[parent],
                            types[node_id],
                            delay,
                            kind,
                            applied_overrides,
                        )
                        for parent, delay, kind in parents
                    )
            times[node_id] = new_time
            if (
                mismatch is None
                and abs(new_time - baseline_times[node_id]) > _EVENT_TIME_EPS
            ):
                mismatch = (node_id, baseline_times[node_id], new_time)
        return times, mismatch

    def completion_times(
        times: Mapping[int, float],
    ) -> Dict[int, Optional[float]]:
        completions: Dict[int, Optional[float]] = {
            request_id: None for request_id in compressed.request_arrivals
        }
        if compressed.request_completion_events:
            for request_id, event_id in compressed.request_completion_events.items():
                if request_id not in completions:
                    continue
                if compressed.request_completions.get(request_id) is None:
                    continue
                if event_id not in handled_ids or event_id not in times:
                    continue
                completions[request_id] = float(times[event_id])
            return completions

        for node_id, request_ids in completion_requests.items():
            if node_id not in handled_ids:
                continue
            completion_time = float(times[node_id])
            for request_id in request_ids:
                if compressed.request_completions.get(request_id) is None:
                    continue
                current = completions.get(request_id)
                if current is None or completion_time > current:
                    completions[request_id] = completion_time
        return completions

    if validate_baseline:
        baseline_times_result, baseline_mismatch = compute_times(
            DurationOverrides()
        )
        if baseline_mismatch is not None:
            node_id, saved_time, replay_time = baseline_mismatch
            raise ValueError(
                "Compressed EventDAG baseline replay mismatch: "
                f"node={node_id}, saved={saved_time}, replay={replay_time}"
            )
        if compressed.request_completion_events:
            baseline_completions = completion_times(baseline_times_result)
            for request_id, saved_completion in compressed.request_completions.items():
                replay_completion = baseline_completions.get(request_id)
                if saved_completion is None:
                    if replay_completion is not None:
                        raise ValueError(
                            "Compressed EventDAG baseline completion mismatch: "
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
                        "Compressed EventDAG baseline completion mismatch: "
                        f"request={request_id}, saved={saved_completion}, "
                        f"replay={replay_completion}. The DAG does not encode "
                        "the event that actually completed the request."
                    )

    event_times, _ = compute_times(overrides)
    if compressed.dispatch_order:
        ordered = [
            int(value)
            for value in compressed.dispatch_order
            if int(value) in handled_ids
        ]
        if set(ordered) == handled_ids:
            original_order = ordered
        else:
            original_order = sorted(
                handled_ids,
                key=lambda node_id: (baseline_times[node_id], node_id),
            )
    else:
        original_order = sorted(
            handled_ids,
            key=lambda node_id: (baseline_times[node_id], node_id),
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

    causal_times, _ = compute_times(overrides, include_resource=False)
    first_resource_order_change = None
    for child, parents in incoming.items():
        if child not in handled_ids:
            continue
        for parent, _delay, kind in parents:
            if kind != "resource" or parent not in handled_ids:
                continue
            if (causal_times[child], child) < (
                causal_times[parent],
                parent,
            ):
                first_resource_order_change = (parent, child)
                break
        if first_resource_order_change is not None:
            break

    unhandled_ids = set(compressed.unhandled_event_ids)
    completions = completion_times(event_times)
    time_limit = _recorded_time_limit(compressed.metadata)
    (
        completions,
        truncation_invalid,
        truncation_reason,
        replay_simulation_end_time,
    ) = _apply_truncation_guard(
        time_limit,
        event_times,
        handled_ids,
        unhandled_ids,
        completions,
        compressed.request_completion_events,
        bool(compressed.metadata.get("time_limit_reached", False)),
        len(compressed.request_arrivals),
    )
    e2e: Dict[int, Optional[float]] = {}
    for request_id, arrival in compressed.request_arrivals.items():
        completion = completions.get(request_id)
        e2e[request_id] = (
            None if completion is None else float(completion) - float(arrival)
        )

    return ReplayResult(
        event_times=event_times,
        request_completions=completions,
        request_e2e=e2e,
        simulation_end_time=replay_simulation_end_time,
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
