"""Analysis tools for recorded Frontier runs."""

from __future__ import annotations

from typing import Any

__all__ = [
    "CompressedEventDAG",
    "DurationOverrides",
    "EventDAG",
    "EventDAGRecorder",
    "EventEdge",
    "EventNode",
    "MotifInstance",
    "MotifInternalEdge",
    "MotifTemplate",
    "ReplayResult",
    "compress_event_dag",
    "duration_overrides_from_case",
    "pareto_eligible_rows",
    "pareto_frontier",
    "record_simulation",
    "replay_compressed_event_dag",
    "replay_event_dag",
    "simulation_fingerprint",
    "summarize_sweep_results",
    "write_sweep_csv",
    "write_sweep_pareto_html",
]


_MOTIF_NAMES = {
    "CompressedEventDAG",
    "MotifInstance",
    "MotifInternalEdge",
    "MotifTemplate",
    "compress_event_dag",
    "replay_compressed_event_dag",
}


def __getattr__(name: str) -> Any:
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    if name in _MOTIF_NAMES:
        from frontier.analysis import event_dag_motifs

        return getattr(event_dag_motifs, name)
    from frontier.analysis import event_dag

    return getattr(event_dag, name)
