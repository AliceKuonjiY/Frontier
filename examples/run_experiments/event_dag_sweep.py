#!/usr/bin/env python3
"""Record one Qwen3-4B/HPP2 PD-AF run and sweep duration changes.

This is the performance-harness integration for ``frontier.analysis.event_dag``.
It reuses the fixed Qwen3-4B/HPP2 case matrix in
``run_pdaf_experiments.build_all_configs()`` and records the chosen case once.
The sweep then changes transfer/compute durations on the saved DAG instead of
rerunning the simulator.

With ``--validate-reference`` the harness also reruns a full simulation for
cases that can be mapped back to real Frontier configuration flags, records a
reference event DAG, and compares the duration-only replay against it.

Example::

    python -m examples.run_experiments.event_dag_sweep \
        --case p4d4_tp2 \
        --validate-reference \
        --output-dir outputs/event_dag_sweep/p4d4_tp2
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import subprocess
import sys
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from frontier.analysis.event_dag import (  # noqa: E402
    EventDAG,
    compare_replay_to_reference,
    compress_event_dag,
    duration_overrides_from_case,
    record_simulation,
    replay_event_dag,
    simulation_fingerprint,
    sweep_event_dag,
    write_sweep_csv,
    write_sweep_pareto_html,
)
from examples.run_experiments.run_pdaf_experiments import (  # noqa: E402
    REQUIRED_DATA,
    build_all_configs,
    build_command,
    current_source,
    source_fingerprint,
)


M2N_EDGE = "M2NTransferStartEvent->M2NTransferEndEvent"
KV_EDGE = "KVCacheTransferStartEvent->KVCacheTransferEndEvent"
M2N_P2P_DISABLED_FLAG = (
    "--no-analytical_m2_n_transfer_config_enable_p2p_optimization"
)
REFERENCE_ARGS_FIELD = "reference_args"

DEFAULT_CASES = [
    {"name": "baseline", "scale_all": 1.0},
    {
        "name": "m2n_latency_plus_20us",
        "add_edge_ms": {
            M2N_EDGE: 0.020,
        },
    },
    {
        "name": "m2n_latency_plus_100us",
        "add_edge_ms": {
            M2N_EDGE: 0.100,
        },
    },
    {
        "name": "kv_latency_plus_100us",
        "add_edge_ms": {
            KV_EDGE: 0.100,
        },
    },
    {"name": "compute_plus_5pct", "scale_parent": {"ReplicaStageScheduleEvent": 1.05}},
    {"name": "compute_plus_10pct", "scale_parent": {"ReplicaStageScheduleEvent": 1.10}},
    {"name": "all_duration_plus_5pct", "scale_all": 1.05},
]


def _select_experiment(name: str):
    for experiment in build_all_configs():
        if experiment.name == name:
            return experiment
    available = ", ".join(sorted(case.name for case in build_all_configs()))
    raise SystemExit(f"Unknown case {name!r}; available: {available}")


def _frontier_args(experiment, output_dir: Path, training_threads: int) -> list[str]:
    command = build_command(
        experiment,
        metrics_output_dir=output_dir / "simulation",
        training_threads=training_threads,
        cache_dir=output_dir / "predictor_cache",
    )
    if command[:3] != [sys.executable, "-m", "frontier.main"]:
        raise RuntimeError(f"Unexpected Frontier command prefix: {command[:3]!r}")
    return command[3:]


def _case_name(case: Mapping[str, Any], index: int) -> str:
    return str(case.get("name", f"case_{index:03d}"))


def _safe_name(name: str) -> str:
    cleaned = "".join(
        character if character.isalnum() or character in "._-" else "_"
        for character in str(name)
    ).strip("._-")
    if not cleaned or cleaned in {".", ".."}:
        return "case"
    return cleaned


def _compressed_is_stale(
    dag_path: Path,
    compressed_path: Path | None,
) -> bool:
    """Return whether a compressed graph predates its source DAG file."""

    if (
        compressed_path is None
        or not dag_path.exists()
        or not compressed_path.exists()
    ):
        return False
    return dag_path.stat().st_mtime > compressed_path.stat().st_mtime


def _fingerprint_matches(
    metadata: Mapping[str, Any],
    expected: str,
) -> bool:
    return metadata.get("simulation_fingerprint") == expected


def _profiling_data_fingerprint(root: Path) -> str:
    digest = hashlib.sha256()
    for relative in sorted(REQUIRED_DATA):
        path = root / relative
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        if not path.exists():
            digest.update(b"missing")
            continue
        digest.update(str(path.stat().st_size).encode("ascii"))
        digest.update(b"\0")
        with path.open("rb") as handle:
            while True:
                chunk = handle.read(1024 * 1024)
                if not chunk:
                    break
                digest.update(chunk)
    return digest.hexdigest()


def _combined_fingerprint(
    args_fingerprint: str,
    source_identity: str,
    data_identity: str,
) -> str:
    payload = json.dumps(
        {
            "args": args_fingerprint,
            "source": source_identity,
            "data": data_identity,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _option_value(args: Sequence[str], flag: str) -> str | None:
    try:
        index = list(args).index(flag)
    except ValueError:
        return None
    if index + 1 >= len(args):
        return None
    return str(args[index + 1])


def _option_span(args: Sequence[str], flag: str) -> tuple[int, int] | None:
    try:
        index = list(args).index(flag)
    except ValueError:
        return None
    end = index + 1
    while end < len(args) and not args[end].startswith("--"):
        end += 1
    return index, end


def _set_option_values(
    args: list[str],
    flag: str,
    values: Sequence[str],
) -> list[str]:
    result = list(args)
    span = _option_span(result, flag)
    if span is None:
        result.extend([flag, *[str(value) for value in values]])
        return result
    start, end = span
    result[start + 1 : end] = [str(value) for value in values]
    return result


def _set_option(args: list[str], flag: str, value: str) -> list[str]:
    return _set_option_values(args, flag, [str(value)])


def _remove_option(args: list[str], flag: str) -> list[str]:
    result = list(args)
    while True:
        span = _option_span(result, flag)
        if span is None:
            return result
        start, end = span
        del result[start:end]


def _opposite_boolean_flag(flag: str) -> str:
    if flag.startswith("--no-"):
        return "--" + flag[5:]
    return "--no-" + flag[2:]


def _apply_reference_args(
    args: Sequence[str],
    reference_args: Sequence[str],
) -> list[str]:
    """Apply extra Frontier CLI tokens to an existing argument list.

    Existing value flags are replaced in place.  Flags may take multiple
    values (for example CUDA Graph capture sizes), and boolean flags remove
    their opposite ``--flag`` / ``--no-flag`` form.
    """

    if isinstance(reference_args, (str, bytes)) or not isinstance(
        reference_args, Sequence
    ):
        raise ValueError("reference_args must be a list of CLI tokens")
    tokens = [str(token) for token in reference_args]
    result = list(args)
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if not token.startswith("--"):
            raise ValueError(
                f"reference_args token must start with '--': {token!r}"
            )
        if "=" in token:
            flag, value = token.split("=", 1)
            result = _set_option_values(result, flag, [value])
            index += 1
            continue

        values = []
        next_index = index + 1
        while next_index < len(tokens) and not tokens[next_index].startswith("--"):
            values.append(tokens[next_index])
            next_index += 1
        if values:
            result = _set_option_values(result, token, values)
        else:
            result = _remove_option(
                result,
                _opposite_boolean_flag(token),
            )
            if token not in result:
                result.append(token)
        index = next_index
    return result


def _case_reference_args(
    case: Mapping[str, Any],
    frontier_args: Sequence[str],
) -> list[str] | None:
    """Return full-run reference args for a sweep case.

    Explicit ``reference_args`` always win.  Otherwise only simple
    ``add_edge_ms`` cases for the M2N and KV transfer edges are mapped back to
    the analytical transfer latency flags.
    """

    if REFERENCE_ARGS_FIELD in case:
        raw = case[REFERENCE_ARGS_FIELD]
        if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence) or not raw:
            raise ValueError(
                f"case {_case_name(case, 0)!r} reference_args must be a "
                "non-empty list of CLI tokens"
            )
        return [str(token) for token in raw]

    override_keys = set(case) - {"name", "note"}
    if override_keys != {"add_edge_ms"}:
        return None
    raw_add_edges = case.get("add_edge_ms")
    if not isinstance(raw_add_edges, Mapping) or len(raw_add_edges) != 1:
        return None

    edge_key, raw_value = next(iter(raw_add_edges.items()))
    edge_key = str(edge_key)
    if isinstance(raw_value, bool) or not isinstance(raw_value, (int, float)):
        return None
    add_ms = float(raw_value)
    if not math.isfinite(add_ms) or add_ms < 0.0:
        return None

    if edge_key == M2N_EDGE:
        if _option_value(
            frontier_args, "--m2n_transfer_config_type"
        ) != "analytical":
            return None
        base_latency = _option_value(
            frontier_args,
            "--analytical_m2_n_transfer_config_network_latency_ms",
        )
        if base_latency is None:
            return None
        delta_ms = add_ms
        # build_command disables the p2p optimization by default, so the
        # configured latency maps 1:1 to the transfer duration.  If a future
        # command enables that optimization, the predictor divides the total
        # by 1.2 and the configured delta must be scaled back up.
        if M2N_P2P_DISABLED_FLAG not in frontier_args:
            delta_ms *= 1.2
        return [
            "--analytical_m2_n_transfer_config_network_latency_ms",
            str(float(base_latency) + delta_ms),
        ]

    if edge_key == KV_EDGE:
        if _option_value(
            frontier_args, "--kv_cache_transfer_config_type"
        ) != "analytical":
            return None
        base_latency = _option_value(
            frontier_args,
            "--analytical_kv_cache_transfer_config_network_latency_ms",
        )
        if base_latency is None:
            return None
        return [
            "--analytical_kv_cache_transfer_config_network_latency_ms",
            str(float(base_latency) + add_ms),
        ]

    return None


def _ensure_unique_reference_dirs(
    selected: Sequence[tuple[str, Mapping[str, Any]]],
) -> None:
    seen: dict[str, str] = {}
    for name, _case in selected:
        safe = _safe_name(name)
        if safe in seen:
            raise SystemExit(
                "reference case names collide after path sanitization: "
                f"{seen[safe]!r} and {name!r} -> {safe!r}"
            )
        seen[safe] = name


def _select_reference_cases(
    cases: Sequence[Mapping[str, Any]],
    requested_names: str | None,
    frontier_args: Sequence[str],
) -> tuple[list[tuple[str, Mapping[str, Any]]], list[str]]:
    named = [
        (_case_name(case, index), case) for index, case in enumerate(cases)
    ]
    if requested_names:
        requested = list(
            dict.fromkeys(
                token.strip()
                for token in requested_names.split(",")
                if token.strip()
            )
        )
        by_name = dict(named)
        missing = [name for name in requested if name not in by_name]
        if missing:
            available = ", ".join(name for name, _case in named)
            raise SystemExit(
                f"Unknown --reference-cases value(s) {missing}; available: {available}"
            )
        selected = [(name, by_name[name]) for name in requested]
        unsupported = [
            name
            for name, case in selected
            if _case_reference_args(case, frontier_args) is None
        ]
        if unsupported:
            raise SystemExit(
                "Selected reference case(s) have no real-config mapping: "
                f"{unsupported}. Add a non-empty 'reference_args' list to the "
                "case so a full simulation can be rerun."
            )
        _ensure_unique_reference_dirs(selected)
        return selected, []

    selected = []
    skipped = []
    for name, case in named:
        if _case_reference_args(case, frontier_args) is None:
            skipped.append(name)
        else:
            selected.append((name, case))
    _ensure_unique_reference_dirs(selected)
    return selected, skipped


def _reference_command(
    frontier_args: Sequence[str],
    reference_args: Sequence[str],
    reference_dir: Path,
    run_id: str,
) -> list[str]:
    args = _apply_reference_args(frontier_args, reference_args)
    args = _set_option(
        args,
        "--metrics_config_output_dir",
        str(reference_dir / "simulation"),
    )
    args = _set_option(args, "--metrics_config_run_id", run_id)
    return args


def _run_reference_record(
    frontier_args: Sequence[str],
    dag_path: Path,
    log_path: Path,
    fingerprint: str,
) -> int:
    command = [
        sys.executable,
        "-m",
        "frontier.analysis.event_dag",
        "record",
        "--graph",
        str(dag_path),
        "--fingerprint",
        fingerprint,
        "--",
        *frontier_args,
    ]
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log:
        log.write(" ".join(command) + "\n\n")
        log.flush()
        completed = subprocess.run(
            command,
            cwd=REPO_ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    return completed.returncode


def compare_case_to_reference(
    baseline: EventDAG,
    case: Mapping[str, Any],
    reference: EventDAG,
) -> dict[str, Any]:
    """Replay one case and compare it with a full-run reference DAG."""

    replay = replay_event_dag(
        baseline,
        duration_overrides_from_case(case),
    )
    return compare_replay_to_reference(baseline, replay, reference)


def _format_error_ms(value: Any) -> str:
    return "n/a" if value is None else f"{float(value):.6g}ms"


def _within_tolerance(
    comparison: Mapping[str, Any],
    tolerance_ms: float,
) -> bool:
    event_ok = True
    if comparison.get("event_id_aligned"):
        event_error = comparison.get("max_event_time_error_ms")
        event_ok = (
            event_error is not None
            and abs(float(event_error)) <= tolerance_ms
        )

    baseline_total = int(comparison.get("baseline_request_count", 0))
    reference_total = int(comparison.get("reference_request_count", 0))
    baseline_completed = int(
        comparison.get("baseline_completed_request_count", 0)
    )
    reference_completed = int(
        comparison.get("reference_completed_request_count", 0)
    )
    replay_completed = int(
        comparison.get("replay_completed_request_count", 0)
    )
    common_completed = int(
        comparison.get("common_completed_request_count", 0)
    )
    request_ok = (
        baseline_total > 0
        and baseline_total
        == reference_total
        == baseline_completed
        == reference_completed
        == replay_completed
        == common_completed
        and not comparison.get("request_ids_missing_in_reference")
        and not comparison.get("request_ids_extra_in_reference")
        and int(
            comparison.get("request_completion_status_mismatch_count", 0)
        )
        == 0
    )

    completion_error = comparison.get("max_request_completion_error_ms")
    completion_ok = (
        completion_error is not None
        and abs(float(completion_error)) <= tolerance_ms
    )
    end_error = comparison.get("simulation_end_error_ms")
    end_ok = end_error is not None and abs(float(end_error)) <= tolerance_ms
    return (
        bool(comparison.get("event_type_counts_equal"))
        and event_ok
        and request_ok
        and completion_ok
        and end_ok
        and not comparison.get("replay_resource_order_conflict")
        and not comparison.get("replay_truncation_invalid")
    )


def reference_validation_row(result: Mapping[str, Any]) -> dict[str, Any]:
    comparison = result.get("comparison") or {}
    return {
        "name": result.get("name"),
        "status": result.get("status"),
        "within_tolerance": result.get("within_tolerance", False),
        "structure_equal": comparison.get("structure_equal"),
        "event_id_aligned": comparison.get("event_id_aligned"),
        "event_alignment": comparison.get("event_alignment"),
        "event_type_counts_equal": comparison.get("event_type_counts_equal"),
        "event_type_mismatch_count": comparison.get(
            "event_type_mismatch_count"
        ),
        "event_identity_mismatch_count": comparison.get(
            "event_identity_mismatch_count"
        ),
        "node_count_delta": comparison.get("node_count_delta"),
        "edge_count_delta": comparison.get("edge_count_delta"),
        "max_event_time_error_ms": comparison.get("max_event_time_error_ms"),
        "max_event_time_error_event_id": comparison.get(
            "max_event_time_error_event_id"
        ),
        "max_request_completion_error_ms": comparison.get(
            "max_request_completion_error_ms"
        ),
        "max_request_completion_error_request_id": comparison.get(
            "max_request_completion_error_request_id"
        ),
        "common_request_count": comparison.get("common_request_count"),
        "common_completed_request_count": comparison.get(
            "common_completed_request_count"
        ),
        "baseline_request_count": comparison.get("baseline_request_count"),
        "reference_request_count": comparison.get("reference_request_count"),
        "baseline_completed_request_count": comparison.get(
            "baseline_completed_request_count"
        ),
        "reference_completed_request_count": comparison.get(
            "reference_completed_request_count"
        ),
        "replay_completed_request_count": comparison.get(
            "replay_completed_request_count"
        ),
        "request_completion_status_mismatch_count": comparison.get(
            "request_completion_status_mismatch_count"
        ),
        "requests_missing_in_reference_count": len(
            comparison.get("request_ids_missing_in_reference") or []
        ),
        "requests_extra_in_reference_count": len(
            comparison.get("request_ids_extra_in_reference") or []
        ),
        "simulation_end_error_ms": comparison.get("simulation_end_error_ms"),
        "order_changed": comparison.get("order_changed"),
        "replay_resource_order_conflict": comparison.get(
            "replay_resource_order_conflict"
        ),
        "replay_truncation_invalid": comparison.get(
            "replay_truncation_invalid"
        ),
        "replay_truncation_reason": comparison.get(
            "replay_truncation_reason"
        ),
        "reference_graph": result.get("reference_graph"),
        "error": result.get("error"),
    }


def write_reference_validation_csv(
    results: Sequence[Mapping[str, Any]],
    path: str | Path,
) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "name",
        "status",
        "within_tolerance",
        "structure_equal",
        "event_id_aligned",
        "event_alignment",
        "event_type_counts_equal",
        "event_type_mismatch_count",
        "event_identity_mismatch_count",
        "node_count_delta",
        "edge_count_delta",
        "max_event_time_error_ms",
        "max_event_time_error_event_id",
        "max_request_completion_error_ms",
        "max_request_completion_error_request_id",
        "common_request_count",
        "common_completed_request_count",
        "baseline_request_count",
        "reference_request_count",
        "baseline_completed_request_count",
        "reference_completed_request_count",
        "replay_completed_request_count",
        "request_completion_status_mismatch_count",
        "requests_missing_in_reference_count",
        "requests_extra_in_reference_count",
        "simulation_end_error_ms",
        "order_changed",
        "replay_resource_order_conflict",
        "replay_truncation_invalid",
        "replay_truncation_reason",
        "reference_graph",
        "error",
    ]
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(reference_validation_row(result) for result in results)


def _write_sweep_html_if_available(
    results: Sequence[Mapping[str, Any]],
    path: Path,
) -> str | None:
    try:
        write_sweep_pareto_html(results, path)
    except (RuntimeError, ValueError) as exc:
        print(
            f"[sweep] skipping Pareto HTML: {exc}",
            file=sys.stderr,
            flush=True,
        )
        return None
    return str(path)


def _load_cases(path: Path | None) -> list[dict[str, Any]]:
    if path is None:
        return list(DEFAULT_CASES)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        payload = payload.get("cases")
    if not isinstance(payload, list) or not payload:
        raise SystemExit("--cases-file must contain a non-empty list or {'cases': [...]}")
    cases = [dict(case) for case in payload]
    names = [_case_name(case, index) for index, case in enumerate(cases)]
    if len(set(names)) != len(names):
        duplicates = sorted(
            name for name in set(names) if names.count(name) > 1
        )
        raise SystemExit(f"duplicate case names in --cases-file: {duplicates}")
    return cases


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", default="p4d4_tp2", help="Qwen3-4B/HPP2 case name")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--num-requests", type=int, default=None)
    parser.add_argument("--training-threads", type=int, default=1)
    parser.add_argument("--motif-size", type=int, default=18)
    parser.add_argument("--min-occurrences", type=int, default=4)
    parser.add_argument("--cases-file", type=Path, default=None)
    parser.add_argument(
        "--reuse-graph",
        action="store_true",
        help="reuse an existing event DAG or event_dag_motifs.json instead of rerunning the simulation",
    )
    parser.add_argument(
        "--no-compress",
        action="store_true",
        help="sweep the full event DAG and skip motif compression",
    )
    parser.add_argument("--dummy", action="store_true", help="smoke run with dummy execution times")
    parser.add_argument("--dummy-execution-time-ms", type=float, default=1.0)
    parser.add_argument(
        "--validate-reference",
        action="store_true",
        help="rerun full simulations for mapped cases and compare replay error",
    )
    parser.add_argument(
        "--reference-cases",
        default=None,
        help="comma-separated case names to validate (default: all mapped cases)",
    )
    parser.add_argument(
        "--reuse-reference",
        action="store_true",
        help="reuse an existing reference event_dag.json when present",
    )
    parser.add_argument(
        "--reference-tolerance-ms",
        type=float,
        default=1e-3,
        help="pass/fail tolerance for reference error columns",
    )
    parser.add_argument(
        "--fail-on-reference-mismatch",
        action="store_true",
        help="return non-zero when a reference comparison exceeds tolerance",
    )
    parser.add_argument(
        "--no-html",
        action="store_true",
        help="skip the optional Pareto HTML output",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if (
        args.reference_cases
        or args.reuse_reference
        or args.fail_on_reference_mismatch
    ) and not args.validate_reference:
        parser.error("reference options require --validate-reference")
    if args.reference_tolerance_ms < 0.0:
        parser.error("--reference-tolerance-ms must be non-negative")

    experiment = _select_experiment(args.case)
    if args.num_requests is not None:
        experiment = replace(experiment, num_req=int(args.num_requests))
    output_dir = args.output_dir or (
        REPO_ROOT
        / "outputs"
        / "event_dag_sweep"
        / f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{experiment.name}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    frontier_args = _frontier_args(
        experiment,
        output_dir,
        args.training_threads,
    )
    if args.dummy:
        frontier_args.extend(
            [
                "--random_forrest_execution_time_predictor_config_enable_dummy_mode",
                "--random_forrest_execution_time_predictor_config_dummy_execution_time_ms",
                str(args.dummy_execution_time_ms),
            ]
        )
    source_identity = source_fingerprint(
        current_source(exclude_paths=[output_dir])
    )
    data_identity = _profiling_data_fingerprint(REPO_ROOT)
    baseline_fingerprint = _combined_fingerprint(
        simulation_fingerprint(frontier_args),
        source_identity,
        data_identity,
    )
    cases = _load_cases(args.cases_file)

    reference_cases: list[tuple[str, Mapping[str, Any]]] = []
    skipped_reference_cases: list[str] = []
    if args.validate_reference:
        reference_cases, skipped_reference_cases = _select_reference_cases(
            cases,
            args.reference_cases,
            frontier_args,
        )
        if not reference_cases:
            raise SystemExit(
                "--validate-reference found no cases that can be mapped to a "
                "full simulation. Add a non-empty 'reference_args' list to at "
                "least one case in --cases-file."
            )
        for name in skipped_reference_cases:
            print(
                f"[reference] skip {name}: no real-config mapping; add "
                f"'{REFERENCE_ARGS_FIELD}' to the case",
                flush=True,
            )

    command_preview = [sys.executable, "-m", "frontier.main", *frontier_args]
    if args.dry_run:
        print(" ".join(command_preview))
        for name, case in reference_cases:
            reference_args = _case_reference_args(
                case,
                frontier_args,
            )
            if reference_args is None:
                raise RuntimeError(f"reference mapping disappeared for {name!r}")
            reference_dir = output_dir / "reference" / _safe_name(name)
            reference_command_args = _reference_command(
                frontier_args,
                reference_args,
                reference_dir,
                f"{experiment.name}__ref__{_safe_name(name)}",
            )
            print(
                " ".join(
                    [
                        sys.executable,
                        "-m",
                        "frontier.analysis.event_dag",
                        "record",
                        "--graph",
                        str(reference_dir / "event_dag.json"),
                        "--",
                        *reference_command_args,
                    ]
                )
            )
        return 0

    old_argv = sys.argv
    sys.argv = ["frontier.main", *frontier_args]
    try:
        from frontier.config import SimulationConfig

        config = SimulationConfig.create_from_cli_args()
    finally:
        sys.argv = old_argv

    dag_path = output_dir / "event_dag.json"
    compressed_path = (
        None if args.no_compress else output_dir / "event_dag_motifs.json"
    )
    dag: EventDAG | None = None
    reused = False
    if args.reuse_graph:
        compressed_is_stale = _compressed_is_stale(
            dag_path,
            compressed_path,
        )
        if (
            not args.no_compress
            and compressed_path is not None
            and compressed_path.exists()
            and not compressed_is_stale
        ):
            from frontier.analysis.event_dag_motifs import CompressedEventDAG

            candidate = CompressedEventDAG.load(compressed_path)
            if not _fingerprint_matches(
                candidate.metadata,
                baseline_fingerprint,
            ):
                print(
                    "[reuse] compressed graph was recorded with a different "
                    "configuration; re-recording",
                    flush=True,
                )
            else:
                compressed = candidate
                reused = True
        elif dag_path.exists():
            if compressed_is_stale:
                print(
                    "[reuse] compressed graph is older than event_dag.json; "
                    "using the full DAG",
                    flush=True,
                )
            candidate_dag = EventDAG.load(dag_path)
            if not _fingerprint_matches(
                candidate_dag.metadata,
                baseline_fingerprint,
            ):
                print(
                    "[reuse] event_dag.json was recorded with a different "
                    "configuration; re-recording",
                    flush=True,
                )
            else:
                dag = candidate_dag
                compressed = dag
                compressed_path = None
                reused = True
    if not reused:
        dag = record_simulation(
            config,
            metadata={
                "case": experiment.name,
                "sys_arch": getattr(config, "sys_arch", None),
                "simulation_mode": getattr(config, "simulation_mode", None),
                "model_name": "Qwen3-4B",
                "case": experiment.name,
                "simulation_fingerprint": baseline_fingerprint,
            },
        )
        dag.save(dag_path)
        if compressed_path is not None and compressed_path.exists():
            compressed_path.unlink()
        if args.no_compress:
            compressed = dag
        else:
            compressed = compress_event_dag(
                dag,
                motif_size=args.motif_size,
                min_occurrences=args.min_occurrences,
            )
            compressed.save(compressed_path)

    if args.validate_reference and dag is None:
        dag = compressed.expand()
        if not dag_path.exists():
            dag.save(dag_path)

    results = sweep_event_dag(compressed, cases)
    (output_dir / "sweep_results.json").write_text(
        json.dumps(
            {
                "case": experiment.name,
                "graph": str(dag_path),
                "compressed_graph": (
                    None if compressed_path is None else str(compressed_path)
                ),
                "cases": results,
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    write_sweep_csv(results, output_dir / "sweep_results.csv")
    pareto_html = None
    if not args.no_html:
        pareto_html = _write_sweep_html_if_available(
            results,
            output_dir / "sweep_pareto.html",
        )

    validation_results: list[dict[str, Any]] = []
    if args.validate_reference:
        for name, case in reference_cases:
            reference_dir = output_dir / "reference" / _safe_name(name)
            reference_dir.mkdir(parents=True, exist_ok=True)
            reference_dag_path = reference_dir / "event_dag.json"
            log_path = reference_dir / "record.log"
            try:
                reference_args = _case_reference_args(
                    case,
                    frontier_args,
                )
                if reference_args is None:
                    raise ValueError(
                        "case has no reference_args mapping; add a non-empty "
                        "'reference_args' list"
                    )
                reference_command_args = _reference_command(
                    frontier_args,
                    reference_args,
                    reference_dir,
                    f"{experiment.name}__ref__{_safe_name(name)}",
                )
                expected_reference_fingerprint = _combined_fingerprint(
                    simulation_fingerprint(reference_command_args),
                    source_identity,
                    data_identity,
                )
                reference = None
                if args.reuse_reference and reference_dag_path.exists():
                    candidate = EventDAG.load(reference_dag_path)
                    if not _fingerprint_matches(
                        candidate.metadata,
                        expected_reference_fingerprint,
                    ):
                        print(
                            "[reference] existing reference was recorded with "
                            f"a different configuration; re-recording {name}",
                            flush=True,
                        )
                    else:
                        print(
                            f"[reference] reuse {name}: {reference_dag_path}",
                            flush=True,
                        )
                        reference = candidate
                if reference is None:
                    print(
                        f"[reference] recording {name} with a full simulation",
                        flush=True,
                    )
                    returncode = _run_reference_record(
                        reference_command_args,
                        reference_dag_path,
                        log_path,
                        expected_reference_fingerprint,
                    )
                    if returncode != 0:
                        raise RuntimeError(
                            "reference simulation failed with exit code "
                            f"{returncode}; see {log_path}"
                        )
                    reference = EventDAG.load(reference_dag_path)
                    if not _fingerprint_matches(
                        reference.metadata,
                        expected_reference_fingerprint,
                    ):
                        raise RuntimeError(
                            "reference fingerprint mismatch after recording: "
                            f"expected={expected_reference_fingerprint}, "
                            f"actual={reference.metadata.get('simulation_fingerprint')}"
                        )
                comparison = compare_case_to_reference(dag, case, reference)
                within_tolerance = _within_tolerance(
                    comparison,
                    args.reference_tolerance_ms,
                )
                event_error_text = _format_error_ms(
                    comparison.get("max_event_time_error_ms")
                )
                completion_error_text = _format_error_ms(
                    comparison.get("max_request_completion_error_ms")
                )
                end_error_text = _format_error_ms(
                    comparison.get("simulation_end_error_ms")
                )
                print(
                    f"[reference] {name}: "
                    f"event_id_aligned={comparison['event_id_aligned']} "
                    f"event_type_counts_equal="
                    f"{comparison['event_type_counts_equal']} "
                    f"max_event_error={event_error_text} "
                    f"max_completion_error={completion_error_text} "
                    f"end_error={end_error_text} "
                    f"within_tolerance={within_tolerance}",
                    flush=True,
                )
                validation_results.append(
                    {
                        "name": name,
                        "status": "ok",
                        "reference_graph": str(reference_dag_path),
                        "comparison": comparison,
                        "within_tolerance": within_tolerance,
                        "error": None,
                    }
                )
            except Exception as exc:
                validation_results.append(
                    {
                        "name": name,
                        "status": "error",
                        "reference_graph": str(reference_dag_path),
                        "comparison": None,
                        "within_tolerance": False,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
                print(
                    f"[reference] {name}: ERROR {type(exc).__name__}: {exc}",
                    flush=True,
                )

        validation_path = output_dir / "reference_validation.json"
        validation_path.write_text(
            json.dumps(
                {
                    "case": experiment.name,
                    "graph": str(dag_path),
                    "tolerance_ms": args.reference_tolerance_ms,
                    "cases": validation_results,
                    "skipped": skipped_reference_cases,
                },
                indent=2,
                sort_keys=True,
            ),
            encoding="utf-8",
        )
        write_reference_validation_csv(
            validation_results,
            output_dir / "reference_validation.csv",
        )

    stats = (
        compressed.summary_stats()
        if hasattr(compressed, "summary_stats")
        else None
    )
    if (
        stats is not None
        and dag_path.exists()
        and compressed_path is not None
        and compressed_path.exists()
    ):
        stats["original_file_bytes"] = dag_path.stat().st_size
        stats["compressed_file_bytes"] = compressed_path.stat().st_size
        stats["file_compression_ratio"] = (
            stats["compressed_file_bytes"] / stats["original_file_bytes"]
        )
    summary = {
        "case": experiment.name,
        "output_dir": str(output_dir),
        "event_dag": str(dag_path),
        "compressed_graph": (
            None if compressed_path is None else str(compressed_path)
        ),
        "compression": stats,
        "cases": len(results),
        "csv": str(output_dir / "sweep_results.csv"),
        "pareto_html": pareto_html,
    }
    if args.validate_reference:
        summary.update(
            {
                "reference_validation": str(
                    output_dir / "reference_validation.json"
                ),
                "reference_csv": str(
                    output_dir / "reference_validation.csv"
                ),
                "reference_cases": [
                    result["name"] for result in validation_results
                ],
                "reference_skipped": skipped_reference_cases,
                "reference_all_within_tolerance": all(
                    result.get("within_tolerance")
                    for result in validation_results
                ),
            }
        )
    print(json.dumps(summary, indent=2, sort_keys=True))

    sweep_ok = all(case.get("status") == "ok" for case in results)
    reference_ok = all(
        result.get("status") == "ok" for result in validation_results
    )
    if args.fail_on_reference_mismatch:
        reference_ok = reference_ok and all(
            result.get("within_tolerance") for result in validation_results
        )
    return 0 if sweep_ok and reference_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
