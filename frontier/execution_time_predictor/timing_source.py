"""Timing-source provenance and opt-in SOL timing-bound target resolution."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import is_dataclass, replace
from typing import Any

import pandas as pd

from frontier.config.execution_time_predictor_config import normalize_sol_timing_bound
from frontier.config.quantization_manager import (
    TIMING_SOURCE_DUMMY,
    TIMING_SOURCE_ESTIMATED_SOL,
    TIMING_SOURCE_ESTIMATED_SOL_SERIAL,
    TIMING_SOURCE_MEASURED,
    TIMING_SOURCE_MISSING,
    TIMING_SOURCE_NOT_LOADED,
)
from frontier.execution_time_predictor.kernel_gap import describe_kernel_gap_config
from frontier.execution_time_predictor.measurement_input_paths import resolve_training_file_paths
from frontier.types import ClusterType

_ESTIMATED_SOL_SOURCES = frozenset({TIMING_SOURCE_ESTIMATED_SOL, TIMING_SOURCE_ESTIMATED_SOL_SERIAL})
_FFN_ONLY_COMPUTE_OPS = frozenset(
    {"mlp_up_proj", "mlp_down_proj", "mlp_act", "share_expert_up_proj", "share_expert_down_proj", "share_expert_act"}
)
_DECODE_FFN_OWNED_COMPUTE_OPS = _FFN_ONLY_COMPUTE_OPS | frozenset({"add"})


def extract_present_median_ops(df: pd.DataFrame) -> set[str]:
    return {c[11:-7] for c in df.columns if c.startswith("time_stats.") and c.endswith(".median")}


def extract_present_roofline_ops(df: pd.DataFrame, sol_timing_bound: str = "default") -> set[str]:
    bound = normalize_sol_timing_bound(sol_timing_bound)
    if bound == "default":
        return set()
    suffix = ".rank_fp16_serial_ms" if bound == "serial" else ".rank_fp16_roofline_ms"
    ops: set[str] = set()
    for col in df.columns:
        if not col.startswith("roofline."):
            continue
        if col.endswith(suffix) and not df[col].isna().all():
            ops.add(col[len("roofline.") : -len(suffix)])
        elif col.endswith(".rank_dm_ms") and not df[col].isna().all():
            op = col[len("roofline.") : -len(".rank_dm_ms")]
            if f"roofline.{op}.rank_fp16_compute_ms" not in df.columns:
                ops.add(op)
    return ops


def extract_present_compute_ops(df: pd.DataFrame, sol_timing_bound: str = "default") -> set[str]:
    bound = normalize_sol_timing_bound(sol_timing_bound)
    if bound == "default":
        return extract_present_median_ops(df)
    return extract_present_median_ops(df) | extract_present_roofline_ops(df, bound)


def filter_compute_ops_for_cluster_role(
    operation_names: Sequence[str], cluster_type: ClusterType | None, *, sys_arch: str
) -> list[str]:
    """Keep only linear/compute ops owned by ``cluster_type`` in PD-AF."""
    if sys_arch != "pd-af-disaggregation" or cluster_type is None:
        return list(operation_names)
    if cluster_type == ClusterType.DECODE_FFN:
        return [op for op in operation_names if op in _DECODE_FFN_OWNED_COMPUTE_OPS]
    if cluster_type == ClusterType.DECODE_ATTN:
        return [op for op in operation_names if op not in _FFN_ONLY_COMPUTE_OPS]
    return list(operation_names)


def _has_non_nan(df: pd.DataFrame, col: str) -> bool:
    return col in df.columns and not df[col].isna().all()


def resolve_compute_target_column(
    df: pd.DataFrame, op_name: str, sol_timing_bound: str = "default", *, file_path: str = ""
) -> str:
    """Resolve the training target column for ``op_name`` under ``sol_timing_bound``."""
    bound = normalize_sol_timing_bound(sol_timing_bound)
    if bound == "default":
        return f"time_stats.{op_name}.median"
    src = f"'{file_path}'" if file_path else "the compute profiling table"
    suffix = ".rank_fp16_serial_ms" if bound == "serial" else ".rank_fp16_roofline_ms"
    if not any(c.startswith("roofline.") and (c.endswith(suffix) or c.endswith(".rank_dm_ms")) and not df[c].isna().all() for c in df.columns):
        raise ValueError(f"sol_timing_bound={bound!r} requires roofline.<op>{suffix} or roofline.<op>.rank_dm_ms columns, absent from {src}.")
    target_col = f"roofline.{op_name}{suffix}"
    if _has_non_nan(df, target_col):
        return target_col
    dm_col = f"roofline.{op_name}.rank_dm_ms"
    if _has_non_nan(df, dm_col) and f"roofline.{op_name}.rank_fp16_compute_ms" not in df.columns:
        return dm_col
    raise ValueError(f"sol_timing_bound={bound!r} requested for operator {op_name!r}, but {target_col!r} is missing or all-NaN in {src}.")


def _single_source_value(df: pd.DataFrame, col: str, *, file_path: str) -> str | None:
    if col not in df.columns:
        return None
    vals = sorted({str(v).strip() for v in df[col].dropna().tolist() if str(v).strip()})
    if len(vals) > 1:
        raise ValueError(f"Multiple {col} values found in '{file_path}': {vals}.")
    return vals[0].lower() if vals else None


def infer_operator_timing_source(
    df: pd.DataFrame, op_name: str, *, sol_timing_bound: str = "default", file_path: str = ""
) -> str:
    """Infer the timing-source label for one operator in a profiling DataFrame."""
    bound = normalize_sol_timing_bound(sol_timing_bound)
    if bound != "default":
        target = resolve_compute_target_column(df, op_name, bound, file_path=file_path)
        return (
            TIMING_SOURCE_ESTIMATED_SOL_SERIAL
            if target.endswith(".rank_fp16_serial_ms")
            else TIMING_SOURCE_ESTIMATED_SOL
        )
    declared = _single_source_value(df, f"{op_name}_median_source", file_path=file_path) or _single_source_value(df, "timing_source", file_path=file_path)
    if declared is not None:
        return declared
    count_col = f"time_stats.{op_name}.count"
    if any(c.startswith(f"roofline.{op_name}.") for c in df.columns) and count_col in df.columns and not df[count_col].dropna().empty and (df[count_col].dropna() == 0).all():
        return TIMING_SOURCE_ESTIMATED_SOL
    return TIMING_SOURCE_MEASURED


def infer_timing_sources_by_op(
    df: pd.DataFrame, operation_names: Sequence[str], *, sol_timing_bound: str = "default", file_path: str = ""
) -> dict[str, str]:
    bound = normalize_sol_timing_bound(sol_timing_bound)
    present = extract_present_compute_ops(df, bound)
    return {op: infer_operator_timing_source(df, op, sol_timing_bound=bound, file_path=file_path) for op in operation_names if op in present}


def prepare_compute_metadata_registration(
    df: pd.DataFrame, file_path: str, operation_names: Sequence[str], metadata: Any,
    *, cluster_type: ClusterType | None, sys_arch: str, sol_timing_bound: str = "default",
    filter_by_cluster_role: bool = True,
) -> tuple[list[str], Any]:
    """Filter compute ops by cluster role/presence and apply SOL timing-source labels."""
    bound = normalize_sol_timing_bound(sol_timing_bound)
    role_ops = (
        filter_compute_ops_for_cluster_role(operation_names, cluster_type, sys_arch=sys_arch)
        if filter_by_cluster_role
        else list(operation_names)
    )
    present = extract_present_compute_ops(df, bound)
    ops = [op for op in role_ops if op in present] if present else role_ops
    if bound != "default" and is_dataclass(metadata) and ops:
        metadata = replace(metadata, timing_source_by_op=infer_timing_sources_by_op(df, ops, sol_timing_bound=bound, file_path=file_path))
    return ops, metadata


def build_system_metrics_timing_provenance(
    cluster_configs: Mapping[ClusterType, Any], quant_manager: Any, *, sys_arch: str
) -> dict[str, Any]:
    """Build ``timing_source_summary`` and ``operator_timing_sources`` for system_metrics.json."""
    cluster_op_sources = quant_manager.get_cluster_operation_timing_sources() if hasattr(quant_manager, "get_cluster_operation_timing_sources") else {}
    op_rows = quant_manager.get_operation_precision_metadata() if hasattr(quant_manager, "get_operation_precision_metadata") else []
    by_cluster: dict[str, Any] = {}
    overall_sources: set[str] = set()

    for cluster_type, cluster_config in sorted(cluster_configs.items(), key=lambda kv: kv[0].name):
        cname = cluster_type.name
        replica_cfg = getattr(cluster_config, "replica_config", None)
        pred_cfg = getattr(cluster_config, "execution_time_predictor_config", None)
        device = str(getattr(replica_cfg, "device", "unknown"))
        sol_bound = normalize_sol_timing_bound(getattr(pred_cfg, "sol_timing_bound", "default"))
        ops = dict(sorted(cluster_op_sources.get(cname, {}).items()))
        cluster_sources = [TIMING_SOURCE_DUMMY] if not ops and getattr(pred_cfg, "enable_dummy_mode", False) else sorted(set(ops.values()))
        overall_sources.update(cluster_sources)
        kg_file = ""
        if replica_cfg is not None and pred_cfg is not None:
            mc = getattr(replica_cfg, "model_config", None)
            model_name = mc.get_name() if mc is not None and hasattr(mc, "get_name") else getattr(replica_cfg, "model_name", "")
            kg_file = resolve_training_file_paths(pred_cfg, device=device, model=model_name, network_device=getattr(replica_cfg, "network_device", "")).get("kernel_gap_input_file", "")
        by_cluster[cname] = {
            "device": device, "sol_timing_bound": sol_bound, "timing_sources": cluster_sources,
            "contains_estimated_sol": any(s in _ESTIMATED_SOL_SOURCES for s in cluster_sources),
            "operators": ops,
            "kernel_gap": (
                describe_kernel_gap_config(pred_cfg, replica_cfg, sys_arch=sys_arch, cluster_type=cluster_type, kernel_gap_input_file=kg_file)
                if pred_cfg is not None and replica_cfg is not None else {"enabled": False, "source": "disabled"}
            ),
        }

    operator_timing_sources: dict[str, Any] = {}
    for row in op_rows:
        op, ts = row["operation"], row.get("timing_source", TIMING_SOURCE_NOT_LOADED)
        per_cluster = {c: cops[op] for c, cops in sorted(cluster_op_sources.items()) if op in cops}
        if ts == TIMING_SOURCE_NOT_LOADED and not per_cluster:
            continue
        operator_timing_sources[op] = {"timing_source": ts, "precision": row["precision"], "data_source": row["data_source"], "by_cluster": per_cluster}
        if ts != TIMING_SOURCE_NOT_LOADED:
            overall_sources.add(ts)

    sorted_overall = sorted(overall_sources)
    return {
        "timing_source_summary": {
            "overall_timing_sources": sorted_overall,
            "contains_estimated_sol": any(s in _ESTIMATED_SOL_SOURCES for s in sorted_overall),
            "contains_dummy": TIMING_SOURCE_DUMMY in sorted_overall,
            "by_cluster": by_cluster,
        },
        "operator_timing_sources": operator_timing_sources,
    }
