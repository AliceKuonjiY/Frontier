"""Resolve cluster-local replica scheduler configuration."""

from __future__ import annotations

from collections.abc import Mapping
import copy
from dataclasses import fields, is_dataclass, replace
from typing import Any

from frontier.config import BaseReplicaSchedulerConfig, VllmV1SchedulerConfig
from frontier.types import ClusterType, ReplicaSchedulerType


_CLUSTER_PREFIX = {
    ClusterType.PREFILL: "prefill",
    ClusterType.DECODE: "decode",
    ClusterType.DECODE_ATTN: "decode_attn",
    ClusterType.DECODE_FFN: "decode_ffn",
}

_SCHEDULER_TYPES = {
    "vllm": ReplicaSchedulerType.VLLM,
    "vllm_v1": ReplicaSchedulerType.VLLM_V1,
    "sj2q_fastserve_lite": ReplicaSchedulerType.SJ2Q_FASTSERVE_LITE,
    "sj2q_penalty_only": ReplicaSchedulerType.SJ2Q_PENALTY_ONLY,
    "sj2q_bounded_carryover": ReplicaSchedulerType.SJ2Q_BOUNDED_CARRYOVER,
    "sglang": ReplicaSchedulerType.SGLANG,
    "orca": ReplicaSchedulerType.ORCA,
    "sarathi": ReplicaSchedulerType.SARATHI,
    "lightllm": ReplicaSchedulerType.LIGHTLLM,
    "faster_transformer": ReplicaSchedulerType.FASTER_TRANSFORMER,
}

_OVERRIDE_FIELDS = (
    "batch_size_cap",
    "max_tokens_in_batch",
    "enable_chunked_prefill",
    "long_prefill_token_threshold",
    "num_blocks",
    "block_size",
    "watermark_blocks_fraction",
)


_SUMMARY_FIELDS: tuple[tuple[str, Any], ...] = (
    ("max_tokens_in_batch", int),
    ("batch_size_cap", int),
    ("enable_chunked_prefill", bool),
    ("long_prefill_token_threshold", int),
    ("chunk_size", int),
    ("block_size", int),
    ("num_blocks", int),
    ("num_blocks_mode", str),
    ("watermark_blocks_fraction", float),
    ("scheduling_policy", str),
    ("enable_preemption", bool),
    ("enable_prefix_caching", bool),
    ("max_model_len", int),
    ("max_waiting_iters", int),
)


def summarize_effective_replica_scheduler_config(
    scheduler_config: Any, cluster_type: ClusterType | None = None
) -> dict[str, Any]:
    """Return a JSON-serializable summary of a resolved replica scheduler config."""
    summary: dict[str, Any] = {}
    if cluster_type is not None:
        summary["cluster_type"] = cluster_type.name
    summary["type"] = (
        str(scheduler_config.get_type())
        if callable(getattr(scheduler_config, "get_type", None))
        else type(scheduler_config).__name__
    )
    for name, caster in _SUMMARY_FIELDS:
        if hasattr(scheduler_config, name):
            val = getattr(scheduler_config, name)
            summary[name] = None if val is None else caster(val)
    return summary


def format_effective_replica_scheduler_config_log(
    cluster_type: ClusterType, scheduler_config: Any
) -> str:
    """Format a single-line startup log for one cluster's effective scheduler."""
    summary = summarize_effective_replica_scheduler_config(scheduler_config, cluster_type)
    return "[EFFECTIVE_REPLICA_SCHEDULER_CONFIG] " + ", ".join(
        f"{k}={v}" for k, v in summary.items()
    )


def build_effective_replica_scheduler_configs_metrics(
    cluster_configs: Mapping[ClusterType, Any],
    *,
    resolved_configs: Mapping[ClusterType, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """Summarize effective replica scheduler configs for active clusters."""
    out: dict[str, dict[str, Any]] = {}
    for cluster_type, cluster_config in cluster_configs.items():
        resolved = resolved_configs.get(cluster_type) if resolved_configs else None
        if resolved is None:
            base = getattr(cluster_config, "replica_scheduler_config", None)
            if base is None:
                continue
            resolved = (
                resolve_replica_scheduler_config(cluster_config, cluster_type)
                if is_dataclass(base)
                else base
            )
        out[cluster_type.name] = summarize_effective_replica_scheduler_config(
            resolved, cluster_type
        )
    return out


def resolve_replica_scheduler_config(config: Any, cluster_type: ClusterType) -> Any:
    """Return a copied scheduler config with cluster-local overrides applied.

    The role config is rebuilt with ``dataclasses.replace`` so that its
    ``__post_init__`` checks the values the role actually runs with.
    """

    base_config = config.replica_scheduler_config
    prefix = _CLUSTER_PREFIX.get(cluster_type)
    if prefix is None:
        return copy.deepcopy(base_config)

    type_field = f"{prefix}_replica_scheduler_config_type"
    override_type_name = (
        getattr(config, type_field, None)
        if hasattr(config, type_field)
        else None
    )
    role_values = {}
    if override_type_name is None:
        cluster_config = copy.deepcopy(base_config)
    else:
        try:
            override_type = _SCHEDULER_TYPES[override_type_name.lower()]
        except KeyError as exc:
            raise ValueError(
                f"Invalid scheduler type '{override_type_name}' for {cluster_type.name}. "
                f"Valid options: {list(_SCHEDULER_TYPES)}"
            ) from exc
        cluster_config = BaseReplicaSchedulerConfig.create_from_type(override_type)
        if not is_dataclass(base_config) or not is_dataclass(cluster_config):
            raise TypeError(
                "Replica scheduler configs must be dataclasses for field-copy behavior"
            )
        base_names = {field.name for field in fields(base_config)}
        cluster_names = {field.name for field in fields(cluster_config)}
        for field_name in sorted(base_names & cluster_names):
            role_values[field_name] = getattr(base_config, field_name)

    for field_name in _OVERRIDE_FIELDS:
        config_name = f"{prefix}_replica_scheduler_config_{field_name}"
        if hasattr(config, config_name):
            value = getattr(config, config_name)
            if value is not None and hasattr(cluster_config, field_name):
                role_values[field_name] = value
    cluster_config = replace(cluster_config, **role_values)
    if cluster_type == ClusterType.PREFILL and isinstance(
        cluster_config, VllmV1SchedulerConfig
    ):
        cluster_config.validate_final_prefill_reserve()
    return cluster_config
