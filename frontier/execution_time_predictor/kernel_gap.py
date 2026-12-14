"""Device idle time between the kernels of a kernel-only forward step.

A kernel-only operator table times each operator's kernels and nothing between
them. kernel_gap.csv (frontier.profiling.kernel_gap) holds, per execution mode
and attention TP size, the mean device idle time before a kernel; a step priced
from kernel-only tables pays it once per kernel it launches. Each kernel-only
operator table records the kernels an operator launches in
``time_stats.<op>.kernel_count``, and a kernel-count model trained beside the
operator's time model prices it.
"""

from __future__ import annotations

import math
import os
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, Sequence

import pandas as pd

from frontier.config import global_vars
from frontier.config.execution_time_predictor_config import validate_kernel_gap_us
from frontier.profiling.kernel_gap.schema import (
    EXECUTION_MODE_COLUMN,
    EXECUTION_MODES,
    KERNEL_GAP_US_COLUMN,
    TENSOR_PARALLEL_COLUMN,
)
from frontier.types import ClusterType, MeasurementType

KERNEL_COUNT_STAT = "kernel_count"


def resolve_pdaf_cuda_graph_capture_state(
    batch: Any,
    cluster_type: ClusterType | None,
) -> tuple[bool, bool, list[int], list[int]] | None:
    """Resolve ``(graph_enabled, capture_hit, original_tokens, padded_tokens)`` for a PD-AF batch."""
    afd_metadata = getattr(batch, "afd_stage_metadata", None) if batch is not None else None
    if afd_metadata is None or cluster_type not in (
        ClusterType.DECODE_ATTN,
        ClusterType.DECODE_FFN,
    ):
        return None
    represents_all_stages = bool(
        getattr(batch, "afd_stage_represents_all_stages", False)
    )
    stage_index = getattr(batch, "afd_stage_idx", None)
    if cluster_type == ClusterType.DECODE_ATTN:
        graph_enabled = bool(afd_metadata.attention_use_cuda_graph)
        configured_sizes = afd_metadata.attention_cudagraph_capture_sizes
        if represents_all_stages:
            original_tokens = list(afd_metadata.original_stage_token_lens or [])
            padded_tokens = list(afd_metadata.padded_stage_token_lens or [])
        elif stage_index is not None:
            original_tokens = [
                int(afd_metadata.original_stage_token_lens[stage_index])
            ]
            padded_tokens = [
                int(afd_metadata.padded_stage_token_lens[stage_index])
            ]
        else:
            original_tokens = [int(afd_metadata.original_total_tokens)]
            padded_tokens = [int(afd_metadata.padded_total_tokens)]
    else:
        graph_enabled = bool(afd_metadata.ffn_use_cuda_graph)
        configured_sizes = afd_metadata.ffn_cudagraph_capture_sizes
        if represents_all_stages:
            original_tokens = [int(afd_metadata.padded_total_tokens)]
            padded_tokens = [int(afd_metadata.ffn_compute_total_tokens)]
        elif stage_index is not None:
            original_tokens = [
                int(afd_metadata.padded_stage_token_lens[stage_index])
            ]
            padded_tokens = [
                int(afd_metadata.ffn_compute_stage_token_lens[stage_index])
            ]
        else:
            original_tokens = [int(afd_metadata.padded_total_tokens)]
            padded_tokens = [int(afd_metadata.ffn_compute_total_tokens)]
    if not graph_enabled:
        return (False, False, original_tokens, padded_tokens)
    configured_size_set = {int(size) for size in (configured_sizes or ())}
    capture_hit = (
        bool(original_tokens)
        and len(original_tokens) == len(padded_tokens)
        and bool(configured_size_set)
        and all(
            original >= 0 and padded >= original and padded in configured_size_set
            for original, padded in zip(original_tokens, padded_tokens)
        )
    )
    return (True, capture_hit, original_tokens, padded_tokens)


def kernel_gap_tensor_parallel_size(replica_config: Any, cluster_type: ClusterType | None = None) -> int:
    if cluster_type == ClusterType.DECODE_FFN or getattr(replica_config, "cluster_prefix", None) == "decode_ffn":
        return int(getattr(replica_config, "moe_tensor_parallel_size", getattr(replica_config, "attn_tensor_parallel_size", 1)))
    return int(getattr(replica_config, "attn_tensor_parallel_size", 1))


def kernel_count_column(target_column: str) -> str | None:
    """The kernel-count column paired with a time_stats.<op>.* or roofline.<op>.* target."""
    parts = target_column.split(".")
    if len(parts) != 3 or not parts[1]:
        return None
    if parts[0] == "time_stats" and parts[2] != KERNEL_COUNT_STAT:
        return f"time_stats.{parts[1]}.{KERNEL_COUNT_STAT}"
    if parts[0] == "roofline":
        return f"time_stats.{parts[1]}.{KERNEL_COUNT_STAT}"
    return None


def read_kernel_gap_ms(path: str, tensor_parallel_size: int) -> dict[str, float]:
    """Mean device gap before a kernel, in milliseconds, by execution mode, at one attention TP size."""
    table = pd.read_csv(path)
    if TENSOR_PARALLEL_COLUMN not in table.columns:
        raise ValueError(f"{path} has no {TENSOR_PARALLEL_COLUMN} column, the TP size each row was measured at")
    table = table[table[TENSOR_PARALLEL_COLUMN] == tensor_parallel_size]
    gaps_ms = {}
    for mode in EXECUTION_MODES:
        gaps_us = table.loc[table[EXECUTION_MODE_COLUMN] == mode, KERNEL_GAP_US_COLUMN]
        if len(gaps_us) != 1 or not math.isfinite(gaps_us.iloc[0]) or gaps_us.iloc[0] < 0:
            raise ValueError(
                f"{path} needs one finite, non-negative {KERNEL_GAP_US_COLUMN} row for "
                f"{EXECUTION_MODE_COLUMN}={mode} and {TENSOR_PARALLEL_COLUMN}={tensor_parallel_size}"
            )
        gaps_ms[mode] = float(gaps_us.iloc[0]) * 1e-3
    return gaps_ms


def _check_kernel_gap_supported(
    replica_config: Any, *, source_description: str,
) -> None:
    """Reject architectures whose layers run outside per-layer kernel counting."""
    if replica_config.model_config.get_num_gdn_layers() > 0:
        unsupported = "GDN layers"
    elif replica_config.speculative_decoding_config.enabled:
        unsupported = "speculative decoding"
    else:
        return
    raise ValueError(
        f"{source_description} prices the gap before every kernel of a kernel-only step, "
        f"which {unsupported} does not support; remove the file or unset kernel_gap_us to price steps without it."
    )


def load_kernel_gap_ms(
    config: Any,
    kernel_gap_input_file: str,
    replica_config: Any,
    *,
    sys_arch: str,
    cluster_type: ClusterType | None = None,
) -> dict[str, float] | None:
    """The kernel gap that prices kernel-only steps, or None when inactive."""
    if config.enable_dummy_mode:
        return None
    # PD-AF PREFILL runs event tables only, never kernel-only steps.
    if sys_arch == "pd-af-disaggregation" and cluster_type == ClusterType.PREFILL:
        return None
    override_us = getattr(config, "kernel_gap_us", None)
    if override_us is not None:
        gap_us = validate_kernel_gap_us(override_us)
        _check_kernel_gap_supported(replica_config, source_description=f"kernel_gap_us={gap_us}")
        return {mode: gap_us * 1e-3 for mode in EXECUTION_MODES}
    if not kernel_gap_input_file or not os.path.exists(kernel_gap_input_file):
        return None
    _check_kernel_gap_supported(replica_config, source_description=kernel_gap_input_file)
    return read_kernel_gap_ms(kernel_gap_input_file, kernel_gap_tensor_parallel_size(replica_config, cluster_type=cluster_type))


def describe_kernel_gap_config(
    config: Any,
    replica_config: Any,
    *,
    sys_arch: str,
    cluster_type: ClusterType | None = None,
    kernel_gap_input_file: str = "",
) -> dict[str, Any]:
    """Summarize the active kernel-gap config for one cluster (for system_metrics.json)."""
    tp_size = kernel_gap_tensor_parallel_size(replica_config, cluster_type=cluster_type)
    pdaf_mode = (
        ("cuda_graph" if global_vars.get_use_cuda_graph() else "eager")
        if sys_arch == "pd-af-disaggregation"
        and cluster_type in (ClusterType.DECODE_ATTN, ClusterType.DECODE_FFN)
        else None
    )
    summary: dict[str, Any] = {
        "enabled": False,
        "source": "disabled",
        "eager_us": None,
        "cuda_graph_us": None,
        "tensor_parallel_size": tp_size,
        "input_file": None,
        "active_execution_mode": None,
    }
    if getattr(config, "enable_dummy_mode", False):
        return {**summary, "source": "dummy_ignored"}
    if sys_arch == "pd-af-disaggregation" and cluster_type == ClusterType.PREFILL:
        return summary
    override_us = getattr(config, "kernel_gap_us", None)
    if override_us is not None:
        gap_us = validate_kernel_gap_us(override_us)
        return {
            **summary,
            "enabled": True,
            "source": "override_us",
            "eager_us": gap_us,
            "cuda_graph_us": gap_us,
            "active_execution_mode": pdaf_mode,
        }
    if kernel_gap_input_file and os.path.exists(kernel_gap_input_file):
        gaps_ms = read_kernel_gap_ms(kernel_gap_input_file, tp_size)
        return {
            **summary,
            "enabled": True,
            "source": "csv",
            "eager_us": gaps_ms["eager"] * 1e3,
            "cuda_graph_us": gaps_ms["cuda_graph"] * 1e3,
            "input_file": kernel_gap_input_file,
            "active_execution_mode": pdaf_mode,
        }
    return summary


@dataclass
class LayerKernelCounts:
    """Kernels one layer launches: its attention operators' in total, the others' by operator."""

    attention: float = 0.0
    operators: dict[str, float] = field(default_factory=dict)


class KernelCountTraining:
    """Trains each kernel-only operator time model with a model of the kernels it launches."""

    _kernel_gap_ms: dict[str, float] | None = None
    _kernel_gap_input_file: str = ""

    def _paired_with_kernel_count_model(
        self,
        model: Any,
        model_name: str,
        rows: pd.DataFrame,
        feature_columns: Sequence[str],
        target_column: str,
        train: Callable[[str, pd.DataFrame, list[str], str], Any],
    ) -> Any:
        """Attach the kernel-count model trained on the rows that trained ``model``.

        The count model is attached after ``model`` is cached, so cached time
        models stay the same with and without kernel_gap.csv.
        """
        count_column = kernel_count_column(target_column)
        if (
            self._kernel_gap_ms is None
            or self._active_measurement_type is not MeasurementType.KERNEL_ONLY
            or count_column is None
        ):
            return model
        measured = rows.dropna(subset=[*feature_columns, target_column])
        if count_column not in measured or measured[count_column].isna().any():
            source_desc = (
                getattr(self, "_kernel_gap_source_desc", None)
                or self._kernel_gap_input_file
                or "kernel_gap_us override"
            )
            raise ValueError(
                f"{source_desc} prices the gap before every kernel of a "
                f"kernel-only step, so every kernel-only row that trains {model_name} needs "
                f"{count_column}."
            )
        count_model = train(f"{model_name}_kernel_count", measured, list(feature_columns), count_column)
        count_model._frontier_operator_name = count_column.split(".")[1]
        model._frontier_kernel_count_model = count_model
        return model


class KernelGapPricing:
    """Adds the device gap before each kernel to the layers of kernel-only steps."""

    _kernel_count_scopes: tuple[LayerKernelCounts, ...] = ()

    @contextmanager
    def _counting_kernels(self) -> Iterator[LayerKernelCounts]:
        counts = LayerKernelCounts()
        self._kernel_count_scopes = (*self._kernel_count_scopes, counts)
        try:
            yield counts
        finally:
            self._kernel_count_scopes = self._kernel_count_scopes[:-1]

    @contextmanager
    def _counting_launch(self) -> Iterator[None]:
        """Add the kernels of one more launch of the operators looked up in this block.

        Unlike a repeated lookup, such as one KV extract per request, each
        launch runs its kernels again.
        """
        with self._counting_kernels() as launch:
            yield
        if self._kernel_count_scopes:
            operators = self._kernel_count_scopes[-1].operators
            for name, count in launch.operators.items():
                operators[name] = operators.get(name, 0.0) + count

    def _record_kernel_count(
        self,
        model_name: str,
        model: Any,
        feature_key: tuple[float, ...],
        feature_names: Sequence[str],
    ) -> None:
        """Record the kernels of the operator that ``model`` prices at ``feature_key``.

        An operator looked up twice in one layer launches its kernels once, so
        a later lookup replaces the earlier count.
        """
        count_model = getattr(model, "_frontier_kernel_count_model", None)
        if not self._kernel_count_scopes or count_model is None:
            return
        count = count_model._frontier_exact_lookup.get(feature_key)
        if count is None:
            family_name = self._measurement_family_name(self._active_measurement_type)
            predicted = self._runtime_cache[family_name][f"{model_name}_kernel_count"]
            if feature_key not in predicted:
                features = pd.DataFrame([feature_key], columns=list(feature_names))
                predicted[feature_key] = float(count_model.predict(features)[0])
            count = predicted[feature_key]
        self._kernel_count_scopes[-1].operators[count_model._frontier_operator_name] = float(count)

    def _record_attention_kernels(self, kernel_count: float) -> None:
        if self._kernel_count_scopes:
            self._kernel_count_scopes[-1].attention = kernel_count

    def _remap_recorded_kernel_count(
        self,
        source_op: str,
        target_ops: Sequence[str],
        *,
        scale: float = 1.0,
    ) -> None:
        """Move a recorded compute kernel count (e.g. ``add``) onto concrete residual op(s)."""
        if not self._kernel_count_scopes:
            return
        operators = self._kernel_count_scopes[-1].operators
        count = operators.pop(source_op, None)
        if count is None:
            return
        for target_op in target_ops:
            operators[target_op] = operators.get(target_op, 0.0) + count * scale

    def _kernel_gap_execution_mode(
        self,
        batch: Any = None,
        cluster_type: ClusterType | None = None,
    ) -> str:
        """Select eager vs cuda_graph kernel-gap mode for the active kernel-only step."""
        if global_vars.get_sys_arch() == "pd-af-disaggregation":
            if not global_vars.get_use_cuda_graph():
                return "eager"
            afd_batch = batch
            if (
                afd_batch is not None
                and getattr(afd_batch, "afd_stage_metadata", None) is None
                and hasattr(self, "_forward_step_batch")
            ):
                afd_batch = self._forward_step_batch(afd_batch)
            role = (
                cluster_type
                if isinstance(cluster_type, ClusterType)
                else getattr(self, "_cluster_type", None)
            )
            state = resolve_pdaf_cuda_graph_capture_state(afd_batch, role)
            if state is not None:
                graph_enabled, capture_hit, _, _ = state
                return "cuda_graph" if (graph_enabled and capture_hit) else "eager"
            return "cuda_graph"
        # An eager step's device stream runs eager launches; a graph step replays a CUDA graph.
        return (
            "eager"
            if self._is_event_measurement_type(self._step_measurement_type)
            else "cuda_graph"
        )

    def _predict_layer_with_kernel_gap(self, predict_layer: Callable[..., Any], *args, **kwargs) -> Any:
        """Predict one layer; on a kernel-only step, add the gap before each of its kernels."""
        if self._kernel_gap_ms is None:
            return predict_layer(*args, **kwargs)
        with self._counting_kernels() as counts:
            layer = predict_layer(*args, **kwargs)
        if self._active_measurement_type is MeasurementType.KERNEL_ONLY:
            batch = kwargs.get("batch", args[0] if args else None)
            cluster_type = kwargs.get(
                "cluster_type",
                args[2] if len(args) > 2 else getattr(self, "_cluster_type", None),
            )
            execution_mode = self._kernel_gap_execution_mode(
                batch=batch,
                cluster_type=cluster_type,
            )
            layer.add_kernel_gap(self._kernel_gap_ms[execution_mode], counts.attention, counts.operators)
        return layer
