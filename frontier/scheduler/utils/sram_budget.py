"""Device SRAM/memory budget accounting and profiling CSV contract loading.

Units follow Frontier's binary memory convention: nominal capacity in GiB
(1024^3 bytes), usable capacity and planning overhead in MiB (1024^2 bytes).
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
import json
import math
import os
from typing import Any, Optional

from frontier.config.device_sku_config import BINARY_MIB_BYTES
from frontier.execution_time_predictor.measurement_input_paths import (
    resolve_measurement_input_paths,
)
from frontier.types import ClusterType, MeasurementType

_FLOAT_COLS = ("rank_fp8_weight_mb", "sram_headroom_mb")
_BOOL_COLS = ("sram_fit_170mb", "sram_fit_with_10mb_overhead", "weight_streaming_required")
SRAM_PROFILE_COLUMNS = _FLOAT_COLS + _BOOL_COLS
_PRECISION_MIN_BYTES = {
    "FP4": 0.5,
    "INT4": 0.5,
    "FP8": 1.0,
    "INT8": 1.0,
    "FP16": 2.0,
    "BF16": 2.0,
    "FP32": 4.0,
}


def _pct(numerator: int, denominator: int) -> float:
    return (float(numerator) / float(denominator)) * 100.0 if denominator > 0 else 0.0


def _mib(num_bytes: int) -> float:
    return float(num_bytes) / float(BINARY_MIB_BYTES)


def _parse_bool(raw: Optional[str], col: str, path: str) -> Optional[bool]:
    text = (raw or "").strip().lower()
    if not text:
        return None
    if text in {"true", "1"}:
        return True
    if text in {"false", "0"}:
        return False
    raise ValueError(f"Invalid boolean {raw!r} in {col!r} of {path}")


def _parse_float(raw: Optional[str], col: str, path: str) -> Optional[float]:
    text = (raw or "").strip()
    if not text:
        return None
    val = float(text)
    if not math.isfinite(val):
        raise ValueError(f"Non-finite number {raw!r} in {col!r} of {path}")
    return val


@dataclass(frozen=True)
class SRAMProfileContract:
    """Optional SRAM metadata parsed from linear_op profiling CSV."""

    rank_fp8_weight_mb: Optional[float] = None
    sram_headroom_mb: Optional[float] = None
    sram_fit_170mb: Optional[bool] = None
    sram_fit_with_10mb_overhead: Optional[bool] = None
    weight_streaming_required: Optional[bool] = None
    profiling_precision: Optional[str] = None

    @property
    def rejects_all_resident(self) -> bool:
        return (
            self.sram_fit_with_10mb_overhead is False
            or self.weight_streaming_required is True
        )

    def rejects_all_resident_for_weight_bytes(
        self, mlp_weight_bytes_per_element: float
    ) -> bool:
        if not self.rejects_all_resident:
            return False
        precision_key = (self.profiling_precision or "FP8").strip().upper()
        min_bytes = _PRECISION_MIN_BYTES.get(precision_key, 1.0)
        return float(mlp_weight_bytes_per_element) >= min_bytes

    def to_metrics_dict(self) -> dict[str, Any]:
        return {
            "rank_fp8_weight_mb": self.rank_fp8_weight_mb,
            "sram_headroom_mb": self.sram_headroom_mb,
            "sram_fit_170mb": self.sram_fit_170mb,
            "sram_fit_with_10mb_overhead": self.sram_fit_with_10mb_overhead,
            "weight_streaming_required": self.weight_streaming_required,
        }


def _effective_mlp_precision_label(model_cfg: Any) -> Optional[str]:
    if model_cfg is None:
        return None
    quant = getattr(model_cfg, "quantization_config", None)
    quant_method = getattr(quant, "quant_method", None) if quant is not None else None
    if quant_method:
        raw_quantized_ops = getattr(quant, "quantized_operations", None)
        quantized_ops = (
            {
                "attn_pre_proj",
                "attn_post_proj",
                "mlp_up_proj",
                "mlp_down_proj",
                "moe_grouped_gemm",
            }
            if raw_quantized_ops is None
            else set(raw_quantized_ops)
        )
        if "mlp_up_proj" in quantized_ops:
            return str(quant_method).strip().upper()
    default_prec = (
        model_cfg.get_default_precision()
        if hasattr(model_cfg, "get_default_precision")
        else None
    )
    if default_prec is not None:
        return str(getattr(default_prec, "name", default_prec)).strip().upper()
    return None


def _row_mlp_precision(
    row: dict[str, Any], has_op_precision_col: bool, has_precision_col: bool
) -> str:
    if has_op_precision_col:
        raw_by_op = (row.get("profiling_precision_by_op") or "").strip()
        if raw_by_op:
            try:
                parsed = json.loads(raw_by_op)
            except ValueError:
                parsed = None
            if isinstance(parsed, dict):
                op_prec = parsed.get("mlp_up_proj") or parsed.get("mlp_down_proj")
                if isinstance(op_prec, str) and op_prec.strip():
                    return op_prec.strip().upper()
    if has_precision_col:
        return (row.get("profiling_precision") or "").strip().upper()
    return ""


def load_sram_profile_contract(
    file_path: str,
    tensor_parallel_size: int,
    profiling_precision: Optional[str] = None,
) -> Optional[SRAMProfileContract]:
    """Load optional SRAM columns for one TP slice; fail fast on conflicting rows."""
    if not file_path or not os.path.isfile(file_path):
        return None

    target_tp = int(tensor_parallel_size)
    target_precision = (
        profiling_precision.strip().upper() if profiling_precision else None
    )
    with open(file_path, encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = set(reader.fieldnames or ())
        if "num_tensor_parallel_workers" not in fields or not any(
            col in fields for col in SRAM_PROFILE_COLUMNS
        ):
            return None

        has_precision_col = "profiling_precision" in fields
        has_op_precision_col = "profiling_precision_by_op" in fields
        tp_rows: list[tuple[str, dict[str, Any]]] = []
        for row in reader:
            raw_tp = (row.get("num_tensor_parallel_workers") or "").strip()
            if not raw_tp or int(float(raw_tp)) != target_tp:
                continue
            tp_rows.append(
                (_row_mlp_precision(row, has_op_precision_col, has_precision_col), row)
            )

    if not tp_rows:
        return None

    if target_precision:
        exact_rows = [
            item for item in tp_rows if not item[0] or item[0] == target_precision
        ]
        selected_rows = exact_rows if exact_rows else tp_rows
    else:
        selected_rows = tp_rows

    observed: dict[str, set[Any]] = {col: set() for col in SRAM_PROFILE_COLUMNS}
    observed_precisions: set[str] = set()
    for row_precision, row in selected_rows:
        if row_precision:
            observed_precisions.add(row_precision)
        for col in _FLOAT_COLS:
            if col in fields:
                observed[col].add(_parse_float(row.get(col), col, file_path))
        for col in _BOOL_COLS:
            if col in fields:
                observed[col].add(_parse_bool(row.get(col), col, file_path))

    resolved: dict[str, Any] = {}
    for col in SRAM_PROFILE_COLUMNS:
        vals = {v for v in observed[col] if v is not None}
        if len(vals) > 1:
            raise ValueError(
                f"Conflicting values for {col!r} at TP={target_tp} in {file_path}: {sorted(vals)}"
            )
        resolved[col] = next(iter(vals)) if vals else None
    resolved["profiling_precision"] = (
        next(iter(observed_precisions)) if len(observed_precisions) == 1 else None
    )
    return SRAMProfileContract(**resolved)


def resolve_sram_profile_contract_for_cluster(
    predictor_config: Any,
    replica_config: Any,
    cluster_type: Optional[ClusterType],
) -> Optional[SRAMProfileContract]:
    if (
        cluster_type != ClusterType.DECODE_FFN
        or predictor_config is None
        or replica_config is None
        or getattr(predictor_config, "enable_dummy_mode", False)
    ):
        return None
    model_cfg = getattr(replica_config, "model_config", None)
    model_name = (
        model_cfg.get_name()
        if model_cfg is not None and hasattr(model_cfg, "get_name")
        else str(getattr(replica_config, "model_name", ""))
    )
    paths = resolve_measurement_input_paths(
        predictor_config,
        MeasurementType.KERNEL_ONLY,
        device=str(getattr(replica_config, "device", "")),
        model=model_name,
        network_device=str(getattr(replica_config, "network_device", "")),
    )
    return load_sram_profile_contract(
        paths.compute,
        int(getattr(replica_config, "moe_tensor_parallel_size", 1) or 1),
        profiling_precision=_effective_mlp_precision_label(model_cfg),
    )


@dataclass(frozen=True)
class DeviceMemoryBudget:
    """Exact per-device memory budget shared by planner, scheduler logs, and metrics."""

    nominal_memory_bytes: int
    usable_memory_bytes: int
    effective_utilization: float
    requested_memory_bytes: int
    resident_weight_bytes: int
    staging_buffer_bytes: int
    planning_overhead_bytes: int
    non_kv_cache_overhead_bytes: int
    streamed_ffn_layers: int = 0
    staging_buffer_count: int = 0

    @property
    def resident_plus_buffer_bytes(self) -> int:
        return self.resident_weight_bytes + self.staging_buffer_bytes

    @property
    def total_overhead_bytes(self) -> int:
        return self.planning_overhead_bytes + self.non_kv_cache_overhead_bytes

    @property
    def reserved_with_overhead_bytes(self) -> int:
        return self.resident_plus_buffer_bytes + self.total_overhead_bytes

    @property
    def usable_headroom_bytes(self) -> int:
        return self.usable_memory_bytes - self.reserved_with_overhead_bytes

    @property
    def available_memory_bytes(self) -> int:
        return self.requested_memory_bytes - self.reserved_with_overhead_bytes

    @property
    def fits_usable_budget(self) -> bool:
        return self.usable_headroom_bytes > 0

    @property
    def fits_requested_budget(self) -> bool:
        return self.available_memory_bytes > 0

    @property
    def resident_plus_buffer_of_nominal_percent(self) -> float:
        return _pct(self.resident_plus_buffer_bytes, self.nominal_memory_bytes)

    @property
    def resident_plus_buffer_of_usable_percent(self) -> float:
        return _pct(self.resident_plus_buffer_bytes, self.usable_memory_bytes)


def format_decode_ffn_budget_log(
    budget: DeviceMemoryBudget,
    sram_contract: Optional[SRAMProfileContract] = None,
    activation_budget: Optional[Any] = None,
) -> str:
    cap = max(0, activation_budget.remaining_for_tokens_bytes if activation_budget is not None else budget.available_memory_bytes)
    msg = (
        f"[ACTIVATION_MEMORY_CAPACITY] "
        f"nominal={budget.nominal_memory_bytes}B ({_mib(budget.nominal_memory_bytes):.2f} MiB), "
        f"usable={budget.usable_memory_bytes}B ({_mib(budget.usable_memory_bytes):.2f} MiB), "
        f"requested={budget.requested_memory_bytes}B ({_mib(budget.requested_memory_bytes):.2f} MiB), "
        f"resident={budget.resident_weight_bytes}B ({_mib(budget.resident_weight_bytes):.2f} MiB), "
        f"staging_buffer={budget.staging_buffer_bytes}B ({_mib(budget.staging_buffer_bytes):.2f} MiB, buffers={budget.staging_buffer_count}), "
        f"resident_plus_buffer={budget.resident_plus_buffer_bytes}B ({_mib(budget.resident_plus_buffer_bytes):.2f} MiB), "
        f"planning_overhead={budget.planning_overhead_bytes}B ({_mib(budget.planning_overhead_bytes):.2f} MiB), "
        f"reserved_with_overhead={budget.reserved_with_overhead_bytes}B ({_mib(budget.reserved_with_overhead_bytes):.2f} MiB), "
        f"activation_capacity={cap}B ({_mib(cap):.2f} MiB), "
        f"streamed_ffn_layers={budget.streamed_ffn_layers}"
    )
    if activation_budget is not None:
        msg += (
            f", activation_bytes_per_token={activation_budget.activation_bytes_per_token}B"
            f", workspace_bytes={activation_budget.workspace_bytes}B"
            f", max_batch_tokens_from_sram={activation_budget.max_batch_tokens_from_sram}"
            f", activation_source={activation_budget.source}"
        )
    if sram_contract is not None:
        msg += (
            f", csv_sram_fit_with_10mb_overhead={sram_contract.sram_fit_with_10mb_overhead}"
            f", csv_weight_streaming_required={sram_contract.weight_streaming_required}"
        )
    return msg


def build_memory_budget_metrics(budget: DeviceMemoryBudget) -> dict[str, Any]:
    return {
        "nominal_memory_bytes": int(budget.nominal_memory_bytes),
        "nominal_memory_mib": _mib(budget.nominal_memory_bytes),
        "usable_memory_bytes": int(budget.usable_memory_bytes),
        "usable_memory_mib": _mib(budget.usable_memory_bytes),
        "effective_utilization": float(budget.effective_utilization),
        "requested_memory_bytes": int(budget.requested_memory_bytes),
        "requested_memory_mib": _mib(budget.requested_memory_bytes),
        "planning_overhead_bytes": int(budget.planning_overhead_bytes),
        "planning_overhead_mib": _mib(budget.planning_overhead_bytes),
        "non_kv_cache_overhead_bytes": int(budget.non_kv_cache_overhead_bytes),
        "streamed_ffn_layers": int(budget.streamed_ffn_layers),
        "staging_buffer_count": int(budget.staging_buffer_count),
        "resident_weight_bytes": int(budget.resident_weight_bytes),
        "staging_buffer_bytes": int(budget.staging_buffer_bytes),
        "resident_plus_buffer_bytes": int(budget.resident_plus_buffer_bytes),
        "reserved_with_overhead_bytes": int(budget.reserved_with_overhead_bytes),
        "usable_headroom_bytes": int(budget.usable_headroom_bytes),
        "requested_headroom_bytes": int(budget.available_memory_bytes),
        "fits_usable_budget": bool(budget.fits_usable_budget),
        "fits_requested_budget": bool(budget.fits_requested_budget),
        "utilization_percent": {
            "resident_of_nominal": _pct(budget.resident_weight_bytes, budget.nominal_memory_bytes),
            "resident_plus_buffer_of_nominal": budget.resident_plus_buffer_of_nominal_percent,
            "resident_of_usable": _pct(budget.resident_weight_bytes, budget.usable_memory_bytes),
            "resident_plus_buffer_of_usable": budget.resident_plus_buffer_of_usable_percent,
            "reserved_with_overhead_of_nominal": _pct(budget.reserved_with_overhead_bytes, budget.nominal_memory_bytes),
            "reserved_with_overhead_of_usable": _pct(budget.reserved_with_overhead_bytes, budget.usable_memory_bytes),
        },
    }


def validate_ffn_budget_bytes_override(value: object, field_name: str, *, allow_zero: bool) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or (value < 0 if allow_zero else value <= 0):
        raise ValueError(f"{field_name} must be an integer {'>=' if allow_zero else '>'} 0, got={value!r}")
    return int(value)


@dataclass(frozen=True)
class FFNActivationBudget:
    activation_bytes_per_token: int
    workspace_bytes: int
    available_memory_bytes: int
    remaining_for_tokens_bytes: int
    max_batch_tokens_from_sram: int
    fits_workspace: bool
    source: str
    activation_dtype_bytes: int
    tensor_breakdown_bytes_per_token: dict[str, int]

    def to_metrics_dict(self) -> dict[str, Any]:
        return {
            "activation_bytes_per_token": int(self.activation_bytes_per_token),
            "workspace_bytes": int(self.workspace_bytes),
            "available_memory_bytes": int(self.available_memory_bytes),
            "remaining_for_tokens_bytes": int(self.remaining_for_tokens_bytes),
            "max_batch_tokens_from_sram": int(self.max_batch_tokens_from_sram),
            "fits_workspace": bool(self.fits_workspace),
            "fits_single_token": bool(self.max_batch_tokens_from_sram >= 1),
            "source": self.source,
            "activation_dtype_bytes": int(self.activation_dtype_bytes),
            "tensor_breakdown_bytes_per_token": dict(self.tensor_breakdown_bytes_per_token),
        }


def estimate_ffn_activation_budget(replica_config: Any, available_memory_bytes: int) -> FFNActivationBudget:
    """Derive peak per-token FFN live activations + workspace from model_config."""
    mc = replica_config.model_config
    emb, gated, is_moe = int(getattr(mc, "embedding_dim", 0)), bool(getattr(mc, "use_gated_mlp", False)), bool(getattr(mc, "is_moe", False))
    ffn_tp = max(1, int(getattr(replica_config, "moe_tensor_parallel_size", 1) or 1))
    ep = max(1, int(getattr(replica_config, "moe_expert_parallel_size", 1) or 1))
    prec = mc.get_default_precision() if hasattr(mc, "get_default_precision") else None
    b_act = max(1, int(math.ceil(float(getattr(prec, "bytes_per_element", 2.0) or 2.0))))
    gate_up = 2 if gated else 1

    bd: dict[str, int] = {"input_hidden": emb * b_act, "output_hidden": emb * b_act, "tp_allreduce_buffer": emb * b_act if ffn_tp > 1 else 0}
    if not is_moe:
        dim = int(getattr(mc, "dense_mlp_hidden_dim", None) or getattr(mc, "mlp_hidden_dim", 0) or 0)
        local_dim = math.ceil(dim / ffn_tp) if dim > 0 else 0
        bd["gate_up_intermediate"], bd["act_output"] = gate_up * local_dim * b_act, local_dim * b_act
    else:
        dim = int(getattr(mc, "routed_mlp_hidden_dim", None) or getattr(mc, "mlp_hidden_dim", 0) or 0)
        topk = max(1, int(getattr(replica_config, "router_topk", 0) or getattr(mc, "num_experts_per_tok", 1) or 1))
        slots, local_dim = max(1, math.ceil(topk / ep)), (math.ceil(dim / ffn_tp) if dim > 0 else 0)
        bd["ep_dispatch_buffer"] = emb * b_act if ep > 1 else 0
        bd["gate_up_intermediate"], bd["act_output"] = slots * gate_up * local_dim * b_act, slots * local_dim * b_act
        share_dim = int(getattr(mc, "share_expert_dim", 0) or 0)
        if share_dim > 0:
            try:
                from frontier.config.parallel_semantics import (
                    resolve_shared_expert_tensor_parallel_size,
                )

                shared_tp = max(
                    1,
                    int(
                        resolve_shared_expert_tensor_parallel_size(
                            cluster_type=ClusterType.DECODE_FFN,
                            replica_config=replica_config,
                            model_config=mc,
                        )
                    ),
                )
            except (AttributeError, TypeError, ValueError):
                shared_tp = ffn_tp
            bd["shared_expert_intermediate"] = (gate_up + 1) * math.ceil(share_dim / shared_tp) * b_act

    ov_act, ov_ws = getattr(replica_config, "ffn_activation_bytes_per_token", None), getattr(replica_config, "ffn_workspace_bytes", None)
    act_bytes = validate_ffn_budget_bytes_override(ov_act, "ffn_activation_bytes_per_token", allow_zero=False) if ov_act is not None else max(1, sum(bd.values()))
    ws_bytes = validate_ffn_budget_bytes_override(ov_ws, "ffn_workspace_bytes", allow_zero=True) if ov_ws is not None else 0
    avail, rem = int(available_memory_bytes), int(available_memory_bytes) - ws_bytes
    return FFNActivationBudget(
        activation_bytes_per_token=act_bytes, workspace_bytes=ws_bytes, available_memory_bytes=avail,
        remaining_for_tokens_bytes=rem, max_batch_tokens_from_sram=(rem // act_bytes) if rem > 0 else 0,
        fits_workspace=rem > 0, source="measured_override" if (ov_act is not None or ov_ws is not None) else "analytical_ffn_formula",
        activation_dtype_bytes=b_act, tensor_breakdown_bytes_per_token=bd,
    )


def resolve_decode_ffn_batch_activation_bytes(
    replica_scheduler: Any,
    batch: Any,
    *,
    fallback_bytes: int,
) -> int:
    """Resolve peak live activation bytes for a DECODE_FFN batch.

    When ``replica_scheduler`` has a planning-time ``_activation_bytes_per_token``
    (derived by ``estimate_ffn_activation_budget()`` or ``--ffn_activation_bytes_per_token``)
    and ``batch`` exposes a token count, bill ``tokens * activation_bytes_per_token``
    so runtime admission, occupancy metrics, and release stay aligned with the
    physical SRAM headroom in ``_activation_memory_capacity_bytes``.
    """
    bytes_per_token = getattr(replica_scheduler, "_activation_bytes_per_token", None)
    if type(bytes_per_token) is not int or bytes_per_token <= 0:
        return fallback_bytes
    batch_tokens = getattr(batch, "moe_pre_routing_effective_total_tokens", None)
    if type(batch_tokens) is not int or batch_tokens < 0:
        batch_tokens = getattr(batch, "total_num_tokens", None)
    if type(batch_tokens) is not int or batch_tokens < 0:
        return fallback_bytes
    return batch_tokens * bytes_per_token


def build_decode_ffn_memory_metrics(
    replica_config: Any, param_counter: Any, budget: DeviceMemoryBudget, *,
    num_replicas: int, layer_exec_window_sum_ms: float = 0.0, layer_exec_count: int = 0, predictor_config: Any = None,
) -> dict[str, Any]:
    """Assemble DECODE_FFN residency, activation budget, and weight-stream metrics."""
    from frontier.scheduler.utils.weight_stream_model import resolve_weight_stream_profile

    ws_applied = bool(predictor_config is None or not getattr(predictor_config, "enable_dummy_mode", False))
    obs_win = (layer_exec_window_sum_ms / float(layer_exec_count)) if layer_exec_count > 0 else None
    profile = resolve_weight_stream_profile(replica_config, cluster_type=ClusterType.DECODE_FFN, num_replicas=num_replicas)
    return {
        "weight_residency": {
            "streamed_ffn_layers": getattr(replica_config, "streamed_ffn_layers", 0),
            "weight_stream_overlap_mode": getattr(replica_config, "weight_stream_overlap_mode", "none"),
            "staging_buffer_count": budget.staging_buffer_count,
            "resident_weight_bytes": budget.resident_weight_bytes,
            "off_device_weight_bytes": param_counter.get_streamed_ffn_weight_bytes_per_device(),
            "planned_staging_buffer_bytes": budget.staging_buffer_bytes,
            "resident_plus_buffer_bytes": budget.resident_plus_buffer_bytes,
            "reserved_with_overhead_bytes": budget.reserved_with_overhead_bytes,
            "measured_peak_bytes": None,
        },
        "activation_budget": estimate_ffn_activation_budget(replica_config, budget.available_memory_bytes).to_metrics_dict(),
        "weight_stream_model": profile.to_metrics_dict(observed_layer_exec_window_ms=obs_win, applied=ws_applied),
    }
