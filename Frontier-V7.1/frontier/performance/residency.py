"""Qwen3-4B HPP2 SRAM admission for one die. All budgets use exact bytes.

This is the dense, all-resident slice of Frontier's device and activation
planner. The SOL CSV uses rounded decimal MB for its diagnostic columns.
Those columns are audited separately from the binary MiB admission limit.
"""
import csv
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from frontier.engine.deployment import GROUPS, SPLITS, TP_OPTIONS, MAX_ACTIVE, f_pool

from .direct_m2n import LAYERS, VECTOR_BYTES, WIDTHS
from .hpp2_sol import FFN_WIDTH, HIDDEN, audit_profile

ROOT = Path(__file__).resolve().parents[2]
NATIVE_INPUTS = ("data/profiles/hpp2_sram.json", "data/config/models/Qwen3-4B.json")
SKU, MODEL = (ROOT / p for p in NATIVE_INPUTS)
SOL = ROOT / "data/profiling/compute/hpp2/Qwen3-4B/linear_op_kernel_only.csv"

MIB = 1024**2
TP = 16


@dataclass(frozen=True, init=False)
class HPP2DeviceSKUConfig:
    """Read the strict device default independently of the study override."""
    nominal_bytes: int
    usable_bytes: int
    planning_bytes: int
    ideal_planning_bytes: int

    def __init__(self):
        spec = json.loads(SKU.read_bytes())
        keys = ("dies_per_chip", "apcs_per_die", "physical_mib_per_die",
                "bank0_reservations_per_apc", "scale_kib_per_reservation",
                "default_planning_mib_per_die", "ideal_planning_mib_per_die")
        if not isinstance(spec, dict) or any(type(spec.get(k)) is not int for k in keys):
            raise ValueError("Invalid HPP2 SRAM profile")
        dies, apcs, physical, banks, scale, default, ideal = (spec[k] for k in keys)
        nominal = physical * MIB
        usable = nominal - apcs * banks * scale * 1024
        if ((dies, apcs, physical, banks, scale, default, ideal) != (2, 32, 192, 4, 176, 10, 0)
                or usable != 170 * MIB):
            raise ValueError("HPP2 SRAM profile differs from the V7.1 study")
        object.__setattr__(self, "nominal_bytes", nominal)
        object.__setattr__(self, "usable_bytes", usable)
        object.__setattr__(self, "planning_bytes", default * MIB)
        object.__setattr__(self, "ideal_planning_bytes", ideal * MIB)

    def get_nominal_memory_bytes(self):
        return self.nominal_bytes

    def get_usable_memory_bytes(self):
        return self.usable_bytes

    def get_planning_overhead_bytes(self):
        return self.planning_bytes


def _pct(numerator: int, denominator: int) -> float:
    return (float(numerator) / float(denominator)) * 100.0 if denominator > 0 else 0.0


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


def _check_model():
    model = json.loads(MODEL.read_bytes())
    expected = dict(model_type="qwen3", hidden_act="silu", hidden_size=HIDDEN,
                    intermediate_size=FFN_WIDTH, num_hidden_layers=LAYERS,
                    dtype="bfloat16", torch_dtype="bfloat16")
    if not isinstance(model, dict) or any(model.get(k) != v for k, v in expected.items()):
        raise ValueError("Expected the Qwen3-4B BF16 model with the calibrated FFN dimensions")
    quant = model.get("quantization_config")
    if not isinstance(quant, dict) or quant.get("quant_method") != "fp8":
        raise ValueError("Qwen3-4B FFN weights must be FP8")
    ops = quant.get("quantized_operations")
    if ops is not None and (not isinstance(ops, list) or not {"mlp_up_proj", "mlp_down_proj"}.issubset(ops)):
        raise ValueError("Both FFN projections must be FP8")


def _weight_bytes(tp):
    # Three FP8 matrices per gated FFN layer; no other weights reside here.
    return LAYERS * 3 * HIDDEN * (FFN_WIDTH // tp)


def _activation_breakdown(tp):
    # Gate and up are live together; the same buffers are reused across layers.
    shard_bytes = (FFN_WIDTH // tp) * 2
    return dict(input_hidden=VECTOR_BYTES, output_hidden=VECTOR_BYTES,
                tp_allreduce_buffer=VECTOR_BYTES if tp > 1 else 0,
                gate_up_intermediate=2 * shard_bytes, act_output=shard_bytes)


def _check_sram_columns(device):
    if not SOL.is_file():
        raise ValueError("Missing HPP2 TP16 SRAM profile contract")
    audit_profile(SOL)  # includes precision, typed contracts and complete TP/width coverage
    cap = device.usable_bytes // MIB
    reserve = device.planning_bytes // MIB
    with SOL.open(encoding="utf-8-sig", newline="") as src:
        for line, row in enumerate(csv.DictReader(src, strict=True), start=2):
            tp = int(row["num_tensor_parallel_workers"])
            # Source annotations use decimal MB, rounded to three places.
            mb = _weight_bytes(tp) / 1e6
            fits = mb <= cap - reserve
            expected = dict(rank_fp8_weight_mb=round(mb, 3), sram_headroom_mb=round(cap-mb, 3),
                            sram_fit_170mb=mb <= cap, sram_fit_with_10mb_overhead=fits,
                            weight_streaming_required=not fits)
            for key, value in expected.items():
                raw = row.get(key)
                if isinstance(value, bool):
                    valid = raw is not None and raw.strip().lower() in (str(value).lower(), str(int(value)))
                else:
                    valid = raw is not None and float(raw) == value
                if not valid:
                    raise ValueError(f"Invalid SRAM profile row {line}: expected {key}={value}")


def sram_mib(tp, width):
    """Historical diagnostic sweep with strict planning reserve."""
    if type(tp) is not int or tp not in TP_OPTIONS or type(width) is not int or width not in WIDTHS:
        raise ValueError("Invalid HPP2 TP or active width")
    reserve = HPP2DeviceSKUConfig().get_planning_overhead_bytes()
    return (reserve + _weight_bytes(tp) + width * sum(_activation_breakdown(tp).values())) / MIB


@lru_cache(maxsize=1)
def admission():
    """Derive FP8/BF16 budgets using the study's zero extra planning reserve."""
    _check_model()
    device = HPP2DeviceSKUConfig()
    _check_sram_columns(device)
    memory = DeviceMemoryBudget(
        nominal_memory_bytes=device.nominal_bytes, usable_memory_bytes=device.usable_bytes,
        effective_utilization=1.0, requested_memory_bytes=device.usable_bytes,
        resident_weight_bytes=_weight_bytes(TP), staging_buffer_bytes=0,
        planning_overhead_bytes=device.ideal_planning_bytes, non_kv_cache_overhead_bytes=0,
    )
    tensors = _activation_breakdown(TP)
    per_token = sum(tensors.values())
    available = memory.available_memory_bytes
    if available < per_token:
        raise ValueError("Insufficient on-chip space for even one token")
    activations = FFNActivationBudget(
        activation_bytes_per_token=per_token, workspace_bytes=0,
        available_memory_bytes=available, remaining_for_tokens_bytes=available,
        max_batch_tokens_from_sram=available // per_token, fits_workspace=True,
        source="analytical_ffn_formula", activation_dtype_bytes=2,
        tensor_breakdown_bytes_per_token=tensors,
    )
    return memory, activations


def capacity(group, p, a, f, c, *, max_active=MAX_ACTIVE):
    if type(max_active) is not int or max_active not in WIDTHS:
        raise ValueError("Expected a per-A admission limit in 1..32")
    if ((p, a, f) not in SPLITS or group not in GROUPS or type(c) is not int or not 1 <= c <= 128
            or any(type(x) is not int for x in (p, a, f))):
        raise ValueError("Expected a valid AF16 single burst")
    hybrid = group == "hpp2"
    if hybrid and (f != 8 or f_pool(group, f) != (16, 1)):
        raise ValueError("Resident study requires 8 HPP2 chips, one TP16 FFN")
    # No other DA batch can be submitted by a replica until its previous
    # 36-layer call has returned. KV waiters have no FFN activations yet.
    slots = min(c, (a // 2) * max_active) if hybrid else 0
    usable = weights = live = 0
    if hybrid:
        memory, act = admission()
        weights = memory.resident_weight_bytes
        usable = memory.requested_memory_bytes
        live = act.activation_bytes_per_token * slots
        if slots > act.max_batch_tokens_from_sram or live + weights > usable:
            raise ValueError("On-chip storage exhausted. Streaming and PCIe fallback are disabled.")
    return dict(hpp2_activation_slots=slots, hpp2_fp8_weights_mib_per_die=weights/MIB,
                hpp2_bf16_buffers_mib_per_die=live/MIB,
                hpp2_sram_mib_per_die=(weights+live)/MIB,
                hpp2_usable_mib_per_die=usable/MIB, hpp2_free_mib_per_die=(usable-weights-live)/MIB,
                hpp2_planning_mib_per_die=0, hpp2_resident_layers=LAYERS if hybrid else 0,
                streamed_ffn_layers=0, fits_170=(weights + live <= usable))
