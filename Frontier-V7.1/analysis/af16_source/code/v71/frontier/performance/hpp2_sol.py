"""Per-rank Qwen3-4B FFN cost on HPP2, in milliseconds.

The nominal rates reproduce the repository's estimated_sol profile. They were
inferred from its per-rank FLOPs, SRAM bytes and times, and have not been
validated on hardware. Runtime timing is independent of the profile CSV.
"""
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path

LAYERS = 36
HIDDEN = 2560
FFN_WIDTH = 9728
VECTOR_BYTES = 2 * HIDDEN  # BF16
TP_SIZES = (1, 2, 4, 8, 16)
PEAK_TFLOPS = 380.1088  # rank_fp16_compute_ms in the FP8 weight profile
SRAM_TBPS = 47.5136
RING_GBPS = 266.0


@dataclass(frozen=True)
class SOLConfig:
    """Independent fractions of peak compute, SRAM bandwidth and overlap."""

    compute_efficiency: float = 1.0
    memory_efficiency: float = 1.0
    overlap: float = 1.0

    def __post_init__(self):
        for name in ("compute_efficiency", "memory_efficiency"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not 0 < value <= 1:
                raise ValueError(f"{name} must be in (0, 1]")
        if type(self.overlap) not in (int, float) or not 0 <= self.overlap <= 1:
            raise ValueError("overlap must be in [0, 1]")


DEFAULT_SOL = SOLConfig()
_SERIAL = SOLConfig(overlap=0)


@dataclass(frozen=True)
class _Operator:
    name: str
    flops: int
    read_bytes: int
    write_bytes: int

    def times(self, sol):
        """Return per-layer compute, SRAM transfer and elapsed time in ms."""
        compute = self.flops / (PEAK_TFLOPS * 1e9 * sol.compute_efficiency)
        memory = (self.read_bytes + self.write_bytes) / (SRAM_TBPS * 1e9 * sol.memory_efficiency)
        elapsed = max(compute, memory) + (1 - sol.overlap) * min(compute, memory)
        return compute, memory, elapsed


def _operators(n, tp):
    """One local shard. FP8 weights are read from SRAM, BF16 activations stay on die."""
    shard = FFN_WIDTH // tp
    weights = HIDDEN * shard  # one FP8 matrix, bytes
    hidden = VECTOR_BYTES * n
    intermediate = 2 * n * shard
    # Fused gate/up reads the input once. The profile prices SiLU/multiply
    # through its SRAM traffic alone. No PCIe transfer is involved.
    return (
        _Operator("mlp_up_proj", 4 * n * weights, 2 * weights + hidden, 2 * intermediate),
        _Operator("mlp_act", 0, 2 * intermediate, intermediate),
        _Operator("mlp_down_proj", 2 * n * weights, weights + intermediate, hidden),
    )


def device_cost(n, tp=16, sol=DEFAULT_SOL):
    """Price *n* active tokens for all 36 layers, excluding queues and A-F transfers.

    This arithmetic model does not grant SRAM admission. The caller must check
    capacity and scheduling constraints for its selected TP and workload.
    """
    if type(n) is not int or n < 1:
        raise ValueError("Expected a positive integer token count")
    if type(tp) is not int or tp not in TP_SIZES:
        raise ValueError(f"Expected HPP2 TP in {TP_SIZES}")
    if not isinstance(sol, SOLConfig):
        raise ValueError("Expected SOLConfig for HPP2 timing")
    try:
        up, act, down = (op.times(sol)[2] * LAYERS for op in _operators(n, tp))
        # One all-reduce after the down projection. A ring sends
        # 2*(tp-1)/tp times the BF16 hidden vector per rank per layer.
        ring = 2 * (tp - 1) * n * VECTOR_BYTES * LAYERS / (tp * RING_GBPS * 1e6)
    except OverflowError as exc:
        raise ValueError("HPP2 timing exceeds numerical range") from exc
    compute = up + act + down
    if not math.isfinite(compute + ring):
        raise ValueError("HPP2 timing exceeds numerical range")
    return dict(up_ms=up, act_ms=act, down_ms=down, compute_ms=compute,
                reduce_ms=ring, ffn_device_ms=compute + ring)


def _validate_contracts(row, tp):
    identity = {
        "model_architecture_profile": "generic", "measurement_type": "KERNEL_ONLY",
        "n_embd": str(HIDDEN), "padded_n_embd": str(HIDDEN),
        "n_expanded_embd": str(FFN_WIDTH), "padded_n_expanded_embd": str(FFN_WIDTH),
        "use_gated_mlp": "True", "profiling_precision": "FP8", "roofline.apcs_per_rank": "32",
    }
    for field, expected in identity.items():
        if row[field] != expected:
            raise ValueError(f"expected {field}={expected}")
    contracts = json.loads(row["typed_operator_contracts"])
    precisions = json.loads(row["profiling_precision_by_op"])
    expected = {
        "profile_id": "generic", "operator_family_id": "ffn", "operator_family_ids": ["ffn"],
        "layer_kind": "dense", "dimension_source": "dense_mlp_hidden_dim",
        "tensor_parallel_mode": "ffn_tp", "selected_tensor_parallel_size": tp,
        "tensor_parallel_sizes": [tp], "effective_ffn_width": FFN_WIDTH,
        "selected_padded_ffn_width": FFN_WIDTH, "expert_parallel_mode": "off",
        "selected_expert_parallel_size": None,
    }
    for name in ("mlp_up_proj", "mlp_act", "mlp_down_proj"):
        contract = contracts[name]
        if not isinstance(contract, dict) or any(contract[k] != v for k, v in expected.items()):
            raise ValueError(f"incompatible {name} contract")
        if (precisions[name] != ("BF16" if name == "mlp_act" else "FP8")
                or row[name + "_median_source"] != "estimated_sol"):
            raise ValueError(f"incompatible {name} precision or timing source")


def _check_time(row, name, predicted):
    reference = float(row[name])
    # Profile values are rounded to ten significant digits.
    if not math.isclose(reference, predicted, rel_tol=1e-9):
        raise ValueError(f"{name}={reference} differs from SOL value {predicted}")
    return abs(predicted - reference) / reference


def _audit_operator(row, op):
    prefix = f"roofline.{op.name}.rank_"
    for field, value in (("dm_read_bytes", op.read_bytes), ("dm_write_bytes", op.write_bytes),
                         ("sram_bytes", op.read_bytes + op.write_bytes)):
        if int(row[prefix + field]) != value:
            raise ValueError(f"unexpected {prefix + field}")
    compute, memory, elapsed = op.times(DEFAULT_SOL)
    serial = op.times(_SERIAL)[2]
    _check_time(row, prefix + "dm_read_ms", op.read_bytes / (SRAM_TBPS * 1e9))
    _check_time(row, prefix + "dm_write_ms", op.write_bytes / (SRAM_TBPS * 1e9))
    _check_time(row, prefix + "dm_ms", memory)
    if op.flops:
        if int(row[prefix + "flops"]) != op.flops:
            raise ValueError(f"unexpected {prefix}flops")
        _check_time(row, prefix + "fp16_compute_ms", compute)
        _check_time(row, prefix + "fp16_roofline_ms", elapsed)
    default_error = _check_time(row, f"time_stats.{op.name}.median", elapsed)
    serial_error = _check_time(row, prefix + ("fp16_serial_ms" if op.flops else "dm_ms"), serial)
    return default_error, serial_error


def audit_profile(path):
    """Check every original TP/width pair and both timing assumptions offline."""
    required = {(tp, 1 << power) for tp in TP_SIZES for power in range(12)}
    remaining = required.copy()
    maximum = maximum_serial = 0.0
    with Path(path).open(encoding="utf-8-sig", newline="") as src:
        reader = csv.DictReader(src, strict=True)
        if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError("Missing or duplicate SOL profile columns")
        for row in reader:
            try:
                if None in row or None in row.values():
                    raise ValueError("wrong number of columns")
                tp, n = int(row["num_tensor_parallel_workers"]), int(row["num_tokens"])
                if (tp, n) not in remaining:
                    raise ValueError(f"unexpected or duplicate TP{tp} batch {n}")
                remaining.remove((tp, n))
                _validate_contracts(row, tp)
                for op in _operators(n, tp):
                    default_error, serial_error = _audit_operator(row, op)
                    maximum = max(maximum, default_error)
                    maximum_serial = max(maximum_serial, serial_error)
                for mode, sol in (("roofline", DEFAULT_SOL), ("serial", _SERIAL)):
                    _check_time(row, f"roofline.resident_mlp.rank_fp16_{mode}_floor_ms",
                                device_cost(n, tp, sol)["compute_ms"] / LAYERS)
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"Invalid SOL profile row {reader.line_num}: {exc}") from exc
    if remaining:
        raise ValueError(f"Missing SOL profile (TP, batch) rows: {sorted(remaining)}")
    return dict(rows=len(required), operators=3 * len(required),
                max_relative_error=round(maximum, 14),
                max_serial_relative_error=round(maximum_serial, 14))
