"""HPP2 FFN weight-stream aggregate bandwidth contention and DMA overlap model.

Decimal Gbps convention (18 GB/s = 144 Gbps) matches ``weight_stream_lut.csv``.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
import math
import os
from pathlib import Path
import re
from typing import Any, Optional

from frontier.types import ClusterType, MeasurementType

WEIGHT_STREAM_BANDWIDTH_MODES = ("per_rank", "aggregate_limited")
WEIGHT_STREAM_OVERLAP_MODES = ("none", "prefetch", "double_buffer")
DEFAULT_HPP2_PER_RANK_BW_GBPS = 144.0     # 18.0 GB/s per rank
DEFAULT_HPP2_AGGREGATE_BW_GBPS = 1024.0   # 128.0 GB/s host DDR / PCIe RC cap
_OVERLAP_EFFICIENCY = {"none": 0.0, "prefetch": 0.5, "double_buffer": 1.0}
_BAKED_STREAM_RE = re.compile(r"_plus_weight_stream_(\d+)_layers_per_step_div_(\d+)$")
_REPO_ROOT = Path(__file__).resolve().parents[3]


def _validate_choice(value: object, choices: tuple[str, ...], field: str) -> str:
    if not isinstance(value, str) or value.strip().lower() not in choices:
        raise ValueError(f"{field} must be one of {list(choices)}, got={value!r}")
    return value.strip().lower()


def _validate_positive_float(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) or float(value) <= 0.0:
        raise ValueError(f"{field} must be a finite positive number, got={value!r}")
    return float(value)


def validate_weight_stream_config(cfg: Any) -> None:
    cfg.weight_stream_bandwidth_mode = _validate_choice(cfg.weight_stream_bandwidth_mode, WEIGHT_STREAM_BANDWIDTH_MODES, "weight_stream_bandwidth_mode")
    cfg.weight_stream_overlap_mode = _validate_choice(cfg.weight_stream_overlap_mode, WEIGHT_STREAM_OVERLAP_MODES, "weight_stream_overlap_mode")
    for name in ("weight_stream_aggregate_bandwidth_gbps", "weight_stream_per_card_bandwidth_gbps"):
        val = getattr(cfg, name)
        if val is not None:
            setattr(cfg, name, _validate_positive_float(val, name))


def get_staging_buffer_count(streamed_ffn_layers: int, overlap_mode: str) -> int:
    if int(streamed_ffn_layers or 0) <= 0:
        return 0
    return 2 if _validate_choice(overlap_mode, WEIGHT_STREAM_OVERLAP_MODES, "weight_stream_overlap_mode") == "double_buffer" else 1


@dataclass(frozen=True)
class WeightStreamProfile:
    enabled: bool
    streamed_ffn_layers: int
    total_ffn_layers: int
    per_layer_weight_bytes: int
    staging_buffer_count: int
    bandwidth_mode: str
    overlap_mode: str
    dies_per_card: int
    active_ranks_on_host: int
    overlap_efficiency: float
    effective_per_rank_bandwidth_gbps: float
    effective_aggregate_bandwidth_gbps: float
    bandwidth_bottleneck: str
    unoverlapped_dma_ms_per_layer: float
    unoverlapped_dma_ms_per_step: float

    @property
    def resident_ffn_layers(self) -> int:
        return max(0, self.total_ffn_layers - self.streamed_ffn_layers)

    @property
    def is_default_per_rank_serial_baseline(self) -> bool:
        return (
            self.bandwidth_mode == "per_rank"
            and self.overlap_mode == "none"
            and math.isclose(self.effective_per_rank_bandwidth_gbps, DEFAULT_HPP2_PER_RANK_BW_GBPS, rel_tol=1e-9)
        )

    def to_metrics_dict(self, observed_layer_exec_window_ms: Optional[float] = None, *, applied: bool = True) -> dict[str, Any]:
        is_applied = bool(self.enabled and applied)
        if is_applied:
            exposed, hidden, amortized = evaluate_step_dma_timing(self, float(observed_layer_exec_window_ms or 0.0))
            ov_frac = (hidden / self.unoverlapped_dma_ms_per_step) if self.unoverlapped_dma_ms_per_step > 0 else 0.0
        else:
            exposed = hidden = amortized = ov_frac = 0.0
        return {
            "enabled": self.enabled, "applied": is_applied, "streamed_ffn_layers": self.streamed_ffn_layers,
            "staging_buffer_count": self.staging_buffer_count, "bandwidth_mode": self.bandwidth_mode,
            "overlap_mode": self.overlap_mode, "bandwidth_bottleneck": self.bandwidth_bottleneck,
            "dies_per_card": self.dies_per_card, "active_ranks_on_host": self.active_ranks_on_host,
            "overlap_efficiency": self.overlap_efficiency,
            "effective_per_rank_bandwidth_gbps": self.effective_per_rank_bandwidth_gbps,
            "effective_aggregate_bandwidth_gbps": self.effective_aggregate_bandwidth_gbps,
            "unoverlapped_dma_ms_per_layer": self.unoverlapped_dma_ms_per_layer,
            "unoverlapped_dma_ms_per_step": self.unoverlapped_dma_ms_per_step,
            "observed_layer_exec_window_ms": observed_layer_exec_window_ms if is_applied else None,
            "modeled_exposed_dma_ms_per_step": exposed, "modeled_hidden_dma_ms_per_step": hidden,
            "modeled_exposed_dma_ms_per_layer_amortized": amortized, "overlap_fraction": ov_frac,
        }


def resolve_weight_stream_profile(
    replica_config: Any, *, cluster_type: ClusterType = ClusterType.DECODE_FFN, num_replicas: int = 1
) -> WeightStreamProfile:
    """Resolve effective per-rank/aggregate bandwidth and DMA overlap settings."""
    from frontier.utils.param_counter import ParamCounter

    streamed = int(getattr(replica_config, "streamed_ffn_layers", 0) or 0)
    total_layers = int(getattr(replica_config.model_config, "num_layers", 0) or 0)
    enabled = streamed > 0
    bw_mode = _validate_choice(getattr(replica_config, "weight_stream_bandwidth_mode", "per_rank"), WEIGHT_STREAM_BANDWIDTH_MODES, "weight_stream_bandwidth_mode")
    ov_mode = _validate_choice(getattr(replica_config, "weight_stream_overlap_mode", "none"), WEIGHT_STREAM_OVERLAP_MODES, "weight_stream_overlap_mode")

    dev = str(getattr(replica_config, "device", "") or "").lower()
    net = str(getattr(replica_config, "network_device", "") or "").lower()
    dies_per_card = 2 if (dev == "hpp2" or net == "hpp2_16rank") else 1
    world = max(1, int(getattr(replica_config, "world_size", None) or getattr(replica_config, "moe_tensor_parallel_size", 1) or 1))
    dev_per_node = max(1, int(getattr(getattr(replica_config, "node_config", None), "num_devices_per_node", world) or world))
    active_ranks = min(world * max(1, int(num_replicas or 1)), dev_per_node)

    per_layer_bytes = int(ParamCounter(replica_config, cluster_type).get_ffn_layer_weight_bytes_per_device())
    per_rank_bw = DEFAULT_HPP2_PER_RANK_BW_GBPS
    if bw_mode == "per_rank":
        eff_bw, bottleneck = per_rank_bw, ("per_rank" if enabled else "disabled")
    else:
        raw_agg = getattr(replica_config, "weight_stream_aggregate_bandwidth_gbps", None)
        raw_card = getattr(replica_config, "weight_stream_per_card_bandwidth_gbps", None)
        agg_share = (_validate_positive_float(raw_agg, "weight_stream_aggregate_bandwidth_gbps") if raw_agg is not None else DEFAULT_HPP2_AGGREGATE_BW_GBPS) / float(active_ranks)
        card_share = (_validate_positive_float(raw_card, "weight_stream_per_card_bandwidth_gbps") if raw_card is not None else per_rank_bw) / float(min(dies_per_card, active_ranks))
        eff_bw = min(per_rank_bw, agg_share, card_share)
        bottleneck = "disabled" if not enabled else ("host_aggregate" if agg_share <= card_share and agg_share < per_rank_bw else "per_card_pcie" if card_share < per_rank_bw else "per_rank")

    # Decimal Gbps -> bytes/ms: gbps * 1e9 / 8 / 1000 = gbps * 1.25e5
    dma_layer_ms = (float(per_layer_bytes) / (eff_bw * 1.25e5)) if (enabled and per_layer_bytes > 0) else 0.0
    return WeightStreamProfile(
        enabled=enabled, streamed_ffn_layers=streamed, total_ffn_layers=total_layers,
        per_layer_weight_bytes=per_layer_bytes, staging_buffer_count=get_staging_buffer_count(streamed, ov_mode),
        bandwidth_mode=bw_mode, overlap_mode=ov_mode, dies_per_card=dies_per_card, active_ranks_on_host=active_ranks,
        overlap_efficiency=_OVERLAP_EFFICIENCY[ov_mode], effective_per_rank_bandwidth_gbps=eff_bw,
        effective_aggregate_bandwidth_gbps=eff_bw * float(active_ranks), bandwidth_bottleneck=bottleneck,
        unoverlapped_dma_ms_per_layer=dma_layer_ms, unoverlapped_dma_ms_per_step=dma_layer_ms * float(streamed),
    )


def evaluate_step_dma_timing(profile: WeightStreamProfile, layer_exec_window_ms: float) -> tuple[float, float, float]:
    """Return ``(exposed_ms_per_step, hidden_ms_per_step, exposed_ms_per_layer_amortized)``."""
    unoverlapped = profile.unoverlapped_dma_ms_per_step
    if not profile.enabled or unoverlapped <= 0.0:
        return 0.0, 0.0, 0.0
    window = float(layer_exec_window_ms)
    if not math.isfinite(window) or window <= 0.0 or profile.overlap_mode == "none" or profile.overlap_efficiency <= 0.0:
        exposed = unoverlapped
    else:
        t_dma, w_ov, k = profile.unoverlapped_dma_ms_per_layer, profile.overlap_efficiency * window, max(1, profile.staging_buffer_count)
        comp_t, dma_free, buf_free, exposed = float(profile.resident_ffn_layers) * w_ov, 0.0, [0.0] * k, 0.0
        for idx in range(profile.streamed_ffn_layers):
            b = idx % k
            dma_done = max(dma_free, buf_free[b]) + t_dma
            if dma_done > comp_t:
                exposed += dma_done - comp_t
                comp_t = dma_done
            comp_t += w_ov
            buf_free[b], dma_free = comp_t, dma_done
    exposed = max(0.0, min(unoverlapped, exposed))
    return exposed, max(0.0, unoverlapped - exposed), exposed / float(max(1, profile.total_ffn_layers))


def detect_baked_weight_stream_info(
    cpu_overhead_file: Optional[str], tensor_parallel_size: int, replica_config: Any, *, lut_path: Optional[str] = None
) -> tuple[int, int, float]:
    """Return ``(baked_layers, divisor_layers, baked_ms_per_layer)`` embedded in CSV."""
    if not cpu_overhead_file or not os.path.isfile(cpu_overhead_file):
        return 0, 0, 0.0
    target_tp, matched = int(tensor_parallel_size), None
    with open(cpu_overhead_file, encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not {"prepare_inputs_e2e_source", "tensor_parallel_degree"} <= set(reader.fieldnames or ()):
            return 0, 0, 0.0
        for row in reader:
            raw_tp = (row.get("tensor_parallel_degree") or "").strip()
            if raw_tp and int(float(raw_tp)) == target_tp:
                m = _BAKED_STREAM_RE.search((row.get("prepare_inputs_e2e_source") or "").strip())
                matched = (int(m.group(1)), int(m.group(2))) if m else None
                break
    if not matched or matched[0] <= 0 or matched[1] <= 0:
        return 0, 0, 0.0

    baked_layers, divisor = matched
    lut_ms: Optional[float] = None
    mc = getattr(replica_config, "model_config", None)
    target_model = (mc.get_name() if mc is not None and hasattr(mc, "get_name") else str(getattr(replica_config, "model_name", "") or "")).strip()
    net = str(getattr(replica_config, "network_device", "") or "")
    rel_lut = os.path.join("data", "profiling", "network", net, "weight_stream_lut.csv") if net else ""
    resolved_lut = lut_path if lut_path else (rel_lut if rel_lut and os.path.isfile(rel_lut) else (str(_REPO_ROOT / rel_lut) if rel_lut else ""))
    if resolved_lut and os.path.isfile(resolved_lut):
        with open(resolved_lut, encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                row_model = (row.get("model_name") or "").strip()
                if row_model and target_model and row_model != target_model:
                    continue
                if int(float(row.get("num_workers") or 0)) == target_tp and int(float(row.get("num_layers") or 0)) == baked_layers:
                    raw = (row.get("time_stats.weight_stream.median") or "").strip()
                    if raw:
                        lut_ms = float(raw)
                        break
    if lut_ms is None:
        from frontier.utils.param_counter import ParamCounter

        per_layer_bytes = ParamCounter(replica_config, ClusterType.DECODE_FFN).get_ffn_layer_weight_bytes_per_device()
        lut_ms = float(baked_layers * per_layer_bytes) / (DEFAULT_HPP2_PER_RANK_BW_GBPS * 1.25e5)
    return baked_layers, divisor, float(lut_ms) / float(divisor)


def adjust_decode_ffn_prepare_inputs_ms(
    *, raw_prepare_inputs_ms: float, profile: WeightStreamProfile, baked_info: tuple[int, int, float], layer_exec_window_ms: float
) -> float:
    """Replace only the amortized weight-stream increment; never touch HostBounce PCIe."""
    if not profile.enabled:
        return float(raw_prepare_inputs_ms)
    baked_layers, divisor, baked_ms = baked_info
    if profile.is_default_per_rank_serial_baseline and baked_layers == profile.streamed_ffn_layers and divisor == profile.total_ffn_layers:
        return float(raw_prepare_inputs_ms)
    _, _, amortized_ms = evaluate_step_dma_timing(profile, layer_exec_window_ms)
    return max(0.0, float(raw_prepare_inputs_ms) - baked_ms) + amortized_ms


def adjust_predictor_decode_ffn_prepare_inputs(
    predictor: Any, *, cluster_replica_config: Any, raw_prepare_inputs_ms: float, layer_exec_window_ms: float, include_stage_owned: bool
) -> float:
    """Predictor-side helper that caches weight-stream profile/CSV info per predictor."""
    if (
        not include_stage_owned
        or getattr(predictor._config, "enable_dummy_mode", False)
        or int(getattr(cluster_replica_config, "streamed_ffn_layers", 0) or 0) <= 0
    ):
        return float(raw_prepare_inputs_ms)
    profile = getattr(predictor, "_decode_ffn_weight_stream_profile", None)
    if profile is None:
        cc = getattr(predictor, "_cluster_config", None)
        num_replicas = int(getattr(cc, "decode_ffn_cluster_num_replicas", None) or getattr(cc, "num_replicas", 1) or 1)
        profile = resolve_weight_stream_profile(cluster_replica_config, cluster_type=ClusterType.DECODE_FFN, num_replicas=num_replicas)
        predictor._decode_ffn_weight_stream_profile = profile
    if getattr(predictor._config, "skip_cpu_overhead_modeling", False):
        # Decouple weight-stream DMA timing from optional CPU-overhead CSV modeling:
        # raw_prepare_inputs_ms is 0 with no baked CSV increment, so add modeled DMA directly.
        baked_info = (0, 0, 0.0)
    else:
        cpu_file = (
            getattr(predictor, "_cpu_overhead_input_file_kernel_only", None)
            if getattr(predictor, "_step_measurement_type", None) == MeasurementType.KERNEL_ONLY
            else getattr(predictor, "_cpu_overhead_input_file_eager", None)
        ) or getattr(predictor, "_cpu_overhead_input_file", None)
        tp = int(getattr(cluster_replica_config, "moe_tensor_parallel_size", 1) or 1)
        cache = getattr(predictor, "_decode_ffn_weight_stream_baked_cache", None)
        if cache is None:
            cache = predictor._decode_ffn_weight_stream_baked_cache = {}
        if (cpu_file, tp) not in cache:
            cache[(cpu_file, tp)] = detect_baked_weight_stream_info(cpu_file, tp, cluster_replica_config)
        baked_info = cache[(cpu_file, tp)]
    return adjust_decode_ffn_prepare_inputs_ms(
        raw_prepare_inputs_ms=raw_prepare_inputs_ms, profile=profile, baked_info=baked_info, layer_exec_window_ms=layer_exec_window_ms
    )
