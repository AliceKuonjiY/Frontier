"""Timing model shared by the Trace engine's CO, PD and split A/F deployments.

All returned durations are milliseconds. Queueing, link reservations and the
ordering of simultaneous events belong to the engine.
"""
import json
from functools import lru_cache
from pathlib import Path

from .kv_cache import ResolvedKVCacheTransferProfile

from . import direct_m2n
from .gpu import gpu_ms, interpolate
from .hpp2_sol import DEFAULT_SOL


@lru_cache(maxsize=2)
def _load(stem):
    return json.loads((Path(__file__).resolve().parents[2] / "data/profiles" / (stem + "_profile.json")).read_text(encoding="utf8"))


class PerformanceModel:
    """Combine H200 calibration, optional HPP2 SOL, host and network timing."""

    def __init__(self, layout, version):
        self.version = version
        self.gpu, self.profile = _load("gpu"), _load("service")
        self.m = self.profile["medians_ms"]
        self.link = layout.kv_link
        self.has_kv_transfer = bool(layout.d)
        self.ingress_ms = self.m["ingress"] if version >= 4 else 0.0
        self.close_ms = self.m["close"] if version >= 4 else 0.0
        self.kv_ready_ms = 0.0
        self.wire = 0.0
        if self.has_kv_transfer:
            if version >= 4:
                self.kv_ready_ms = self.m[self.link + "_ready_to_worker"]
            price = ResolvedKVCacheTransferProfile(
                "trace",
                self.link,
                "nvlink" if self.link == "local" else "rdma",
                self.profile[self.link + "_wire_gbps"],
                self.profile[self.link + "_wire_latency_ms"],
            )
            # V2–4 transmit the full payload. V5+ shard over the common TP width.
            ranks = min(layout.ptp, layout.dtp) if version >= 5 else 1
            self.wire = price.predict_time_ms(self.profile["kv_bytes"] / ranks)

    def forward(self, role, tp, prefill, n):
        """H200 eager or captured forward, including the eager launch floor."""
        device = gpu_ms(self.gpu, tp, prefill, n)
        if prefill:
            launch = self.profile["launch_ms"]
            host = self.m[role + "_launch"] * launch[str(tp)] / launch["2"]
            device = max(device, host)
        return device

    def cycle(self, tp, size, device):
        """Host-synchronized step duration at the scheduled sequence count."""
        cpu = self.profile["sync_host_ms"][tp]
        axis = sorted(map(int, cpu))
        host = interpolate(axis, [cpu[str(b)] for b in axis], size)
        if self.version == 2:
            return device + host
        return max(device + self.m["dispatch_gap"], host)

    def budget(self, n, bandwidth, hop_us, *, hpp2_tp=16, sol=DEFAULT_SOL):
        """Full A/F step with HPP2 SOL or H200 FFN (hpp2_tp=None)."""
        return direct_m2n.budget(self.gpu, n, bandwidth, hop_us, hpp2_tp=hpp2_tp, sol=sol)

    def prefill_overhead(self, count):
        """Delay from prefill completion to KV transfer submission."""
        if self.version < 4 or not self.has_kv_transfer:
            return 0.0
        tail = max(self.m["p_first_tail"], self.m["p_tail_per_request"] * count)
        dispatch = self.m[self.link + "_to_pull"]
        if count > 1 and self.link == "local":
            # The first local multi-request launch in calibration contains 7–8 jobs.
            dispatch += (self.m["group_submit"] - dispatch) * (count - 1) / 7
        return tail + dispatch

    def kv_cost(self, count):
        """Connector service includes wire time, so the wire estimate is a floor."""
        if self.version < 5 or not self.has_kv_transfer:
            return self.wire
        return count * max(self.wire, self.m[self.link + "_service"])

    def token_tail(self, role):
        """Residual client delay after accounting for one decode iteration."""
        if self.version < 4:
            return 0.0
        if role == "co":
            return self.m["co_tail"]
        ref = gpu_ms(self.gpu, 2, 0, 1) + self.m["dispatch_gap"]
        return max(self.m["d_tail"], self.m[self.link + "_worker_to_client"] - ref)
