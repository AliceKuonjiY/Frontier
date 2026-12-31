"""Trace V7. Charge DA and the offloaded H200 FFN against one calibrated device budget.

The HPP2 device estimate includes its own TP reduction. Neither streamed weights nor
HostBounce endpoints are in this architectural projection. All public times are ms.
"""
import hashlib
import json
import math
from bisect import bisect_left
from functools import lru_cache
from pathlib import Path

from .gpu import gpu_ms
from .hpp2_sol import DEFAULT_SOL, LAYERS, VECTOR_BYTES, device_cost
from .hpp2_tile import tile_cost

WIDTHS = range(1, 33)
HERE = Path(__file__).resolve().parents[2] / "data/profiles"
DEVICE_TERMS = ("hpp2_up_ms", "hpp2_act_ms", "hpp2_down_ms", "hpp2_compute_ms", "hpp2_reduce_ms")


@lru_cache(maxsize=1)
def _profile():
    q = json.loads((HERE / "direct_m2n_profile.json").read_bytes())
    if q["schema"] != 2 or q["gpu_sha256"] != hashlib.sha256((HERE / "gpu_profile.json").read_bytes()).hexdigest():
        raise ValueError("Incompatible H200 calibration. Rebuild the V7 Direct M2N profile.")
    if q["hpp2_device_ms"] != {str(n): device_cost(n)["ffn_device_ms"] for n in WIDTHS}:
        raise ValueError("Rebuild the V7.1 profile after changing the reference SOL assumptions")
    return q


def budget(gpu, n, bandwidth, hop_us, *, hpp2_tp=16, sol=DEFAULT_SOL, tile=None):
    """One DA replica, one full step. hpp2_tp=None uses the calibrated H200 FFN."""
    if type(n) is not int or n not in WIDTHS:
        raise ValueError("Expected 1..32 active requests per DA")
    if not math.isfinite(bandwidth) or bandwidth <= 0:
        raise ValueError("Expected positive directional GB/s")
    if not math.isfinite(hop_us) or hop_us < 0:
        raise ValueError("Expected finite nonnegative M2N hop latency in microseconds")
    graph = gpu["graph_sizes"]
    width = graph[bisect_left(graph, n)]
    full = gpu_ms(gpu, 2, 0, n)
    profile = _profile()
    parts = profile["offloaded_ms"][str(width)]
    ffn = sum(parts.values())
    da = full - ffn
    if tile is not None and (hpp2_tp != 16 or sol != DEFAULT_SOL):
        raise ValueError("Tile timing requires HPP2 TP16 and cannot be combined with SOL overrides")
    if hpp2_tp is None:
        df = ffn
        terms = dict.fromkeys(DEVICE_TERMS, 0.0)
    else:
        device = device_cost(n, hpp2_tp, sol) if tile is None else tile_cost(n, tile).device_terms()
        df = device["ffn_device_ms"]
        terms = {name: device[name.removeprefix("hpp2_")] for name in DEVICE_TERMS}
    if not all(math.isfinite(x) and x > 0 for x in (da, df, full, *parts.values())):
        raise ValueError("Invalid split of the calibrated H200 graph or HPP2 device estimate")
    payload = n * VECTOR_BYTES
    transfer = 2 * LAYERS * payload / (bandwidth * 1e6)
    startup = 2 * LAYERS * hop_us / 1000
    if not math.isfinite(transfer + startup) or transfer <= 0:
        raise ValueError("M2N parameters exceed numerical range")
    return dict(
        batch_tokens=n, graph_width=width, gpu_full_ms=full, gpu_ffn_ms=ffn,
        attention_ms=da, ffn_device_ms=df, endpoint_ms=0.0, weight_stream_ms=0.0,
        pcie_activation_ms=0.0, bytes_per_hop=payload, hops=2 * LAYERS,
        wire_ms=transfer, startup_ms=startup, total_ms=da + df + transfer + startup,
        rate_GBps=bandwidth, hop_us=hop_us, **parts, **terms,
    )
