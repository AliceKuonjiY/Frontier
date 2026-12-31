"""TP16 HPP2 FFN AllReduce across eight dual-die cards.

An analytical sensitivity model for the BF16 output of the down projection.
All counts and times are for a *single rank* on the critical path over every
layer. Links are full duplex. No A-F transfer or host traffic is charged here.
"""
import math
from dataclasses import dataclass
from sys import float_info

from .hpp2_sol import LAYERS, RING_GBPS, VECTOR_BYTES

CARDS = 8
DIES_PER_CARD = 2
TP = CARDS * DIES_PER_CARD

# SOC-HPP2 slides 14-15. Assumed per-die, one-way payload ceilings in GB/s.
# SLCI counts 16 data lanes per PHY. SL-LINK counts one die's 64 lanes, not
# the advertised aggregate for the whole card. Neither is a measured rate.
SLCI_MAX_GBPS = 24 * 16 * 25 / 8
SL_LINK_MAX_GBPS = 64 * 32 / 8


@dataclass(frozen=True)
class CollectiveConfig:
    """Bandwidth is decimal GB/s. Latency is the startup cost per step in ns."""

    mode: str = "legacy"
    slci_gbps: float = SLCI_MAX_GBPS
    sl_link_gbps: float = SL_LINK_MAX_GBPS
    slci_ns: float = 0.0
    sl_link_ns: float = 0.0

    def __post_init__(self):
        if type(self.mode) is not str or self.mode not in ("legacy", "hierarchical"):
            raise ValueError("Expected legacy or hierarchical HPP2 collective mode")
        # Equal configs must produce identical JSON fingerprints across processes.
        for name, maximum in (("slci_gbps", SLCI_MAX_GBPS), ("sl_link_gbps", SL_LINK_MAX_GBPS)):
            value = getattr(self, name)
            if type(value) not in (int, float) or not 0 < value <= maximum:
                raise ValueError(f"{name} must be in (0, {maximum}] GB/s per die")
            object.__setattr__(self, name, float(value))
        for name in ("slci_ns", "sl_link_ns"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not 0 <= value <= float_info.max:
                raise ValueError(f"{name} must be finite and nonnegative")
            object.__setattr__(self, name, float(value) if value else 0.0)
        if self.mode == "legacy" and (
            self.slci_gbps != SLCI_MAX_GBPS or self.sl_link_gbps != SL_LINK_MAX_GBPS
            or self.slci_ns or self.sl_link_ns
        ):
            raise ValueError("SLCI and SL-LINK overrides require hierarchical mode")


@dataclass(frozen=True)
class CollectiveCost:
    """Bytes sent, sequential steps and elapsed times over all 36 layers."""

    mode: str
    reduce_ms: float
    legacy_ms: float = 0.0
    slci_ms: float = 0.0
    sl_link_ms: float = 0.0
    legacy_bytes: int = 0
    slci_bytes: int = 0
    sl_link_bytes: int = 0
    legacy_steps: int = 0
    slci_steps: int = 0
    sl_link_steps: int = 0


def _link_ms(payload, steps, gbps, ns):
    # One GB/s = one byte/ns. Add one startup per sequential exchange.
    try:
        ms = payload / (gbps * 1e6) + steps * (ns / 1e6)
    except OverflowError as exc:
        raise ValueError("HPP2 collective timing exceeds numerical range") from exc
    if not math.isfinite(ms):
        raise ValueError("HPP2 collective timing exceeds numerical range")
    return ms


def collective_cost(n, config=CollectiveConfig()):
    """Price TP16 for n active tokens, independent of any GEMM tile padding."""
    if type(n) is not int or n < 1:
        raise ValueError("Expected a positive integer token count")
    if not isinstance(config, CollectiveConfig):
        raise ValueError("Expected CollectiveConfig for HPP2 reduction")
    chunk, remainder = divmod(n * VECTOR_BYTES, TP)
    if remainder:
        raise ValueError("TP16 requires equal-sized chunks of the BF16 vector")

    if config.mode == "legacy":
        steps = 2 * (TP - 1) * LAYERS
        ms = _link_ms(steps * chunk, steps, RING_GBPS, 0.0)
        return CollectiveCost(config.mode, ms, legacy_ms=ms, legacy_steps=steps,
                              legacy_bytes=steps * chunk)

    # Serial phases: SLCI reduce-scatter, SL-LINK ring AllReduce, SLCI gather.
    # Both local exchanges send half a vector. Each die joins one of two
    # concurrent eight-card rings. Each ring step sends (vector / 2) / 8.
    local_steps = 2 * LAYERS
    ring_steps = 2 * (CARDS - 1) * LAYERS
    local_bytes = local_steps * (n * VECTOR_BYTES // DIES_PER_CARD)
    ring_bytes = ring_steps * chunk
    local = _link_ms(local_bytes, local_steps, config.slci_gbps, config.slci_ns)
    ring = _link_ms(ring_bytes, ring_steps, config.sl_link_gbps, config.sl_link_ns)
    if not math.isfinite(local + ring):
        raise ValueError("HPP2 collective timing exceeds numerical range")
    return CollectiveCost(config.mode, local + ring, slci_ms=local, sl_link_ms=ring,
                          slci_bytes=local_bytes, sl_link_bytes=ring_bytes,
                          slci_steps=local_steps, sl_link_steps=ring_steps)
