"""Opt-in HPP2 device timing for the TP16 AF16 experiment.

FP8 residency and a proxy based on FP16 kernel schedules are separate hypotheses.
The detailed cost of one decode step is cached outside the DES event loop.
"""
from dataclasses import asdict, dataclass
from functools import lru_cache
import math

from .hpp2_collective import CollectiveConfig, CollectiveCost, TP, collective_cost
from .hpp2_gemm import GemmPlan, plans
from .hpp2_sol import FFN_WIDTH, LAYERS, RING_GBPS, SRAM_TBPS, VECTOR_BYTES, device_cost


CLOCK_GHZ = 1.45
SOURCE_COMMIT = "e653d56b6b638be892dccdad58d39c5960512bdc"


@dataclass(frozen=True)
class TileConfig:
    """Independent sensitivity controls. No efficiency factors from the SOL run."""

    mode: str = "c4"
    spu_cycles: int = 0
    act_cycles: int = 0
    broadcast_gbps: float | None = None
    reserve_kib: int = 0
    collective: CollectiveConfig = CollectiveConfig()

    def __post_init__(self):
        if type(self.mode) is not str or self.mode not in ("c4", "c2") or not isinstance(self.collective, CollectiveConfig):
            raise ValueError("Expected C4 or C2 with an HPP2 collective configuration")
        for name in ("spu_cycles", "act_cycles", "reserve_kib"):
            value = getattr(self, name)
            if type(value) is not int or not 0 <= value <= 2**31 - 1:
                raise ValueError(f"{name} must be a nonnegative 32-bit integer")
        b = self.broadcast_gbps
        if b is not None and (type(b) not in (float, int) or not 0 < b < math.inf):
            raise ValueError("Expected a finite positive per-die broadcast bandwidth in GB/s")
        if b is not None:
            try:
                object.__setattr__(self, "broadcast_gbps", float(b))
            except OverflowError as exc:
                raise ValueError("Broadcast bandwidth exceeds numerical range") from exc

    @property
    def workers(self):
        return 4 if self.mode == "c4" else 2


def tile_metadata(tile):
    """JSON-stable identity of a scenario, shared by cases, trials and plots."""
    if not isinstance(tile, TileConfig):
        raise ValueError("Expected TileConfig")
    result = dict(model_revision="V7.1", hpp2_timing="tile_proxy", measured_hpp2=False,
                  hpp2_tile=asdict(tile), tile_revision=1, slang_lpu_commit=SOURCE_COMMIT,
                  clock_ghz=CLOCK_GHZ, weight_storage="FP8", activation_storage="BF16",
                  gemm_source="FP16_cmodel_proxy", activation_floor_TBps_per_die=SRAM_TBPS,
                  activation_timing="max(SOL_DM, act_cycles)",
                  inter_apc_timing="multicast_injection" if tile.broadcast_gbps else "excluded",
                  fp8_conversion_timing="excluded", c2_experimental=tile.mode == "c2")
    if tile.collective.mode == "legacy":
        result["ring_GBps"] = RING_GBPS
    return result


def tile_caption(meta):
    if meta.get("hpp2_timing") != "tile_proxy":
        return ""
    cfg = meta["hpp2_tile"]
    link = "Ring" if cfg["collective"]["mode"] == "legacy" else "分层规约"
    mode = "C2 推演" if cfg["mode"] == "c2" else "C4"
    return f"Tile {mode} · {link}"


@dataclass(frozen=True)
class TileCost:
    """Milliseconds per step (all layers). The two GemmPlans describe one layer."""

    up: GemmPlan
    down: GemmPlan
    collective: CollectiveCost
    up_mpu_ms: float
    down_mpu_ms: float
    up_spu_ms: float
    down_spu_ms: float
    up_broadcast_ms: float
    down_broadcast_ms: float
    act_ms: float

    def device_terms(self):
        # Do not add SOL projections to tile timings or local split-K to TP twice.
        up = self.up_mpu_ms + self.up_spu_ms + self.up_broadcast_ms
        down = self.down_mpu_ms + self.down_spu_ms + self.down_broadcast_ms
        compute = up + self.act_ms + down
        reduce = self.collective.reduce_ms
        return dict(up_ms=up, act_ms=self.act_ms, down_ms=down, compute_ms=compute,
                    reduce_ms=reduce, ffn_device_ms=compute + reduce)


def tile_cost(n, tile):
    if type(n) is not int or not isinstance(tile, TileConfig):
        raise ValueError("Expected an integer batch and TileConfig")
    return _cost(n, tile)


@lru_cache(maxsize=512)
def _cost(n, tile):
    up, down = plans(n, apes_per_apc=tile.workers)
    ms_per_cycle = LAYERS / (CLOCK_GHZ * 1e6)

    def spu(plan):
        # An optional SPU issue budget per MPU call, additional to pipeline fill/drain.
        calls = 1 + int(plan.split_k > 1)
        return tile.spu_cycles * calls * ms_per_cycle

    def multicast(width_bytes):
        # One injection of live rows per projection. No charge for zero padding.
        if tile.broadcast_gbps is None:
            return 0.0
        return n * width_bytes * LAYERS / (tile.broadcast_gbps * 1e6)

    try:
        result = TileCost(up, down, collective_cost(n, tile.collective),
                          up.cycles * ms_per_cycle, down.cycles * ms_per_cycle,
                          spu(up), spu(down), multicast(VECTOR_BYTES), multicast(2 * (FFN_WIDTH // TP)),
                          max(device_cost(n, TP)["act_ms"], tile.act_cycles * ms_per_cycle))
    except OverflowError as exc:
        raise ValueError("HPP2 tile timing exceeds numerical range") from exc
    if not math.isfinite(result.device_terms()["ffn_device_ms"]):
        raise ValueError("HPP2 tile timing exceeds numerical range")
    return result


def add_tile_options(parser, *, plan_only=False):
    group = parser.add_argument_group("HPP2 TP16 tile timing (FP16 proxy, no silicon calibration)")
    if plan_only:
        parser.set_defaults(hpp2_model="tile")
    else:
        group.add_argument("--hpp2-model", choices=("sol", "tile"), default="sol")
    group.add_argument("--hpp2-mode", choices=("c4", "c2"), help="C4 by default. C2 is experimental.")
    group.add_argument("--hpp2-spu-cycles", type=int, help="Additional cycles per GEMM / split-K MPU call")
    group.add_argument("--hpp2-act-cycles", type=int, help="Activation floor per layer in cycles")
    group.add_argument("--hpp2-broadcast-gbps", type=float, help="Optional on-die multicast injection GB/s")
    group.add_argument("--hpp2-reserve-kib", type=int, help="Additional planning reserve per APC in KiB")
    group.add_argument("--hpp2-collective", choices=("legacy", "hierarchical"),
                       help="TP16 ring (default) or SLCI / SL-LINK / SLCI")
    for flag in ("slci", "sl-link"):
        group.add_argument(f"--{flag}-gbps", type=float, help="Directional bandwidth per die in GB/s")
        group.add_argument(f"--{flag}-ns", type=float, help="Startup per exchange in ns")


def parse_tile(parser, args):
    def selected(keys, prefix=""):
        return {k: getattr(args, prefix + k) for k in keys if getattr(args, prefix + k) is not None}

    params = selected(("mode", "spu_cycles", "act_cycles", "broadcast_gbps", "reserve_kib"), "hpp2_")
    links = selected(("slci_gbps", "sl_link_gbps", "slci_ns", "sl_link_ns"))
    if args.hpp2_model == "sol":
        if params or links or args.hpp2_collective:
            parser.error("HPP2 tile options require --hpp2-model tile")
        return None
    if links and args.hpp2_collective != "hierarchical":
        parser.error("Link parameters require --hpp2-collective hierarchical")
    try:
        config = TileConfig(**params, collective=CollectiveConfig(args.hpp2_collective or "legacy", **links))
        tile_cost(32, config)
        return config
    except ValueError as exc:
        parser.error(str(exc))
