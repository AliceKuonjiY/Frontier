"""Local TP16 GEMM schedules for a Qwen3-4B decode step on one HPP2 die.

The FP16 kernel model follows slang-lpu e653d56, gemm4scale_sram documents
12 and 16 (cmodel timing, not silicon). One row of 32x32 tiles is sufficient
for AF16. We charge the slowest APE, including its APC-local reduction.
SPU wall overhead, FP8 conversion, activation and TP communication are outside
this model. C2 extrapolates the C4 timings with only two APEs per APC available.
"""
from dataclasses import dataclass
from functools import lru_cache

from .hpp2_sol import FFN_WIDTH, HIDDEN


TILE = 32
APCS_PER_DIE = 32
APES_PER_APC = 4
_SHARD = FFN_WIDTH // 16
_TILE_BYTES = TILE**2 * 4  # FP32 partial
_DM_BYTES = 256 * 1024
_BANK0_FREE = _DM_BYTES - 176 * 1024
_LAUNCH = 109
_BARRIER = 111
_DIE_FLOPS_PER_CYCLE = APCS_PER_DIE * APES_PER_APC * 2 * TILE**2


@dataclass(frozen=True)
class GemmPlan:
    """A single projection. Per-APE quantities refer to its busiest worker.

    busy_apcs is the minimum for a tightly packed schedule. Spreading those
    same K groups across more APCs to place the resident weights is allowed
    as long as each group stays together and the per-APE load does not grow.
    weight_bytes_per_ape describes a local FP16 panel, not stored FP8 bytes.
    """

    projection: str
    tokens: int
    padded_m: int
    panels: int
    split_k: int
    k_per_ape: int
    panels_per_ape: int
    apes_per_apc: int
    busy_apcs: int
    busy_apes: int
    weight_bytes_per_ape: int
    workspace_bytes_per_ape: int
    full_dms_per_ape: int
    tensor_cycles: int
    launch_cycles: int
    gemm_cycles: int
    barrier_cycles: int
    reduction_cycles: int
    cycles: int
    utilization: float


def _ceil_div(size, capacity):
    return (size + capacity - 1) // capacity


def _full_dms(a, b, output):
    """Minimum whole DMs needed in addition to an APE's Bank0 fragment.

    A and B cannot share a DM. Give the fragment to one of them and
    use any remaining space in the whole DMs for C and extra scratch.
    The two lower bounds (disjoint inputs and total bytes) suffice because
    the output can span the unused parts of both sets of DMs.
    """
    def required(first, other):
        remaining = max(0, first - _BANK0_FREE)
        inputs = _ceil_div(remaining, _DM_BYTES) + _ceil_div(other, _DM_BYTES)
        total = _ceil_div(remaining + other + output, _DM_BYTES)
        return max(inputs, total)

    return min(required(a, b), required(b, a))


def _projection(name, tokens, columns, k, workers):
    panels = columns // TILE
    candidates = []
    for split in (1, 2, 4):
        # Each K group fits wholly inside one APC. No inter-APC reduction.
        if workers % split or k % (16 * split) or k // split < 64:
            continue
        depth = k // split
        groups_per_apc = workers // split
        # Larger per-group loads only increase cycles and required storage.
        # For each split, keep the minimum worst-case load and pack tightly.
        load = _ceil_div(panels, APCS_PER_DIE * groups_per_apc)
        groups = _ceil_div(panels, load)
        a_bytes = TILE * depth * 2
        b_bytes = load * TILE * depth * 2
        output = load * _TILE_BYTES
        if split == 2:
            # Pairwise sum reuses A. Four-way reduction below is in-place.
            output += max(0, output - a_bytes)
        dms = _full_dms(a_bytes, b_bytes, output)
        if dms > 5:
            continue

        tensor = load * depth
        barrier = _BARRIER if split > 1 else 0
        # One 64 B line/cycle for a pair. Four-way in-place sums need
        # three cycles/line. The fixed terms are per reduction, not per tile.
        lines = load * _TILE_BYTES // 64
        reduction = {1: 0, 2: lines + 25, 4: 3 * lines + 114}[split]
        cycles = tensor + _LAUNCH + barrier + reduction
        useful = 2 * tokens * columns * k
        candidates.append(GemmPlan(
            projection=name, tokens=tokens, padded_m=TILE, panels=panels,
            split_k=split, k_per_ape=depth, panels_per_ape=load,
            apes_per_apc=workers, busy_apcs=_ceil_div(groups, groups_per_apc),
            busy_apes=groups * split, weight_bytes_per_ape=b_bytes,
            workspace_bytes_per_ape=a_bytes + output, full_dms_per_ape=dms,
            tensor_cycles=tensor, launch_cycles=_LAUNCH, gemm_cycles=tensor + _LAUNCH,
            barrier_cycles=barrier, reduction_cycles=reduction, cycles=cycles,
            utilization=useful / (cycles * _DIE_FLOPS_PER_CYCLE),
        ))
    if not candidates:
        raise ValueError(f"No local HPP2 GEMM schedule fits for {name}")
    return tuple(sorted(candidates, key=lambda p: (p.cycles, p.split_k)))


@lru_cache(maxsize=2 * TILE)
def _search(tokens, workers):
    return (_projection("up", tokens, 2 * _SHARD, HIDDEN, workers),
            _projection("down", tokens, HIDDEN, _SHARD, workers))


def candidate_plans(n, *, apes_per_apc=4):
    """Fastest uniform plan for each feasible K split, sorted by cycles.

    Returns (gate_up_candidates, down_candidates). The local FP16 working
    set check here cannot by itself establish 36-layer FP8 residency.
    """
    if type(n) is not int or not 1 <= n <= TILE:
        raise ValueError("Expected an HPP2 GEMM token count in 1..32")
    if type(apes_per_apc) is not int or apes_per_apc not in (2, 4):
        raise ValueError("Expected apes_per_apc=2 (C2) or 4 (C4)")
    return _search(n, apes_per_apc)


def plans(n, *, apes_per_apc=4) -> tuple[GemmPlan, GemmPlan]:
    """Return the minimum-cycle gate/up and down projections, respectively."""
    up, down = candidate_plans(n, apes_per_apc=apes_per_apc)
    return up[0], down[0]
