"""Construct a 36-layer, per-APC FP8 weight placement for the TP16 tile model.

GEMM groups stay within one APC. The two projections run in sequence, so their
private A/C buffers and scratch share the same space. This is a byte budget:
it assumes in-place FP8 reads, evenly striped service buffers and no additional
FP16 expansion buffer. It does not prove a conflict-free physical bank layout.
"""
from dataclasses import dataclass
from functools import lru_cache
from heapq import heapify, heappop, heappush

from .hpp2_gemm import APCS_PER_DIE, TILE, plans
from .hpp2_sol import LAYERS


@dataclass(frozen=True)
class Placement:
    """Immutable counts indexed by [layer][APC], with per-APC byte totals."""

    heavy_apcs: int
    up_panels: tuple[tuple[int, ...], ...]
    down_panels: tuple[tuple[int, ...], ...]
    weight_bytes: tuple[int, ...]
    workspace_bytes: tuple[int, ...]

    @property
    def peak_bytes(self):
        return max(w + s for w, s in zip(self.weight_bytes, self.workspace_bytes))


def _down_counts(base_bytes, down):
    """Assign equal-size FP8 groups to the lightest eligible APC."""
    cap = LAYERS * (down.apes_per_apc // down.split_k)
    group_bytes = down.panels_per_ape * TILE * down.k_per_ape * down.split_k
    heap = [(size, i) for i, size in enumerate(base_bytes)]
    heapify(heap)
    counts = [0] * APCS_PER_DIE
    for _ in range(LAYERS * (down.panels // down.panels_per_ape)):
        if not heap:
            raise ValueError("HPP2 down projection exceeds local APE capacity")
        size, i = heappop(heap)
        counts[i] += 1
        if counts[i] < cap:
            heappush(heap, (size + group_bytes, i))
    return counts


def _candidate(heavy, up, down):
    # One up panel everywhere, then rotate the extra panels among the
    # selected APCs across layers. Each such APC gets at most one extra.
    extra = up.panels - APCS_PER_DIE
    up_rows = []
    for layer in range(LAYERS):
        row = [1] * APCS_PER_DIE
        for j in range(extra):
            row[(layer * extra + j) % heavy] += 1
        up_rows.append(tuple(row))

    up_bytes, workspace = [], []
    for column in zip(*up_rows):
        up_bytes.append(sum(column) * TILE * up.k_per_ape * up.split_k)
        workspace.append(max(max(column) * up.split_k * up.workspace_bytes_per_ape,
                             down.apes_per_apc * down.workspace_bytes_per_ape))

    # Serialize each APC's group quota into a cyclic sequence of layers.
    # Every layer gets exactly the same total. Per APC, its layer counts
    # differ by at most one, so a cap of LAYERS * groups_per_APC suffices.
    quotas = _down_counts([w + s for w, s in zip(up_bytes, workspace)], down)
    down_rows = [[0] * APCS_PER_DIE for _ in range(LAYERS)]
    cursor = 0
    for apc, count in enumerate(quotas):
        for _ in range(count):
            down_rows[cursor][apc] += down.panels_per_ape
            cursor = (cursor + 1) % LAYERS

    for rows, plan in ((up_rows, up), (down_rows, down)):
        limit = plan.apes_per_apc // plan.split_k * plan.panels_per_ape
        for row in rows:
            if sum(row) != plan.panels or max(row) > limit:
                raise ValueError(f"Invalid per-layer HPP2 {plan.projection} assignment")
    down_panel_bytes = TILE * down.k_per_ape * down.split_k
    weights = tuple(w + sum(column) * down_panel_bytes
                    for w, column in zip(up_bytes, zip(*down_rows)))
    return Placement(heavy, tuple(up_rows), tuple(map(tuple, down_rows)), weights, tuple(workspace))


@lru_cache(maxsize=2, typed=True)
def placement(apes_per_apc):
    """Minimize worst-case APC bytes over the rotating up-panel schedules.

    Prefer fewer heavy APCs on a tie to reduce total workspace. All widths
    1..32 use the same padded M and therefore the same resident placement.
    """
    up, down = plans(TILE, apes_per_apc=apes_per_apc)
    extra = up.panels - APCS_PER_DIE
    if (not 0 < extra <= APCS_PER_DIE or up.panels_per_ape != 1
            or down.panels % down.panels_per_ape):
        raise ValueError("Unsupported HPP2 TP16 panel geometry")
    return min((_candidate(h, up, down) for h in range(extra, APCS_PER_DIE + 1)),
               key=lambda p: (p.peak_bytes, p.heavy_apcs))


def _busy(rows):
    counts = [sum(count > 0 for count in layer) for layer in rows]
    return dict(min=min(counts), max=max(counts))


def apc_budget(slots, *, apes_per_apc=4, reserve_kib=0, details=False):
    """Check each APC against the V7.1 device budget, in exact bytes.

    slots counts simultaneous service buffers across all attention replicas.
    reserve_kib is extra space withheld on each APC. Detailed tables use
    zero-based indices and count 32-column panels, including both C2 panels
    of a down group. Returned containers never share mutable cached state.
    """
    from .residency import admission

    if type(slots) is not int or not 1 <= slots <= 96:
        raise ValueError("Expected 1..96 HPP2 activation slots")
    if type(reserve_kib) is not int or reserve_kib < 0:
        raise ValueError("Expected nonnegative integer reserve_kib per APC")
    if type(details) is not bool:
        raise ValueError("Expected boolean details")
    up, down = plans(TILE, apes_per_apc=apes_per_apc)
    layout = placement(apes_per_apc)
    memory, activations = admission()
    usable, remainder = divmod(memory.usable_memory_bytes, APCS_PER_DIE)
    per_slot, tail = divmod(activations.activation_bytes_per_token, APCS_PER_DIE)
    if remainder or tail or sum(layout.weight_bytes) != memory.resident_weight_bytes:
        raise ValueError("HPP2 APC placement disagrees with the TP16 SRAM contract")
    live = per_slot * slots
    reserve = reserve_kib * 1024
    free = [usable - w - s - live - reserve
            for w, s in zip(layout.weight_bytes, layout.workspace_bytes)]
    if min(free) < 0:
        raise ValueError(f"HPP2 APC {free.index(min(free))} exceeds SRAM by {-min(free)} bytes")

    result = dict(
        slots=slots, apes_per_apc=apes_per_apc, heavy_apcs=layout.heavy_apcs,
        usable_bytes_per_apc=usable, min_free_bytes_per_apc=min(free),
        weight_bytes_per_die=sum(layout.weight_bytes), activation_bytes_per_die=live * APCS_PER_DIE,
        workspace_bytes_per_die=sum(layout.workspace_bytes),
        reserve_bytes_per_die=reserve * APCS_PER_DIE, free_bytes_per_die=sum(free),
        compact_busy_apcs_up=up.busy_apcs, compact_busy_apcs_down=down.busy_apcs,
        placed_busy_apcs_up=_busy(layout.up_panels), placed_busy_apcs_down=_busy(layout.down_panels),
    )
    if details:
        result["layers"] = [
            dict(layer=i, up_panels=list(u), down_panels=list(d))
            for i, (u, d) in enumerate(zip(layout.up_panels, layout.down_panels))
        ]
        result["apcs"] = [
            dict(apc=i, weight_bytes=w, workspace_bytes=s, activation_bytes=live,
                 reserve_bytes=reserve, free_bytes=f)
            for i, (w, s, f) in enumerate(zip(layout.weight_bytes, layout.workspace_bytes, free))
        ]
    return result
