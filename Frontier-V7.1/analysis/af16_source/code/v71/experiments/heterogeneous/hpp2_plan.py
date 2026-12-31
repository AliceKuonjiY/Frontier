"""复核 TP16 分块、分片存储与时延。只算设备，不将算子速度当成整机吞吐。"""
import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path

from experiments.heterogeneous.study import write_csv
from frontier.performance.direct_m2n import WIDTHS
from frontier.performance.hpp2_gemm import TILE, candidate_plans
from frontier.performance.hpp2_placement import apc_budget
from frontier.performance.hpp2_sol import LAYERS, device_cost
from frontier.performance.hpp2_tile import (
    add_tile_options, parse_tile, tile_cost, tile_metadata,
)


def audit_cmodel(path):
    """Cross-check the two matching, data-filled C4 launches in rank_sim.jsonl."""
    raw = path.read_bytes()
    up, _ = candidate_plans(1)
    by_key = {f"r1_q{p.panels_per_ape}_k{p.k_per_ape}_g{p.split_k}_l1": p
              for p in up if p.panels_per_ape == 1}
    matched = {}
    for line in raw.decode("utf-8-sig").splitlines():
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError("Expected rank_sim JSON objects")
        key = row.get("sim_key")
        if row.get("kind") != "v4" or key not in by_key:
            continue
        plan = by_key[key]
        expected = dict(napes=4, nofill=0, conflicts=0, g=plan.split_k,
                        k=plan.k_per_ape * plan.split_k, q=1, r=1, rl=1, tiles=1,
                        gemm=plan.gemm_cycles, barrier=plan.barrier_cycles, red=plan.reduction_cycles)
        if (key in matched or any(row.get(k) != v for k, v in expected.items())
                or not str(row.get("verify")).startswith("[verify] PASS ")
                or type(row.get("ticks")) is not int or row["ticks"] < plan.cycles):
            raise ValueError(f"Invalid or inconsistent v4 reference for {key}")
        matched[key] = dict(mpu_cycles=plan.cycles, wall_ticks=row["ticks"], split_k=plan.split_k)
    if matched.keys() != by_key.keys():
        raise ValueError("Missing v4 reference for TP16 Gate/Up")
    return dict(scope="FP16 C4 Gate/Up only", sha256=sha256(raw).hexdigest(), matched=matched)


def width_row(n, tile):
    cost = tile_cost(n, tile)
    timing = cost.device_terms()
    return dict(tokens=n, padded_m=cost.up.padded_m,
                up_utilization=cost.up.utilization, down_utilization=cost.down.utilization,
                up_mpu_us=1000*cost.up_mpu_ms, down_mpu_us=1000*cost.down_mpu_ms,
                spu_us=1000*(cost.up_spu_ms + cost.down_spu_ms),
                broadcast_us=1000*(cost.up_broadcast_ms + cost.down_broadcast_ms),
                act_us=1000*cost.act_ms, ring_us=1000*cost.collective.legacy_ms,
                slci_us=1000*cost.collective.slci_ms, sl_link_us=1000*cost.collective.sl_link_ms,
                tile_ffn_us=1000*timing["ffn_device_ms"],
                sol_ffn_us=1000*device_cost(n)["ffn_device_ms"])


def report(n, slots, tile, rank_sim=None):
    if n > slots:
        raise ValueError("The selected batch exceeds the number of activation slots")
    cost = tile_cost(n, tile)
    candidates = candidate_plans(n, apes_per_apc=tile.workers)
    memory = apc_budget(slots, apes_per_apc=tile.workers, reserve_kib=tile.reserve_kib)
    result = dict(**tile_metadata(tile), layers=LAYERS, tokens=n, placement=memory,
                  panel_layout="16 paired gate and up channels per panel, local SiLU multiply",
                  storage_scope="packed FP8, per-APC byte check only, bank conflicts unverified",
                  schedule_scope="minimum MPU cycles before optional SPU or broadcast costs",
                  selected=dict(up=asdict(cost.up), down=asdict(cost.down)),
                  cycles_per_layer={group[0].projection: {
                      f"split_k_{p.split_k}": p.cycles for p in group} for group in candidates},
                  collective_per_step=asdict(cost.collective), step=width_row(n, tile))
    if rank_sim is not None:
        result["reference_audit_c4"] = audit_cmodel(rank_sim)
    return result


def save(dest, result, tile):
    budget = apc_budget(result["placement"]["slots"], apes_per_apc=tile.workers,
                        reserve_kib=tile.reserve_kib, details=True)
    schedule = []
    for row in budget["layers"]:
        # Prepack matching gate/up columns on the same APC. The down input
        # still requires distribution of the 608 post-SiLU channels.
        pair = out = 0
        for i, (u, d) in enumerate(zip(row["up_panels"], row["down_panels"])):
            schedule.append(dict(layer=row["layer"], apc=i, up_panels=u, down_panels=d,
                                 gate_up_pair_start=pair, gate_up_pair_count=u*TILE//2,
                                 down_column_start=out, down_column_count=d*TILE))
            pair += u*TILE//2
            out += d*TILE
    widths = [dict(width_row(n, tile), fits_slots=n <= budget["slots"]) for n in WIDTHS]
    dest.mkdir(parents=True)
    (dest / "plan.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    write_csv(dest / "widths.csv", widths)
    write_csv(dest / "apcs.csv", budget["apcs"])
    write_csv(dest / "placement.csv", schedule)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python run.py hpp2-plan", description=__doc__)
    parser.add_argument("--tokens", type=int, default=1, help="单 A 副本的活跃批宽，范围 1 到 32")
    parser.add_argument("--slots", type=int, default=64, help="所有 A 副本合计激活槽，范围 1 到 96")
    parser.add_argument("--rank-sim", type=Path, help="可选上游 rank_sim.jsonl，复核 C4 Gate/Up")
    parser.add_argument("--output", type=Path, help="新目录，保存全部批宽、APC 与逐层分配表")
    add_tile_options(parser, plan_only=True)
    args = parser.parse_args(argv)
    tile = parse_tile(parser, args)
    try:
        result = report(args.tokens, args.slots, tile, args.rank_sim)
        if args.output:
            save(args.output, result, tile)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))
