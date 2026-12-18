"""Opt-in 8-chip HPP2 study. Verified SRAM admission and V7.1 service times.

Every DA can have one outstanding batch. Reserve live BF16 buffers for all
of them on each TP16 rank, including batches waiting for the shared FFN.
There is no fallback to host memory or weight streaming when admission fails.
"""
import json
import math

from frontier.performance.residency import MIB, NATIVE_INPUTS, admission, capacity
from frontier.performance.hpp2_sol import DEFAULT_SOL
from frontier.performance.sol_options import sol_metadata

from . import study
from experiments.concurrency.sweep import comparisons, grid, simulate
from .model import (BANDWIDTH, CONCURRENCY, GROUPS, HOP_US, LAYERS, OUTPUT, ROOT, SOL,
                    SPLITS, VECTOR_BYTES, WIDTHS, f_pool, timed_point)

HPP2_SPLITS = tuple(s for s in SPLITS if s[2] == 8)
FIXED = (4, 4, 8)
SUBSETS = ("", "paired_f8", "fixed_p4a4f8")
SCENARIO = "qwen3_4b_tp16_resident_fp8_bf16_direct_m2n"


def point(group, p, a, f, c, *, sol=DEFAULT_SOL):
    return timed_point(group, p, a, f, c, sol=sol, diagnostic=False)


def keys():
    yield from grid(SPLITS, HPP2_SPLITS)


def validate(rows):
    ids = set()
    for r in rows:
        key = tuple(r[k] for k in ("group", "p", "a", "f", "c"))
        ids.add(key)
        g, p, a, f, c = key
        expected = capacity(*key)
        if (any(r[k] != v for k, v in expected.items()) or not r["fits_170"]
                or not 1 <= r["max_width"] <= max(WIDTHS)
                or (r["f_tp"], r["f_replicas"]) != f_pool(g, f)
                or r["kv_profile"] != "cross" or r["d"] != a+f
                or r["bandwidth_GBps"] != BANDWIDTH or r["hop_us"] != HOP_US
                or r["decode_tokens"] != c*OUTPUT
                or r["m2n_bytes"] != c*OUTPUT*2*LAYERS*VECTOR_BYTES
                or r["hops"] != 2*LAYERS*r["da_batch_steps"]
                or r["f_layer_calls"] != LAYERS*r["da_batch_steps"]
                or (g == "hpp2" and not math.isclose(
                    r["ffn_device_ms"], r["hpp2_compute_ms"] + r["hpp2_reduce_ms"]))
                or (g == "h200" and (r["hpp2_compute_ms"] or r["hpp2_reduce_ms"]
                                    or r["ffn_device_ms"] != r["gpu_ffn_ms"]))
                or not math.isclose(r["wire_ms"], r["m2n_bytes"]/(BANDWIDTH*1e6))
                or not math.isclose(r["tps_user"], 1000/r["tpot_ms"])
                or not math.isclose(r["tps"], c*OUTPUT*1000/r["duration_ms"])
                or any(r[k] for k in ("weight_stream_ms", "pcie_activation_ms", "startup_ms", "endpoint_ms"))):
            raise ValueError(f"Incorrect residency, M2N or throughput accounting for {key}")
    if len(ids) != len(rows) or ids != set(keys()) or study.mark(rows) != rows:
        raise ValueError("Invalid population or Pareto flags")


def subset(rows, name):
    if name not in SUBSETS:
        raise ValueError("Unknown AF16 view")
    if name == "paired_f8":
        rows = [r for r in rows if r["f"] == 8]
    if name == "fixed_p4a4f8":
        rows = [r for r in rows if (r["p"], r["a"], r["f"]) == FIXED]
    return study.mark(rows)


def specification(sol=DEFAULT_SOL):
    memory, act = admission()
    return dict(scenario=SCENARIO, ideal=True, hpp2_chips=8, dies_per_chip=2,
                splits={"h200": SPLITS, "hpp2": HPP2_SPLITS}, f_placement="H200 TP2 or HPP2 TP16 x 1",
                hpp2="36 FP8 FFN layers resident, BF16 activations on chip, no host fallback",
                native_memory_guard="diagnostic: SCALE reservation retained, extra planning overhead waived",
                physical_mib_per_die=memory.nominal_memory_bytes/MIB,
                scale_reserved_mib_per_die=(memory.nominal_memory_bytes-memory.usable_memory_bytes)/MIB,
                usable_mib_per_die=memory.usable_memory_bytes/MIB,
                planning_mib_per_die=memory.planning_overhead_bytes/MIB,
                resident_weight_bytes_per_die=memory.resident_weight_bytes,
                activation_bytes_per_token_per_die=act.activation_bytes_per_token,
                activation_breakdown_bytes=act.tensor_breakdown_bytes_per_token,
                allocation="min(C, 32 * number of A replicas) token slots per die, reused across layers",
                weight_stream_layers=0, pcie_activation=False, endpoints=False, protocol="Direct M2N",
                direction_GBps_per_a_replica=BANDWIDTH, startup_us_per_hop=HOP_US,
                layers=LAYERS, vector_bytes=VECTOR_BYTES, service_engine="Frontier Trace V7.1 AF16",
                **sol_metadata(sol))


def sweep(folder, *, sol=DEFAULT_SOL):
    config = specification(sol)
    (folder / "scenario.json").write_text(json.dumps(config, indent=2)+"\n", encoding="utf-8")
    rows = simulate(keys(), point, sol)
    full = study.mark(rows)
    validate(full)
    for name in SUBSETS:
        view = subset(full, name)
        study.tabulate(view, folder / name, fit_key="fits_170")
        comparisons(view, folder / name)
    study.write_csv(folder / "sram.csv", [
        {k:v for k,v in r.items() if k in ("p", "a", "f", "c", "max_width", "fits_170")
         or k.startswith("hpp2_")} for r in full if r["group"] == "hpp2"])


def render(folder, *, sol=DEFAULT_SOL):
    from experiments.pareto.chart import draw
    from experiments.pareto.explorer import render as html
    config = json.loads((folder / "scenario.json").read_bytes())
    if config != json.loads(json.dumps(specification(sol))):
        raise ValueError("Expected the resident 8-chip AF16 study")
    full = study.read_points(folder / "points.csv")
    validate(full)
    for name in SUBSETS:
        dest = folder / name
        rows = study.read_points(dest / "points.csv")
        if rows != subset(full, name):
            raise ValueError(f"Inconsistent subset {name}")
        meta = dict(study.meta_for(name == "paired_f8", sol), ideal=True, fixed=name == "fixed_p4a4f8")
        draw(rows, dest, meta)
        html(rows, dest / "explorer.html", meta)


def manifest(folder, reference=None, *, sol=DEFAULT_SOL):
    study.manifest(folder, reference, settings=specification(sol), sol=sol,
                   extra_inputs=[ROOT / name for name in NATIVE_INPUTS])
