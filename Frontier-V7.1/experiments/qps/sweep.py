"""Paired, finite Poisson traces for the 16-card P4/A4/F8 experiment.

One unit-rate process per seed is rescaled across offered rates. Every device
and efficiency scenario in a cell sees the same arrivals and replica IDs.
"""
import json
import math
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from statistics import median

from frontier.engine.arrivals import arrivals, unit_arrivals
from frontier.engine.engine import Engine, PROMPT
from frontier.performance.hpp2_sol import DEFAULT_SOL, SOLConfig

from experiments.heterogeneous import ideal, study
from experiments.heterogeneous.model import LAYERS, OUTPUT, ROOT, SOL, WIDTHS

RATES = tuple(sorted((*range(50, 301, 10), 75, 125)))
SEEDS = (42, 43, 44)
SENSITIVITY_RATES = (200, 250)
BASE = {"h200": None, "hpp2_ideal": DEFAULT_SOL}
SENSITIVITY = {
    **{f"hpp2_eff{pct}": SOLConfig(compute_efficiency=pct/100, memory_efficiency=pct/100)
       for pct in (80, 60, 40)},
    "hpp2_serial": SOLConfig(overlap=0.0),
}


def _run(scenario, sol, seed, qps, inputs):
    group = "hpp2" if sol is not None else "h200"
    engine = Engine.for_af16(group, *ideal.FIXED, sol=sol if sol is not None else DEFAULT_SOL)
    result = engine.run(inputs)
    m, t = result["metrics"], result["totals"]
    key = dict(scenario=scenario, qps=qps, seed=seed)
    widths = []
    for n in WIDTHS:
        steps = engine.width_counts[n]
        cost = engine.costs[n]
        widths.append(dict(**key, width=n, da_steps=steps, ffn_layer_calls=steps*LAYERS,
                           decode_tokens=n*steps, ffn_device_ms_per_step=cost["ffn_device_ms"],
                           attention_ms_per_step=cost["attention_ms"], wire_ms_per_step=cost["wire_ms"]))
    if (sum(r["da_steps"] for r in widths) != t["da_batch_steps"]
            or sum(r["ffn_layer_calls"] for r in widths) != t["f_layer_calls"]
            or sum(r["decode_tokens"] for r in widths) != len(inputs)*OUTPUT
            or any(not math.isclose(sum(r["da_steps"]*r[name+"_per_step"] for r in widths), t[name])
                   for name in ("ffn_device_ms", "attention_ms", "wire_ms"))):
        raise RuntimeError(f"Width accounting mismatch in {key}")
    band = [r for r in widths if 17 <= r["width"] <= 24]
    jobs = result["requests"]
    if [(j["arrival_ms"], j["p"], j["d"]) for j in jobs] != inputs:
        raise RuntimeError(f"Arrival or route changed in {key}")
    span = inputs[-1][0] - inputs[0][0]
    row = dict(
        **key, group=group, requests=len(jobs), f_tp=engine.f_tp, f_replicas=len(engine.slots),
        arrival_span_ms=span, realized_qps=1000*(len(jobs)-1)/span,
        duration_ms=m["duration_ms"], drain_ms=m["duration_ms"]-span,
        tps=m["tps"], tps_card=m["tps"]/sum(ideal.FIXED), tps_user=m["tps_per_user"],
        ttft_ms=m["ttft"], tpot_ms=m["tpot"], e2e_ms=m["e2e"],
        mean_width=t["decode_tokens"]/t["da_batch_steps"],
        fraction_steps_17_24=sum(r["da_steps"] for r in band)/t["da_batch_steps"],
        fraction_tokens_17_24=sum(r["decode_tokens"] for r in band)/t["decode_tokens"],
        **engine.residency, **t,
    )
    return row, widths, [dict(**key, **j) for j in jobs]


def summarize(rounds):
    """Per-rate medians and seed ranges, followed by within-scenario dominance."""
    cells = defaultdict(list)
    for row in rounds:
        cells[row["scenario"], row["qps"]].append(row)
    by_scenario = defaultdict(list)
    for (scenario, qps), rows in cells.items():
        record = dict(scenario=scenario, qps=qps, seeds=len(rows))
        for metric in ("tps", "tps_card", "tps_user", "ttft_ms", "tpot_ms", "e2e_ms",
                       "realized_qps", "duration_ms", "drain_ms", "mean_width",
                       "fraction_steps_17_24", "fraction_tokens_17_24", "attention_ms",
                       "ffn_device_ms", "wire_ms", "df_queue_ms"):
            values = [r[metric] for r in rows]
            record[metric] = median(values)
            record[metric+"_min"] = min(values)
            record[metric+"_max"] = max(values)
        by_scenario[scenario].append(record)
    summary = []
    for records in by_scenario.values():
        best = study.frontier(records)
        for row in records:
            summary.append(dict(row, group_frontier=study.xy(row) in best))
    return summary


def sweep(folder, rates=RATES, seeds=SEEDS, count=128, sensitivity_rates=SENSITIVITY_RATES, *, sol=DEFAULT_SOL):
    """Write a new, replayable result set. Inputs are frozen before scheduling."""
    if not rates or not seeds:
        raise ValueError("Specify at least one rate and seed")
    for choices in (rates, seeds, sensitivity_rates):
        if len(set(choices)) != len(choices):
            raise ValueError("Duplicate QPS or seeds would bias the sweep")
    samples = {seed: unit_arrivals(seed, count) for seed in seeds}
    for rate in (*rates, *sensitivity_rates):
        arrivals((0.0, 1.0), rate)
    rates = sorted(rates)
    extra = sorted(set(rates).intersection(sensitivity_rates))
    scenarios = dict(BASE)
    if sol != DEFAULT_SOL:
        scenarios["hpp2_custom"] = sol
    if extra:
        scenarios.update({k: v for k, v in SENSITIVITY.items() if v != sol})
    profile = study.verify_profile()
    config = ideal.specification()
    config["baseline_sol"] = config.pop("sol")
    config["reference_audit"] = profile["sol_audit"]
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    traces, rounds, widths, requests = [], [], [], []
    for seed, times in samples.items():
        for rate in rates:
            inputs = arrivals(times, rate)
            traces.extend(dict(qps=rate, seed=seed, seq=i, arrival_ms=t, p=p, d=d)
                          for i, (t, p, d) in enumerate(inputs))
            for scenario, sol in scenarios.items():
                if scenario in SENSITIVITY and rate not in extra:
                    continue
                row, bins, jobs = _run(scenario, sol, seed, rate, inputs)
                rounds.append(row)
                widths.extend(bins)
                requests.extend(jobs)
        print(f"Seed {seed} complete, {len(rounds)} runs", flush=True)
    summary = summarize(rounds)
    for name, data in (("arrivals", traces), ("requests", requests), ("rounds", rounds),
                       ("widths", widths), ("summary", summary),
                       ("group_frontier", [r for r in summary if r["group_frontier"]])):
        study.write_csv(folder / f"{name}.csv", data)
    from experiments.inputs import study_inputs
    sources = [SOL, *study_inputs("qps", "concurrency", "heterogeneous", "pareto"),
               *(ROOT / name for name in profile["input_sha256"]),
               *(ROOT / name for name in ideal.NATIVE_INPUTS)]
    config.update(
        workload="Finite Poisson experiment, simulated; not the AI Lab trace or steady-state capacity",
        splits={group: [ideal.FIXED] for group in ("h200", "hpp2")}, cards=sum(ideal.FIXED),
        model="Qwen3-4B", prompt_tokens=PROMPT, output_tokens=OUTPUT, requests=count,
        kv_profile="cross", p_tp=2, a_tp=2, routing="p = d = seq % 2; replica IDs start at 0",
        arrivals="First at 0 ms, then random.Random(seed).expovariate(1) * 1000/QPS, no clipping",
        qps=rates, seeds=list(seeds), sensitivity_qps=extra,
        scenarios={k: asdict(v) if v is not None else None for k, v in scenarios.items()},
        metrics={
            "tps": "requests * output_tokens / seconds from first arrival to final end",
            "tps_card": "tps / 16 including P cards", "tps_user": "1000 / mean request TPOT in ms",
            "realized_qps": "(requests - 1) / elapsed seconds between first and last arrival",
            "drain_ms": "final end minus last arrival; includes service and queueing",
            "widths": "DA steps at actual unpadded width; each step issues 36 FFN layer calls",
            "work": "Summed service times in rounds.csv can overlap across replicas",
            "summary": "Median of each metric across seeds; min/max show the observed seed range",
            "group_frontier": "Maximize median tps and median tps_user within each scenario's tested QPS",
        },
        runs=len(rounds), inputs={p.relative_to(ROOT).as_posix(): study.digest(p) for p in sorted(sources)},
        outputs={p.name: study.digest(p) for p in sorted(folder.glob("*.csv"))},
    )
    (folder / "manifest.json").write_text(json.dumps(config, allow_nan=False, indent=2)+"\n", encoding="utf-8")
