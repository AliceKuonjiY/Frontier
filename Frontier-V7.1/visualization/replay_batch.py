"""Explicit batch-width sensitivity checks on isolated Engine instances.

Only the control runs change FFN timing. They never change the active width,
request arrival times, M2N traffic, GPU calibration or the shared SOL model.
"""
import argparse
import csv
import hashlib
import json
import math
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean, median

MODES = ("v71", "ops20_30", "ffn20_30", "high_only")
METRICS = ("tps", "e2e_ms", "ttft_ms", "tpot_ms", "p95_e2e_ms", "duration_ms")
OPS = ("hpp2_up_ms", "hpp2_act_ms", "hpp2_down_ms", "hpp2_compute_ms")


def init(root):
    for x in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[x] = "1"
    sys.dont_write_bytecode = True
    if not sys.path or sys.path[0] != str(root):
        sys.path.insert(0, str(root))


def pct(values, q):
    a = sorted(values)
    return a[math.ceil(q * len(a)) - 1]


def dump(out, name, rows):
    with (out / (name + ".csv")).open("x", encoding="utf-8-sig", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def read(p):
    with p.open(encoding="utf-8-sig", newline="") as fp:
        return list(csv.DictReader(fp))


def mapped(n, mode):
    if mode == "v71":
        return n
    if 18 <= n <= 25 and mode != "high_only":
        return 20
    if 26 <= n <= 30:
        return 30
    return n


def experiment(mode, *, keep_details=False):
    from frontier.engine.engine import Engine
    from frontier.performance.hpp2_sol import device_cost

    if mode not in MODES:
        raise ValueError(f"Unknown timing mode: {mode}")
    e = Engine.for_af16("hpp2", 4, 4, 8, keep_steps=True, keep_details=keep_details)
    base = e.costs
    # All scenarios keep the unpadded active count, H200 graph, link bytes,
    # service order and buffer sizes. Change only selected device timing terms.
    for n, original in base.items():
        assert original["batch_tokens"] == n
        assert original["ffn_device_ms"] == device_cost(n, 16)["ffn_device_ms"]
        assert original["bytes_per_hop"] == n * 5120
    if mode == "v71":
        return e
    e.costs = {n: dict(row) for n, row in base.items()}
    for n, item in e.costs.items():
        m = mapped(n, mode)
        if m == n:
            continue
        ref = base[m]
        for k in OPS:
            item[k] = ref[k]
        if mode != "ops20_30":
            item["hpp2_reduce_ms"] = ref["hpp2_reduce_ms"]
        item["ffn_device_ms"] = item["hpp2_compute_ms"] + item["hpp2_reduce_ms"]
        item["total_ms"] = (
            item["attention_ms"] + item["ffn_device_ms"] + item["wire_ms"] + item["startup_ms"]
        )
        for k, v in item.items():
            if k not in (*OPS, "ffn_device_ms", "hpp2_reduce_ms", "total_ms"):
                assert v == base[n][k]
    return e


def widths():
    rows = []
    for mode in MODES:
        engine = experiment(mode)
        for n, item in engine.costs.items():
            row = dict(
                mode=mode,
                active=n,
                operator_width=mapped(n, mode),
                reduce_width=n if mode == "ops20_30" else mapped(n, mode),
                h200_graph=item["graph_width"],
            )
            for k in ("attention", "hpp2_compute", "hpp2_reduce", "ffn_device", "wire", "total"):
                row[k + "_us"] = item[k + "_ms"] * 1000
            row["no_contention_cycle_us"] = 1000 * engine.performance.cycle("2", n, item["total_ms"])
            rows.append(row)
    return rows


def one(case):
    from frontier.performance.residency import capacity
    from frontier.engine.arrivals import arrivals, burst, unit_arrivals

    kind, rate, seed, c = case
    memory = capacity("hpp2", 4, 4, 8, c)
    assert memory["fits_170"] and memory["streamed_ffn_layers"] == 0
    inputs = arrivals(unit_arrivals(seed, c), rate) if kind == "poisson" else burst(c, 2, 2)
    rows = []
    all_jobs = []
    sample = []
    for mode in MODES:
        engine = experiment(mode)
        result = engine.run(inputs)
        met, t, jobs = result["metrics"], result["totals"], result["requests"]
        assert [(j["arrival_ms"], j["p"], j["d"]) for j in jobs] == inputs
        assert all(
            abs(j["e2e"] - j["ttft"] - 63 * j["tpot"] - engine.performance.close_ms) < 1e-8
            for j in jobs
        )
        steps = [s for s in result["steps"] if s["stage"] == "attention_ffn"]
        counts = Counter(len(s["requests"]) for s in steps)
        assert counts == engine.width_counts and sum(counts.values()) == t["da_batch_steps"]
        assert math.isclose(
            sum(engine.costs[n]["ffn_device_ms"] * k for n, k in counts.items()), t["ffn_device_ms"]
        )
        assert not (t["pcie_activation_ms"] or t["weight_stream_ms"])
        if mode == "v71":
            orig = jobs
            origsteps = [len(s["requests"]) for s in steps]
        ids = dict(workload=kind, qps=rate, seed=seed, requests=c, mode=mode)
        if (kind == "poisson" and rate in (200, 250) and seed in (42, 43, 44)) or (
            kind == "burst" and c in (50, 52)
        ):
            for seq, s in enumerate(steps):
                n = len(s["requests"])
                sample.append(
                    dict(
                        **ids,
                        step=seq,
                        worker=s["worker"],
                        active=n,
                        operator_width=mapped(n, mode),
                        ffn_device_us=1000 * engine.costs[n]["ffn_device_ms"],
                        start_ms=s["start_ms"],
                        end_ms=s["end_ms"],
                    )
                )
        dreq = [j["e2e"] - b["e2e"] for j, b in zip(jobs, orig)]
        for j, d in zip(jobs, dreq):
            all_jobs.append(
                dict(
                    **ids,
                    seq=j["seq"],
                    arrival_ms=j["arrival_ms"],
                    p=j["p"],
                    a=j["d"],
                    ttft_ms=j["ttft"],
                    tpot_ms=j["tpot"],
                    e2e_ms=j["e2e"],
                    delta_e2e_ms=d,
                )
            )
        row = dict(
            **ids,
            tps=met["tps"],
            e2e_ms=met["e2e"],
            ttft_ms=met["ttft"],
            tpot_ms=met["tpot"],
            p95_e2e_ms=pct([j["e2e"] for j in jobs], 0.95),
            duration_ms=met["duration_ms"],
            ffn_device_ms=t["ffn_device_ms"],
            df_queue_ms=t["df_queue_ms"],
            wire_ms=t["wire_ms"],
            attention_ms=t["attention_ms"],
            close_ms=engine.performance.close_ms,
            da_steps=len(steps),
            steps_18_25=sum(counts[n] for n in range(18, 26)),
            steps_26_29=sum(counts[n] for n in range(26, 30)),
            mean_abs_request_delta_ms=mean(abs(d) for d in dreq),
            max_abs_request_delta_ms=max(abs(d) for d in dreq),
            width_sequence_changed=origsteps != [len(s["requests"]) for s in steps],
            **{"n" + str(n): counts[n] for n in range(1, 33)},
        )
        for k in METRICS:
            base = rows[0][k] if rows else row[k]
            row["delta_" + k] = row[k] - base
            row["pct_" + k] = 100 * (row[k] / base - 1)
        assert abs(row["delta_e2e_ms"] - mean(dreq)) < 1e-8
        if mode != "v71" and all(mapped(n, mode) == n for n in origsteps):
            assert all(row["delta_" + k] == 0 for k in METRICS)
        rows.append(row)
    return rows, all_jobs, sample


def summaries(rows, rate_list):
    result = []
    for rate in rate_list:
        for mode in MODES:
            for subset, seeds in [("reference3", range(42, 45)), ("expanded", range(42, 92))]:
                group = [
                    r
                    for r in rows
                    if r["qps"] == rate
                    and r["mode"] == mode
                    and r["seed"] in seeds
                    and r["workload"] == "poisson"
                ]
                d = dict(
                    qps=rate,
                    mode=mode,
                    subset=subset,
                    n=len(group),
                    changed_steps=sum(r["width_sequence_changed"] for r in group),
                    n26_29_present=sum(r["steps_26_29"] > 0 for r in group),
                )
                for k in METRICS:
                    vals = [r["pct_" + k] for r in group]
                    d.update(
                        {
                            k + "_median": median(r[k] for r in group),
                            k + "_mean_delta": mean(r["delta_" + k] for r in group),
                            k + "_mean_abs_delta": mean(abs(r["delta_" + k]) for r in group),
                            k + "_median_pct": median(vals),
                            k + "_mean_pct": mean(vals),
                            k + "_median_abs_pct": median(abs(v) for v in vals),
                            k + "_p95_abs_pct": pct([abs(v) for v in vals], 0.95),
                            k + "_max_abs_pct": max(abs(v) for v in vals),
                        }
                    )
                result.append(d)
    return result


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--baseline", type=Path, help="Optional V7.1 qps output folder for exact replay checks"
    )
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args(argv)
    root = args.repo.resolve()
    out = args.out.resolve()
    original = args.baseline.resolve() if args.baseline else None
    init(root)
    from experiments.qps import sweep as qps

    cases = [
        ("poisson", rate, seed, 128)
        for rate in qps.RATES
        for seed in range(42, 92 if rate in (200, 250) else 52)
    ]
    cases.extend(("burst", 0, 0, c) for c in (*range(32, 65, 2), 128))
    out.mkdir(parents=True, exist_ok=False)
    dump(out, "widths", widths())
    rows, jobs, samples = [], [], []
    with ProcessPoolExecutor(max_workers=args.jobs, initializer=init, initargs=(root,)) as ex:
        for i, (r, j, s) in enumerate(ex.map(one, cases, chunksize=3), 1):
            rows.extend(r)
            jobs.extend(j)
            samples.extend(s)
            if i % 60 == 0:
                print("Trace pairs complete", i, len(cases), flush=True)
    refs = 0
    if original:
        ref = {
            (int(r["qps"]), int(r["seed"])): r
            for r in read(original / "rounds.csv")
            if r["scenario"] == "hpp2_ideal"
        }
        for r in rows:
            key = r["qps"], r["seed"]
            if r["mode"] == "v71" and key in ref:
                for k in (
                    *METRICS[:4],
                    "duration_ms",
                    "ffn_device_ms",
                    "wire_ms",
                    "attention_ms",
                    "da_batch_steps",
                ):
                    assert r["da_steps" if k == "da_batch_steps" else k] == float(ref[key][k]), (key, k)
                refs += 1
        assert refs == 84
    dump(out, "rounds", rows)
    dump(out, "requests", jobs)
    dump(out, "selected_steps", samples)
    dump(out, "qps_summary", summaries(rows, qps.RATES))
    dump(out, "burst", [r for r in rows if r["workload"] == "burst"])
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    sources = [
        p
        for folder in ("frontier/engine", "frontier/performance", "experiments/heterogeneous",
                       "experiments/qps", "experiments/concurrency", "data/profiles",
                       "data/config/models")
        for p in (root / folder).glob("*")
        if p.suffix in (".json", ".py")
    ]
    data = dict(
        scenarios=list(MODES),
        poisson_traces=sum(c[0] == "poisson" for c in cases),
        burst_traces=sum(c[0] == "burst" for c in cases),
        simulations=len(rows),
        paired_request_records=len(jobs),
        matched_archive_rounds=refs,
        qps_seeds="42..91 for 200/250, otherwise 42..51",
        qps=list(qps.RATES),
        p_a_f=[4, 4, 8],
        prompt=512,
        output=64,
        sol="V7.1 default, fully resident, 18 GB/s each A each direction",
        counterfactual="18..25 to 20, 26..30 to 30. ops20_30 keeps true TP reduction. ffn20_30 includes reduction. high_only maps 26..30 only including reduction. Other widths unchanged.",
        validation="Unmodified reference device_cost matches all 32 widths. Counts verified against scheduled request lists. Original arrivals and routes preserved. No PCIe or streaming.",
        script_sha256=sha(Path(__file__)),
        inputs={str(p.relative_to(root).as_posix()): sha(p) for p in sorted(sources)},
        outputs={p.name: sha(p) for p in sorted(out.glob("*.csv"))},
    )
    (out / "manifest.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print("Done", len(rows), "runs and", refs, "archived controls matched", flush=True)


if __name__ == "__main__":
    main()
