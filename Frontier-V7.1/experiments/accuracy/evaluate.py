"""Run the locked service model. Timing labels are only consulted in scoring."""
import argparse
import csv
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

HERE = Path(__file__).resolve().parent
MODEL = HERE.parents[1] / "data/profiles"
sys.path.insert(0, str(HERE.parents[1]))
from frontier.engine.engine import Engine, Layout  # noqa: E402
from frontier.performance.direct_m2n import WIDTHS, LAYERS, VECTOR_BYTES, DEVICE_TERMS  # noqa: E402
from frontier.performance.residency import NATIVE_INPUTS  # noqa: E402
from frontier.performance.performance import PerformanceModel  # noqa: E402
from frontier.performance.hpp2_sol import DEFAULT_SOL  # noqa: E402
from frontier.performance.sol_options import add_sol_options, parse_sol, sol_metadata  # noqa: E402
from experiments.pareto.frontier import nondominated  # noqa: E402
from frontier.performance.build_direct_m2n import build  # noqa: E402

KEYS = ("tps", "ttft", "tpot", "e2e")


def write(folder, name, rows):
    with (folder / name).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def groups(rows, keys):
    result = defaultdict(list)
    for r in rows:
        result[tuple(r[k] for k in keys)].append(r)
    return result


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def score(info, truth, pred):
    r = dict(info)
    for key in KEYS:
        r["real_" + key], r["sim_" + key] = truth[key], pred[key]
        r[key + "_error_pct"] = 100 * (pred[key] / truth[key] - 1)
    r["pass_5"] = abs(r["tps_error_pct"]) < 5
    return r


def aggregate(rounds):
    result = []
    keys = ["suite", "case", "layout", "batch", "version"]
    for group, logged in groups(rounds, keys).items():
        truth, pred = [
            {k: median(q[prefix + k] for q in logged) for k in KEYS} for prefix in ("real_", "sim_")
        ]
        info = dict(zip(keys, group))
        info.update(
            n=len(logged),
            real_tps_min=min(q["real_tps"] for q in logged),
            real_tps_max=max(q["real_tps"] for q in logged),
        )
        result.append(score(info, truth, pred))
    return result


def summary(items):
    result = []
    for (suite, version), rows in groups(items, ["suite", "version"]).items():
        for part in ["all", "CO", "PD"]:
            sub = [q for q in rows if part == "all" or q["layout"].startswith(part)]
            if not sub:
                continue
            errors = [abs(q["tps_error_pct"]) for q in sub]
            r = dict(
                suite=suite,
                version=version,
                arch=part,
                groups=len(sub),
                passed=sum(q["pass_5"] for q in sub),
                median_ape=median(errors),
                worst_ape=max(errors),
                bias_pct=mean(q["tps_error_pct"] for q in sub),
            )
            r.update({k + "_mape": mean(abs(q[k + "_error_pct"]) for q in sub) for k in KEYS})
            result.append(r)
    return result


def replay(samples):
    result = []
    for q in samples:
        layout = Layout.parse(q["layout"], "cross" if q["suite"].endswith("16") else "local")
        estimates = {}
        if "native" in q:
            estimates.update(V0=q["native"], V1=q["proxy"])
        for v in range(2, 8):
            estimates[f"V{v}"] = Engine(layout, v).run(q["inputs"])["metrics"]
        if estimates["V6"] != estimates["V7"]:
            raise RuntimeError(f"Pure GPU timings changed in {q['run']}")
        for version, pred in estimates.items():
            info = {k: q[k] for k in ("suite", "case", "layout", "run")}
            info.update(batch=len(q["inputs"]), version=version)
            result.append(score(info, q["truth"], pred))
    return result


def pareto(rows):
    best = nondominated((r["tps_user"], r["tps_h200"]) for r in rows)
    for r in rows:
        r["frontier"] = (r["tps_user"], r["tps_h200"]) in best


RATES = (9, 18, 36)
HOPS = (0, 2, 5, 10, 15, 20)


def check_budget(t, batch, rate, hop):
    """Verify actual transfers, startup costs and host endpoint removal on every run."""
    expected = dict(
        hops=t["da_batch_steps"] * 2 * LAYERS,
        m2n_bytes=batch * 64 * VECTOR_BYTES * 2 * LAYERS,
        startup_ms=t["hops"] * hop / 1000,
        wire_ms=t["m2n_bytes"] / (rate * 1e6),
        gpu_full_ms=t["gpu_ffn_ms"] + t["attention_ms"],
        ffn_device_ms=t["hpp2_compute_ms"] + t["hpp2_reduce_ms"],
        hpp2_compute_ms=t["hpp2_up_ms"] + t["hpp2_act_ms"] + t["hpp2_down_ms"],
        weight_stream_ms=0, pcie_activation_ms=0, endpoint_ms=0,
    )
    if not all(math.isclose(t[k], v, rel_tol=1e-10, abs_tol=1e-10) for k, v in expected.items()):
        raise ValueError(f"Direct M2N accounting failed: {t}")


def projection(samples, folder, sol=DEFAULT_SOL):
    model = PerformanceModel(Layout.parse("PD-P4TP2-D4TP2"), 7)
    write(folder, "service_v7.csv", [model.budget(n, rate, 0, sol=sol) for rate in RATES for n in WIDTHS])
    raw = []
    for q in samples:
        if q["suite"] != "cal8" or q["case"] not in ("A01", "A03", "A04"):
            continue
        layout = Layout.parse(q["layout"])
        settings = [(0, 0)] + [(rate, hop) for rate in RATES for hop in HOPS]
        for rate, hop in settings:
            res = Engine(layout, 7, bandwidth=rate or 18.0, direct_m2n=bool(rate),
                         hop_us=hop, sol=sol if rate else DEFAULT_SOL).run(q["inputs"])
            m = res["metrics"]
            t = res["totals"]
            if rate:
                check_budget(t, len(q["inputs"]), rate, hop)
            raw.append(
                dict(
                    run=q["run"],
                    rate_GBps=rate,
                    batch=len(q["inputs"]),
                    hop_us=hop,
                    tps=m["tps"],
                    tps_user=m["tps_per_user"],
                    tps_h200=m["tps_per_h200"],
                    ttft=m["ttft"],
                    tpot=m["tpot"],
                    e2e=m["e2e"],
                    df_queue_ms=t.get("df_queue_ms", 0),
                    **{k: t.get(k, 0) for k in ("da_batch_steps", "m2n_bytes", "hops", "wire_ms",
                                                "startup_ms", "attention_ms", "gpu_ffn_ms",
                                                "ffn_device_ms", "endpoint_ms", "weight_stream_ms",
                                                "pcie_activation_ms", *DEVICE_TERMS)},
                )
            )
    write(folder, "projection_rounds.csv", [r for r in raw if not r["hop_us"]])
    write(folder, "sensitivity_rounds.csv", raw)
    outcomes = []
    for (rate, batch, hop), sub in groups(raw, ["rate_GBps", "batch", "hop_us"]).items():
        if len(sub) != 5 or len({r["run"] for r in sub}) != 5:
            raise ValueError("Expected five paired rounds per setting")
        row = dict(system="8 H200 + 8 HPP2" if rate else "8 H200 PD", rate_GBps=rate,
                   batch=batch, hop_us=hop)
        row.update({k: median(r[k] for r in sub) for k in list(raw[0])[4:]})
        outcomes.append(row)
    reference = {r["batch"]: r for r in outcomes if not r["rate_GBps"]}
    if set(reference) != {16, 32, 64} or len(outcomes) != 3 * (1 + len(RATES) * len(HOPS)):
        raise ValueError("Incomplete V7 comparison")
    for row in outcomes:
        baseline = reference[row["batch"]]
        row["speedup_pct"] = 100 * (row["tps"] / baseline["tps"] - 1)
        row["user_speedup_pct"] = 100 * (row["tps_user"] / baseline["tps_user"] - 1)
    write(folder, "sensitivity.csv", [r for r in outcomes if r["rate_GBps"]])
    points = [r for r in outcomes if not r["hop_us"]]
    for rate in (0, *RATES):
        pareto([r for r in points if r["rate_GBps"] == rate])
    for r in points:
        r["within_rate"] = r.pop("frontier")
    pareto([r for r in points if r["rate_GBps"]])
    for r in points:
        r["af_all_rates"] = r.pop("frontier", None)
    pareto(points)
    for r in points:
        r["joint_frontier"] = r.pop("frontier")
    write(folder, "projection.csv", points)


def extra_checks(samples, current_cases, folder):
    """Compare the median-of-medians review metric and a no-trace arrival scenario."""
    key = ["suite", "case", "layout"]
    medians, synthetic, points = [], [], []
    for identity, group in groups(samples, key).items():
        suite, case, name = identity
        layout = Layout.parse(name, "cross" if suite.endswith("16") else "local")
        batch = len(group[0]["inputs"])
        info = dict(zip(key, identity), batch=batch)
        q = dict(info)
        predictions = [Engine(layout).run(r["inputs"])["metrics"] for r in group]
        for k in ("ttft_p50", "tpot_p50"):
            q["real_" + k] = median(r["truth"][k] for r in group)
            q["sim_" + k] = median(r[k] for r in predictions)
            q[k + "_error_pct"] = 100 * (q["sim_" + k] / q["real_" + k] - 1)
        medians.append(q)
        truth = {k: median(r["truth"][k] for r in group) for k in KEYS}
        sim = Engine(layout).run(layout.burst(batch))["metrics"]
        synthetic.append(score(dict(info, version="V7_simultaneous"), truth, sim))
    write(folder, "latency_p50.csv", medians)
    write(folder, "simultaneous.csv", synthetic)
    write(folder, "simultaneous_summary.csv", summary(synthetic))
    for source in ("real", "sim"):
        subset = [
            dict(
                source=source,
                case=r["case"],
                layout=r["layout"],
                batch=r["batch"],
                tps_user=1000 / r[source + "_tpot"],
                tps_h200=r[source + "_tps"] / 8,
            )
            for r in current_cases
            if r["suite"] == "history8"
        ]
        pareto(subset)
        points.extend(subset)
    write(folder, "gpu_frontier.csv", points)


def main(folder, sol=DEFAULT_SOL):
    folder.mkdir(parents=True, exist_ok=True)
    fixtures = [HERE.parents[1] / "data/fixtures" / p for p in ("local8.json", "history16.json")]
    from experiments.inputs import study_inputs
    files = study_inputs("accuracy", "pareto") + fixtures
    profile = json.loads((MODEL / "direct_m2n_profile.json").read_bytes())
    if build() != profile:
        raise ValueError("Rebuild the offload profile before running the comparison")
    files.extend(HERE.parents[1] / p for p in (*profile["input_sha256"], *NATIVE_INPUTS))
    manifest = {p.relative_to(HERE.parents[1]).as_posix(): digest(p) for p in files}
    samples = [q for p in fixtures for q in json.loads(p.read_text(encoding="utf8"))]
    if len(samples) != 291 or len({q["run"] for q in samples}) != 291:
        raise ValueError("Expected 291 distinct test runs")
    rounds = replay(samples)
    cases = aggregate(rounds)
    sums = summary(cases)
    if len(rounds) != 2136 or len(cases) != 432:
        raise ValueError((len(rounds), len(cases)))
    write(folder, "rounds.csv", rounds)
    write(folder, "cases.csv", cases)
    write(folder, "ablation.csv", sums)
    v6 = [q for q in cases if q["version"] == "V6"]
    write(folder, "v6.csv", v6)
    v7 = [q for q in cases if q["version"] == "V7"]
    write(folder, "v7.csv", v7)
    write(
        folder,
        "misses.csv",
        sorted((q for q in v7 if not q["pass_5"]), key=lambda q: -abs(q["tps_error_pct"])),
    )
    projection(samples, folder, sol)
    (folder / "sol_assumptions.json").write_text(
        json.dumps({**sol_metadata(sol), "reference_audit": profile["sol_audit"]}, indent=2,
                   allow_nan=False) + "\n", encoding="utf8")
    extra_checks(samples, v7, folder)
    if manifest != {p.relative_to(HERE.parents[1]).as_posix(): digest(p) for p in files}:
        raise RuntimeError("Files changed during replay")
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf8")
    for r in sums:
        if r["arch"] == "all" and (r["suite"] == "history8" or r["version"] == "V7"):
            print(
                r["suite"],
                r["version"],
                "%d/%d" % (r["passed"], r["groups"]),
                "MAPE",
                *[round(r[k + "_mape"], 2) for k in KEYS],
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    add_sol_options(parser)
    args = parser.parse_args()
    main(args.output, parse_sol(parser, args))
