"""Run the controlled sweep and compute non-dominated *observed* points."""
import csv
import hashlib
import json
import math
from pathlib import Path
from experiments.pareto.frontier import nondominated
from frontier.performance.hpp2_sol import DEFAULT_SOL
from frontier.performance.sol_options import sol_metadata

from .model import BANDWIDTH, CONCURRENCY, GROUPS, HOP_US, ROOT, SOL, SPLITS, point

HERE = Path(__file__).resolve().parent
FIXTURE = ROOT / "data/fixtures/local8.json"


def write_csv(path, rows):
    # Fail before opening the destination if optional metrics are inconsistent.
    if not rows or any(r.keys() != rows[0].keys() for r in rows):
        raise ValueError(f"Missing rows or inconsistent fields in {path.name}")
    with path.open("w", encoding="utf-8-sig", newline="") as dst:
        writer = csv.DictWriter(dst, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as src:
        return list(csv.DictReader(src))


def read_points(path):
    def typed(k, v):
        if k in ("group", "kv_profile"):
            return v
        if v in ("True", "False"):
            return v == "True"
        return int(v) if v.isdigit() else float(v)
    return [{k: typed(k, v) for k, v in row.items()} for row in load_csv(path)]


def xy(r):
    return r["tps_user"], r["tps"]


def frontier(rows):
    return nondominated(xy(r) for r in rows)


def mark(rows):
    grouped = {g: frontier(r for r in rows if r["group"] == g) for g in GROUPS}
    joint = frontier(rows)
    return [dict(r, group_frontier=xy(r) in grouped[r["group"]], joint_frontier=xy(r) in joint)
            for r in rows]


def optimum(rows):
    return max(rows, key=lambda r: (r["tps"], r["tps_user"], -r["c"], -r["p"], -r["a"]))


def tabulate(rows, folder, fit_key="fits_192"):
    folder.mkdir(parents=True, exist_ok=True)
    write_csv(folder / "points.csv", rows)
    for flag in ("group_frontier", "joint_frontier"):
        selected = [r for r in rows if r[flag]]
        write_csv(folder / (flag + ".csv"), sorted(selected, key=lambda r: (r["group"], xy(r))))
    peaks = [optimum(r for r in rows if r["group"] == g) for g in GROUPS]
    write_csv(folder / "peaks.csv", peaks)
    comparisons = []
    for x in (0, 150, 175, 200, 225, 250, 260, 275, 300, 320, 340, 360, 380, 400, 420, 440, 460):
        data = {"min_tps_user": x}
        for g in GROUPS:
            eligible = [r for r in rows if r["group"] == g and r["tps_user"] >= x]
            winner = optimum(eligible) if eligible else {}
            for k in ("tps", "tps_user", "p", "a", "f", "c", "ttft_ms", fit_key):
                data[g+"_"+k] = winner.get(k, "")
        data["hybrid_vs_h200_pct"] = (100*(data["hpp2_tps"]/data["h200_tps"]-1)
                                      if data["h200_tps"] and data["hpp2_tps"] else "")
        comparisons.append(data)
    write_csv(folder / "sla.csv", comparisons)
    for r in peaks:
        print(folder.name, r["group"], tuple(r[k] for k in ("p", "a", "f", "c", "tps", "tps_user")),
              flush=True)


def sweep(folder, *, sol=DEFAULT_SOL):
    rows = []
    for g in GROUPS:
        for p, a, f in SPLITS:
            rows.extend(point(g, p, a, f, c, sol=sol) for c in CONCURRENCY)
            print(g, p, a, f, len(rows), "points", flush=True)
    tabulate(mark(rows), folder)
    tabulate(mark([r for r in rows if r["f"] == 8]), folder / "paired_f8")
    tabulate(mark([r for r in rows if r["fits_192"]]), folder / "capacity_192")


def verify_profile():
    """Recompute the H200 split and verify every analytic HPP2 reference row."""
    from frontier.performance.build_direct_m2n import build
    profile = build()
    if profile != json.loads((ROOT / "data/profiles/direct_m2n_profile.json").read_bytes()):
        raise ValueError("Direct M2N inputs differ from V7.1")
    return profile


def verify_reference(folder, reference=None, *, sol=DEFAULT_SOL):
    """Replay recorded arrivals separately. The archive is never an input to point()."""
    from frontier.engine.engine import Engine, Layout
    verify_profile()
    if reference:
        assumptions = reference.with_name("sol_assumptions.json")
        meta = json.loads(assumptions.read_bytes()) if assumptions.is_file() else {}
        if any(meta.get(k) != v for k, v in sol_metadata(sol).items()):
            raise ValueError("Use projection_rounds.csv from run.py accuracy with matching V7.1 SOL parameters")
    rows = [r for r in load_csv(reference) if float(r["rate_GBps"]) == BANDWIDTH
            and float(r["hop_us"]) == HOP_US] if reference else []
    archived = {r["run"]: r for r in rows}
    if reference and (len(archived) != 15 or len(rows) != 15):
        raise ValueError("Expected all 15 V7 HPP2 projection reference runs")
    result = []
    for case in json.loads(FIXTURE.read_bytes()):
        if case["case"] not in ("A01", "A03", "A04") or not case["run"].endswith("-baseline"):
            continue
        raw = case["inputs"]
        sim = Engine.for_af16("hpp2", 4, 4, 8, replay_local=True, sol=sol).run(raw)
        old = Engine(Layout.parse(case["layout"]), version=7, direct_m2n=True,
                     bandwidth=BANDWIDTH, hop_us=HOP_US, sol=sol).run(raw)
        if sim["requests"] != old["requests"] or any(sim["totals"].get(k) != v for k, v in old["totals"].items()):
            raise RuntimeError("Original V7 token or budget mismatch")
        m = sim["metrics"]
        vals = dict(tps=m["tps"], tps_user=m["tps_per_user"], ttft=m["ttft"], tpot=m["tpot"], e2e=m["e2e"])
        if reference and case["run"] not in archived:
            raise ValueError(f"Missing reference {case['run']}")
        ref = archived[case["run"]] if reference else vals
        differences = [abs(v-float(ref[k])) for k, v in vals.items()]
        err = max(differences)
        if not all(math.isfinite(v) for v in differences) or err > 1e-9:
            raise RuntimeError("Archived V7 result differs")
        result.append(dict(run=case["run"], c=len(raw), **vals, max_abs_difference=err,
                           archived_reference=bool(reference)))
    if len(result) != 15 or len(set(r["run"] for r in result)) != 15:
        raise ValueError("Missing V7 reference runs")
    write_csv(folder / "v7_replay.csv", result)
    print("V7.1 replay:", len(result), "runs. Largest difference:",
          max(r["max_abs_difference"] for r in result), flush=True)


def meta_for(strict, sol=DEFAULT_SOL):
    return dict(strict=strict, bandwidth_GBps=BANDWIDTH, hop_us=HOP_US, concurrency=list(CONCURRENCY),
                model="Qwen3-4B", prompt=512, output=64, placement="cross", cards=16, **sol_metadata(sol))


def validate(rows, strict=False, capacity=False):
    splits = [s for s in SPLITS if not strict or s[2] == 8]
    expected = {(g, *s, c) for g in GROUPS for s in splits for c in CONCURRENCY
                if not capacity or g == "h200" or s[2] == 8}
    keys = {(r["group"], r["p"], r["a"], r["f"], r["c"]) for r in rows}
    if len(rows) != len(expected) or expected != keys or rows != mark(rows):
        raise ValueError("Missing or duplicate configuration, or incorrect frontier flags")
    for r in rows:
        if (r["kv_profile"] != "cross" or r["bandwidth_GBps"] != BANDWIDTH
                or r["hop_us"] != HOP_US or r["d"] != r["a"] + r["f"]
                or not math.isclose(r["tps"], 64000 * r["c"] / r["duration_ms"])
                or not math.isclose(r["tps_user"], 1000 / r["tpot_ms"])
                or r["fits_192"] != (r["group"] == "h200" or r["f"] == 8)
                or any(r[k] for k in ("endpoint_ms", "weight_stream_ms", "pcie_activation_ms"))):
            raise ValueError("Unexpected AF16 data or accounting")


def render(folder, *, sol=DEFAULT_SOL):
    from experiments.pareto.chart import draw
    from experiments.pareto.explorer import render as html
    full = read_points(folder / "points.csv")
    paired = read_points(folder / "paired_f8/points.csv")
    limited = read_points(folder / "capacity_192/points.csv")
    validate(full)
    validate(paired, True)
    validate(limited, capacity=True)
    if paired != mark([r for r in full if r["f"] == 8]):
        raise ValueError("F8 must be a matched subset of the full sweep")
    if limited != mark([r for r in full if r["fits_192"]]):
        raise ValueError("Capacity comparison must include all H200 and all fitting HPP2 rows")
    for strict, rows, dest in ((False, full, folder), (True, paired, folder / "paired_f8"),
                               (False, limited, folder / "capacity_192")):
        meta = meta_for(strict, sol)
        meta["capacity"] = rows is limited
        draw(rows, dest, meta)
        html(rows, dest / "explorer.html", meta)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manifest(folder, reference=None, *, settings=None, extra_inputs=(), sol=DEFAULT_SOL):
    from experiments.inputs import study_inputs
    inputs = [SOL, FIXTURE, *study_inputs("heterogeneous", "concurrency", "pareto"), *extra_inputs]
    inputs.extend(ROOT / name for name in verify_profile()["input_sha256"])
    info = dict(meta_for(False, sol), base_commit="c4336dcd5928278ba423bf45c294d8644822d9ea",
                framework="HPP2sim-main 08fe5d19501d9319f2481888c54e76742117dc49",
                splits=SPLITS, groups=GROUPS, admission="TP2 DA, FIFO 32 per replica",
                f_placement="H200 TP2 or largest of TP16/8/4 dividing 2 * HPP2 cards",
                hpp2="full residency, no stream or PCIe, analytic per-width SOL and one 266 GB/s ring per layer",
                axes=["1000 / mean(tpot_ms)", "64 * c * 1000 / duration_ms"],
                inputs={p.relative_to(ROOT).as_posix(): digest(p) for p in sorted(inputs)},
                outputs={p.relative_to(folder).as_posix(): digest(p) for p in sorted(folder.rglob("*"))
                         if p.is_file() and p.name != "manifest.json"})
    if settings:
        info.update(settings)
    path = folder / "manifest.json"
    if reference:
        info["archive_sha256"] = digest(reference)
    elif path.exists():
        info["archive_sha256"] = json.loads(path.read_bytes()).get("archive_sha256")
    path.write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
