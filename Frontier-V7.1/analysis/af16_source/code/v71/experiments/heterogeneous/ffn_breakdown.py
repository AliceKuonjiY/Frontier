"""Attribute the post-first-token intervals of the V7.1 Qwen3-4B AF16 study.

Use the unified scheduler and observe committed outputs without changing timings.
Run from the project root with --af16 <resident study folder> --output <new directory>.
"""
import argparse
import csv
import hashlib
import json
import math
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path


PHASES = ("gate_up", "activation", "down", "tp_reduce", "kernel_gap")
CYCLE = (
    "attention_side",
    "ffn_device",
    "direct_m2n",
    "ffn_queue",
    "cycle_overhead",
    "commit_wait",
    "before_step",
)
CONFIGS = (
    ("h200_peak", "h200", 4, 8, 4, 128),
    ("hpp2_peak", "hpp2", 4, 4, 8, 128),
    ("h200_fixed", "h200", 4, 4, 8, 128),
)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with path.open("x", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(actual, expected, what, *, clock_ulp=0.0):
    if not math.isclose(actual, float(expected), abs_tol=max(1e-8, clock_ulp), rel_tol=1e-10):
        raise ValueError(f"{what}: {actual} != {expected}")


def source_key(r):
    return r["group"], *(int(r[x]) for x in ("p", "a", "f", "c"))


def components(group, item, linear, scale, layers):
    """Separate the very same calibrated projections used by build_direct_m2n."""
    if group == "h200":
        op = linear[item["graph_width"]]
        if (op["measurement_type"], op["profiling_precision"], op["use_gated_mlp"]) != (
            "KERNEL_ONLY",
            "FP8",
            "True",
        ):
            raise ValueError("Unexpected H200 TP2 profile")
        up, down = (
            layers * scale * float(op[f"time_stats.mlp_{name}_proj.median"]) for name in ("up", "down")
        )
        check(up + down, item["mlp_projection_ms"], "H200 projection budget")
        values = (up, item["mlp_activation_ms"], down, item["mlp_reduce_ms"], item["mlp_gap_ms"])
    else:
        values = (
            item["hpp2_up_ms"],
            item["hpp2_act_ms"],
            item["hpp2_down_ms"],
            item["hpp2_reduce_ms"],
            0.0,
        )
        check(sum(values[:3]), item["hpp2_compute_ms"], "HPP2 computation budget")
    check(sum(values), item["ffn_device_ms"], "FFN block budget")
    return dict(zip(PHASES, values))


def _layer_ms(engine, steps, layers):
    return {
        (int(s["worker"][1:]), s["start_ms"]): engine.costs[len(s["requests"])]["ffn_device_ms"] / layers
        for s in steps if s["stage"] == "attention_ffn"
    }


def _events(run, layers, layer_ms):
    """Aggregate the engine's native FFN service, commit and emission events."""
    details = run["details"]
    waiting = defaultdict(float)
    calls = Counter()
    commits = defaultdict(list)
    last_end = defaultdict(float)

    for service in details["ffn_layers"]:
        key = (service["replica"], service["step_start_ms"])
        calls[key] += 1
        if (
            service["layer"] != calls[key]
            or not service["arrival_ms"] <= service["start_ms"] <= service["end_ms"]
            or service["start_ms"] < last_end[service["slot"]]
        ):
            raise ValueError("Invalid FFN service order or interval")
        # Compare absolute ends using the scheduler's addition. Subtracting
        # large timestamps and summing 36 differences can magnify roundoff.
        if layer_ms is not None and (
            key not in layer_ms or service["end_ms"] != service["start_ms"] + layer_ms[key]
        ):
            raise ValueError("Recorded FFN device time disagrees with the step")
        last_end[service["slot"]] = service["end_ms"]
        waiting[key] += service["start_ms"] - service["arrival_ms"]
    for event in details["commits"]:
        commits[event["replica"]].append(event)

    if any(v != layers for v in calls.values()) or len(calls) != run["totals"]["da_batch_steps"]:
        raise ValueError("FFN layer count mismatch")
    check(sum(waiting.values()), run["totals"]["df_queue_ms"], "All-layer F queue")
    return waiting, commits, details["tokens"]


def trace(engine, count, layers):
    """Run one burst for legacy callers, including detail-only observers."""
    if layers <= 0:
        raise ValueError("FFN layer count mismatch")
    run = engine.run(engine.layout.burst(count))
    durations = _layer_ms(engine, run["steps"], layers) if run["steps"] else None
    waiting, commits, emitted = _events(run, layers, durations)
    return run, waiting, commits, emitted


def _attribute_steps(e, run, name, *, linear=None, rows=None):
    """Weight each step by requests receiving their second or later token."""
    from frontier.engine.engine import OUTPUT
    from frontier.performance.hpp2_sol import LAYERS

    group, c = e.group, run["batch"]
    scale = e.performance.gpu["calibration"]["decode_kernel_scales"]["gemm"]
    expected = [r for r in run["steps"] if r["stage"] == "attention_ffn"]
    waiting, commits, emitted = _events(run, LAYERS, _layer_ms(e, expected, LAYERS))
    met, totals = run["metrics"], run["totals"]
    if set(emitted) != set(range(c)) or any(len(ts) != OUTPUT for ts in emitted.values()):
        raise ValueError("Incomplete token timestamps")
    clock_ulp = math.ulp(max(ts[-1] for ts in emitted.values()))
    previous_commit = {}
    device_all = device_unweighted = 0.0
    intervals = 0
    per_replica, token_indices = Counter(), Counter()
    cycles, phases = Counter(), Counter()
    if len(expected) != len(waiting) or len(expected) != sum(map(len, commits.values())):
        raise ValueError("Mismatched FFN step and commit counts")
    for step in sorted(expected, key=lambda x: x["start_ms"]):
        replica = int(step["worker"][1:])
        idx = per_replica[replica]
        per_replica[replica] += 1
        start, nominal = step["start_ms"], step["end_ms"]
        if idx >= len(commits[replica]):
            raise ValueError("Missing decode commit")
        commit = commits[replica][idx]
        end = commit["commit_ms"]
        requests = step["requests"]
        if commit["requests"] != requests or (replica, start) not in waiting:
            raise ValueError("Missing service or mismatched decode commit")
        n = len(requests)
        v = e.costs[n]
        phase = components(group, v, linear, scale, LAYERS)
        queue = waiting[replica, start]
        guard = nominal - start - v["total_ms"] - queue
        wait = end - nominal
        cost = dict(
            attention_side=v["attention_ms"],
            ffn_device=v["ffn_device_ms"],
            direct_m2n=v["wire_ms"] + v["startup_ms"],
            ffn_queue=queue,
            cycle_overhead=guard,
            commit_wait=wait,
        )
        if min(cost.values()) < -1e-9:
            raise ValueError("Negative time term")
        weight = 0
        before = 0.0
        for request in requests:
            token = token_indices[request]
            if token > 0:
                before_i = start - previous_commit[request]
                check(
                    sum(cost.values()) + before_i,
                    emitted[request][token] - emitted[request][token - 1],
                    f"{name} request {request}, token {token + 1}",
                    clock_ulp=clock_ulp,
                )
                if before_i < -1e-9:
                    raise ValueError("Step overlap on one request")
                before += before_i
                weight += 1
            token_indices[request] += 1
            previous_commit[request] = end
        intervals += weight
        device_all += n * cost["ffn_device"]
        device_unweighted += cost["ffn_device"]
        for key, value in phase.items():
            phases[key] += value * weight
        for key, value in cost.items():
            cycles[key] += value * weight
        cycles["before_step"] += before
        if rows is None:
            continue
        rows.append(
            dict(
                case=name,
                replica=replica,
                step=idx,
                start_ms=start,
                nominal_end_ms=nominal,
                commit_ms=end,
                active=n,
                graph_width=v["graph_width"],
                intervals=weight,
                first_tokens=n - weight,
                sum_before_step_ms=before,
                **{k + "_ms": z for k, z in cost.items()},
                **{
                    k + "_ms": ("" if group == "hpp2" and k == "kernel_gap" else z)
                    for k, z in phase.items()
                },
            )
        )

    if (
        intervals != c * (OUTPUT - 1)
        or len(token_indices) != c
        or set(token_indices.values()) != {OUTPUT}
    ):
        raise ValueError("Wrong number of post-first-token intervals")
    check(device_unweighted, totals["ffn_device_ms"], "Unweighted scheduler FFN total")
    check(sum(phases.values()), cycles["ffn_device"], "Post-first-token FFN")
    check(sum(cycles.values()) / intervals, met["tpot"], "Mean TPOT", clock_ulp=clock_ulp)
    check(met["ttft"] + met["tpot"] * (OUTPUT - 1) + e.performance.close_ms, met["e2e"],
          "Mean E2E", clock_ulp=clock_ulp)
    return intervals, cycles, phases, device_all


def attribute_case(engine, result):
    """Decompose a completed, detailed HPP2 Direct M2N case without replaying it.

    FFN phases partition the device term only. Queue and Direct M2N belong
    to the enclosing TPOT breakdown. An unmodeled kernel gap is omitted.
    """
    if (not engine.pool or not engine.heterogeneous or not result.get("hpp2_projection")
            or not result.get("details") or not result.get("steps")
            or result.get("layout") != engine.layout.name or result.get("bandwidth_GBps") != engine.rate
            or result.get("hop_us") != engine.hop_us):
        raise ValueError("HPP2 attribution requires a detailed case with steps and token timestamps")
    intervals, cycles, phases, _ = _attribute_steps(engine, result, result["layout"])
    return dict(
        intervals=intervals,
        tpot_us=1000 * result["metrics"]["tpot"],
        ffn_us_per_interval=1000 * cycles["ffn_device"] / intervals,
        ffn_pct_tpot=100 * cycles["ffn_device"] / sum(cycles.values()),
        components_us_per_interval={k: 1000 * cycles[k] / intervals for k in CYCLE},
        ffn_stages_us_per_interval={
            k: 1000 * phases[k] / intervals for k in PHASES if k != "kernel_gap"
        },
    )


def analyze(config, target, linear):
    from frontier.engine.engine import Engine
    from frontier.performance.residency import capacity

    name, group, p, a, f, c = config
    memory = capacity(group, p, a, f, c)
    if not memory["fits_170"] or memory["streamed_ffn_layers"]:
        raise ValueError("Input violates the on-chip storage budget")
    e = Engine.for_af16(group, p, a, f, keep_steps=True, keep_details=True)
    run = e.run(e.layout.burst(c))
    met, totals = run["metrics"], run["totals"]
    for metric, col in [
        ("tpot", "tpot_ms"),
        ("e2e", "e2e_ms"),
        ("ttft", "ttft_ms"),
        ("tps", "tps"),
        ("tps_per_user", "tps_user"),
        ("duration_ms", "duration_ms"),
    ]:
        check(met[metric], target[col], f"{name} {metric}")
    for key in [
        "ffn_device_ms",
        "df_queue_ms",
        "wire_ms",
        "attention_ms",
        "da_batch_steps",
        "decode_tokens",
        "d_blocked_ms",
        "f_layer_calls",
    ]:
        check(totals[key], target[key], f"{name} {key}")

    rows = []
    intervals, cycles, phases, device_all = _attribute_steps(e, run, name, linear=linear, rows=rows)
    ident = dict(case=name, group=group, p=p, a=a, f=f, c=c, f_tp=e.f_tp, f_replicas=len(e.slots))
    summary = dict(
        **ident,
        intervals=intervals,
        tps=met["tps"],
        ttft_ms=met["ttft"],
        tpot_ms=met["tpot"],
        e2e_ms=met["e2e"],
        ffn_us_per_interval=1000 * cycles["ffn_device"] / intervals,
        ffn_pct_tpot=100 * cycles["ffn_device"] / sum(cycles.values()),
        ffn_ms_per_request_all64=device_all / c,
        decode_ffn_pct_e2e=100 * device_all / (c * met["e2e"]),
        h200_gate_up_down_pct_ffn_if_h200=(
            100 * (phases["gate_up"] + phases["down"]) / sum(phases.values()) if group == "h200" else ""
        ),
    )
    details = []
    for k in PHASES:
        gap_unknown = k == "kernel_gap" and group == "hpp2"
        details.append(
            dict(
                **ident,
                stage=k,
                modeled=not gap_unknown,
                us_per_interval="" if gap_unknown else 1000 * phases[k] / intervals,
                pct_ffn="" if gap_unknown else 100 * phases[k] / sum(phases.values()),
                pct_tpot="" if gap_unknown else 100 * phases[k] / sum(cycles.values()),
            )
        )
    parts = [
        dict(
            **ident,
            component=k,
            us_per_interval=1000 * cycles[k] / intervals,
            pct_tpot=100 * cycles[k] / sum(cycles.values()),
        )
        for k in CYCLE
    ]
    return summary, details, parts, rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--af16", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    root, ref, out = (p.resolve() for p in (args.repo, args.af16, args.output))
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    sys.dont_write_bytecode = True
    if not sys.path or sys.path[0] != str(root):
        sys.path.insert(0, str(root))
    from frontier.performance import build_direct_m2n
    from experiments.heterogeneous import ideal
    from frontier.performance.sol_options import sol_metadata
    from frontier.performance.hpp2_sol import DEFAULT_SOL

    spec = json.loads((ref / "scenario.json").read_bytes())
    if (
        spec["scenario"] != ideal.SCENARIO
        or not spec["ideal"]
        or spec["sol"] != sol_metadata(DEFAULT_SOL)["sol"]
    ):
        raise ValueError("Supply a default V7.1 resident AF16 run")
    profile = build_direct_m2n.build()
    if profile != json.loads((root / "data/profiles/direct_m2n_profile.json").read_bytes()):
        raise ValueError("Profile differs from its source")
    points = read_csv(ref / "points.csv")
    if len(points) != 456 or {source_key(r) for r in points} != set(ideal.keys()):
        raise ValueError("Expected the complete 16-card experiment")
    linear = {
        int(r["num_tokens"]): r
        for r in read_csv(root / "data/profiling/compute/h200/Qwen3-4B/linear_op_kernel_only.csv")
        if int(r["num_tensor_parallel_workers"]) == 2
    }
    summary, detail, parts, steps = [], [], [], []
    for config in CONFIGS:
        name, group, *setting = config
        target = next(r for r in points if source_key(r) == tuple(config[1:]))
        if name.endswith("_peak"):
            check(max(float(r["tps"]) for r in points if r["group"] == group), target["tps"], name)
        s, d, p, w = analyze(config, target, linear)
        summary.append(s)
        detail.extend(d)
        parts.extend(p)
        steps.extend(w)
        print(
            f"{name}  {s['ffn_us_per_interval']:.4f} us / {s['tpot_ms']*1000:.4f} us"
            f"  {s['ffn_pct_tpot']:.4f}% of TPOT  {s['decode_ffn_pct_e2e']:.4f}% of E2E"
        )
    out.mkdir(parents=True, exist_ok=False)
    for filename, rows in [
        ("summary", summary),
        ("ffn_stages", detail),
        ("tpot_breakdown", parts),
        ("steps", steps),
    ]:
        write_csv(out / (filename + ".csv"), rows)
    audit = dict(
        revision="V7.1",
        model="Qwen3-4B",
        script_sha256=digest(Path(__file__)),
        points_sha256=digest(ref / "points.csv"),
        profile_inputs=profile["input_sha256"],
        checks=[
            "FFN stages sum to FFN service at every active width",
            "36 FFN services for each executed step",
            "Each observed inter-token interval reproduced",
            "All component sums reproduce TPOT",
            "Every case matches stored AF16 TPS, TPS/user, TTFT, TPOT, E2E, elapsed time and work totals",
        ],
        step_count=len(steps),
        intertoken_count=sum(r["intervals"] for r in summary),
        raw_csv_sha256={x.name: digest(x) for x in sorted(out.glob("*.csv"))},
    )
    (out / "audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
