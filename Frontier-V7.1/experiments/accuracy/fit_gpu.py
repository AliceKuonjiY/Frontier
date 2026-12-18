"""Build H200 device-time curves from A01–A06 and four independent operator probes."""
import argparse
import csv
import gzip
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from frontier.performance.gpu import interpolate  # noqa: E402

LAYERS = 36
TPS = (1, 2, 4, 8)
GRAPHS = (1, 2, 4, 8, 16, 32, 64, 128)
EAGER = (512, 1024, 2048, 3584, 4096)
FILES = (
    "linear_op_kernel_only",
    "attention_kernel_only",
    "all_reduce_vllm_custom_ar",
    "kernel_gap",
)


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def events(path):
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def tp(r):
    return int(r["num_tensor_parallel_workers"])


def read_operators(directory):
    """Kernel-only layer sums, measured custom all-reduce, and gaps for each TP."""

    def scan(name):
        return rows(directory / (name + ".csv"))

    tables = {t: defaultdict(dict) for t in TPS}
    for r in scan("linear_op_kernel_only"):
        tab = tables[tp(r)]
        n = int(r["num_tokens"])
        if r["measurement_type"] != "KERNEL_ONLY" or r["profiling_precision"] != "FP8":
            raise ValueError("Expected kernel-only FP8 linear measurements")
        for key, value in r.items():
            if not key.endswith(".median"):
                continue
            name = key.split(".")[1]
            cost = float(value) * (1 if name == "emb" else LAYERS)
            group = (
                "gemm" if name.endswith("_proj") else "norm" if name.endswith("norm") else "misc"
            )
            tab[group][n] = tab[group].get(n, 0.0) + cost
    for r in scan("attention_kernel_only"):
        tab = tables[tp(r)]
        if r["measurement_type"] != "KERNEL_ONLY":
            raise ValueError("Expected kernel-only attention measurements")
        if int(r["kv_cache_size"]) == 512 and r["is_prefill"] == "False":
            key, n = "decode", int(r["batch_size"])
        elif (
            int(r["kv_cache_size"]) == 0
            and r["is_prefill"] == "True"
            and int(r["total_prefill_tokens"]) == 512 * int(r["batch_size"])
        ):
            key, n = "prefill", int(r["total_prefill_tokens"])
        else:
            continue
        tab[key][n] = float(r[f"time_stats.attn_{key}.median"]) * LAYERS
        tab[key + "_save"][n] = float(r["time_stats.attn_kv_cache_save.median"]) * LAYERS
    # The all-reduce input is one BF16 vector of width 2560 per token.
    for r in scan("all_reduce_vllm_custom_ar"):
        n, remainder = divmod(int(r["size"]), 2 * 2560)
        if remainder:
            raise ValueError("Unexpected Qwen3-4B all-reduce byte count")
        tables[int(r["num_workers"])]["ar"][n] = (
            float(r["time_stats.all_reduce.median"]) * 2 * LAYERS
        )
    for r in scan("kernel_gap"):
        if tp(r) not in tables:
            continue
        tab = tables[tp(r)]
        tab["gap"][r["execution_mode"]] = float(r["kernel_gap_us"]) / 1000
    return tables


def decode_kineto(runs, reference):
    """Measure warm linear+quant, all-reduce and RMSNorm in the modal CO graph."""
    folder = runs / "A06-R01-deep"
    keys = {
        (r["forward_id"], r["tp_rank"])
        for r in rows(folder / "gpu_forward.csv")
        if r["measurement_method"] == "kineto_gpu_user_annotation"
        and r["phase"] == "decode"
        and int(r["actual_num_tokens"]) == 16
    }
    totals = defaultdict(lambda: defaultdict(float))
    with gzip.open(folder / "gpu_kernels.csv.gz", "rt", encoding="utf-8-sig") as stream:
        for r in csv.DictReader(stream):
            key = r["forward_id"], r["tp_rank"]
            if key not in keys or r["cat"] != "kernel":
                continue
            group = r["op_category"]
            if "scaled_fp8_quant" in r["kernel_name"]:
                group = "gemm"
            elif group == "collective_allreduce":
                group = "ar"
            totals[key][group] += int(r["duration_ns"]) / 1e6
            totals[key]["kernel_count"] += 1
    if not keys or set(totals) != keys:
        raise ValueError("Missing CO graph kernel observations")
    scales = {}
    for group in ("gemm", "norm", "ar"):
        cost = median(t[group] for t in totals.values())
        if not cost > 0:
            raise ValueError(f"Missing {group} kernel class")
        scales[group] = cost / reference[group][16]
    return scales, int(median(t["kernel_count"] for t in totals.values())), len(keys)


def clean_anchors(runs):
    """Use GPU-critical forwards only. Avoid exposed host launches and concurrent pulls."""
    samples = {"graph": defaultdict(list), "eager": defaultdict(list)}
    for case in range(1, 7):
        for rep in range(1, 4):
            folder = runs / f"A{case:02d}-R{rep:02d}-light"
            pulls, batches = defaultdict(list), defaultdict(list)
            kv = folder / "kv_transfer_events.jsonl"
            if kv.exists():
                for e in events(kv):
                    if e["event"] == "kv_handoff_derived":
                        pulls[e["replica_id"]].append((e["pull_submit_ns"], e["recv_done_ns"]))
            for e in rows(folder / "gpu_forward.csv"):
                if e["measurement_method"] == "cuda_event":
                    batches[e["replica_id"], e["forward_id"]].append(e)
            for s in events(folder / "scheduler_steps.jsonl"):
                n = s["total_scheduled_tokens"]
                if not n:
                    continue
                role, replica = s["role"], s["replica_id"]
                ranks = batches[replica, s["forward_id"]]
                if (
                    len(ranks) != 2
                    or {int(r["tp_rank"]) for r in ranks} != {0, 1}
                    or any(int(r["actual_num_tokens"]) != n for r in ranks)
                ):
                    raise ValueError(
                        f"Unaligned GPU data in {folder.name}. Use the reviewed trace."
                    )
                start = min(int(r["cpu_forward_submit_ns"]) for r in ranks)
                end = max(int(r["cpu_forward_return_ns"]) for r in ranks)
                if any(b >= start and a <= end for a, b in pulls[replica]):
                    continue
                gpu = max(float(r["gpu_elapsed_ms"]) for r in ranks)
                host = (end - start) / 1e6
                # Reject the slow Python submission cluster on pure graph replay.
                if (
                    role in ("co", "d")
                    and not s["num_prefill_tokens"]
                    and n in GRAPHS
                    and host <= 0.10 * gpu
                ):
                    samples["graph"][n].append(gpu)
                # Short eager runs are launch-bound. Fit only large, pure P batches.
                if role == "p" and n in EAGER and n >= 2048 and host <= 0.95 * gpu:
                    samples["eager"][n].append(gpu)
    anchors = {
        mode: {n: median(values) for n, values in ts.items() if len(values) >= 10}
        for mode, ts in samples.items()
    }
    if any(len(points) < 2 for points in anchors.values()):
        raise ValueError("Too few uncontended light-trace shape anchors")
    return anchors, {mode: {n: len(ts[n]) for n in anchors[mode]} for mode, ts in samples.items()}


def lookup(table, n):
    axis = sorted(table)
    return interpolate(axis, [table[k] for k in axis], n)


def raw_time(tables, t, mode, n, scales, kernels):
    """Estimate the uncorrected device cost. No D queue or CPU launch terms."""
    tab = tables[t]
    graph = mode == "graph"
    attention = "decode" if graph else "prefill"
    cost = lookup(tab["misc"], n)
    for key in ["gemm", "norm"] + (["ar"] if t > 1 else []):
        cost += lookup(tab[key], n) * (scales[key] if graph else 1.0)
    cost += lookup(tab[attention], n) + lookup(tab[attention + "_save"], n)
    # Approximate gaps by the observed launch count. TP1 has no reductions.
    gaps = kernels - 1 - (2 * LAYERS if t == 1 else 0)
    return cost + gaps * tab["gap"]["cuda_graph" if graph else "eager"]


def fit(trace_root, profiles):
    tables = read_operators(profiles)
    scales, kernels, observed = decode_kineto(trace_root / "runs", tables[2])
    anchors, counts = clean_anchors(trace_root / "runs")
    curves = {
        str(t): {"decode_attention_ms": [tables[t]["decode"][n] for n in GRAPHS]} for t in TPS
    }
    for mode, sizes in (("graph", GRAPHS), ("eager", EAGER)):

        def estimate(t, n):
            return raw_time(tables, t, mode, n, scales, kernels)

        # Estimate a residual shared across TP from the measured TP2 device curve.
        # Extrapolate with operator deltas, not by extending the fitted slope.
        residual = {n: value - estimate(2, n) for n, value in anchors[mode].items()}
        for t in TPS:
            curves[str(t)][mode + "_ms"] = [
                estimate(t, n) + lookup(residual, min(n, max(residual))) for n in sizes
            ]
    return {
        "schema": 1,
        "model": "Qwen3-4B",
        "device": "H200",
        "graph_sizes": GRAPHS,
        "eager_sizes": EAGER,
        "by_tp": curves,
        "calibration": {
            "tp2_anchor_ms": anchors,
            "tp2_anchor_count": counts,
            "decode_kernel_scales": scales,
            "graph_kernel_count": kernels,
            "deep_tp_rank_forwards": observed,
            "probe_sha256": {
                f: hashlib.sha256((profiles / (f + ".csv")).read_bytes()).hexdigest() for f in FILES
            },
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace-root", type=Path, required=True)
    parser.add_argument("--profiles", type=Path, required=True)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "data/profiles/gpu_profile.json"
    )
    args = parser.parse_args()
    profile = fit(args.trace_root, args.profiles)
    args.output.write_text(
        json.dumps(profile, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )
