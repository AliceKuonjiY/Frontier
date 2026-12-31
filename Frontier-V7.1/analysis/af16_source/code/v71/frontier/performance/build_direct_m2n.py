"""Build the H200 graph split and audit the V7.1 HPP2 SOL assumptions.

No measured throughput, request latencies or Pareto outcomes are inputs.
"""
import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MODEL = ROOT / "data/profiles"
sys.path.insert(0, str(ROOT))
from frontier.performance.direct_m2n import LAYERS, VECTOR_BYTES, WIDTHS  # noqa: E402
from frontier.performance.hpp2_sol import audit_profile, device_cost  # noqa: E402


def indexed(path, predicate, key):
    with path.open(encoding="utf-8-sig", newline="") as f:
        out = {}
        for row in csv.DictReader(f):
            if predicate(row):
                k = int(row[key])
                if k in out:
                    raise ValueError(f"Duplicate {key}={k} in {path}")
                out[k] = row
        return out


def build():
    compute = ROOT / "data/profiling/compute/h200/Qwen3-4B"
    paths = dict(
        gpu=MODEL / "gpu_profile.json",
        linear=compute / "linear_op_kernel_only.csv",
        attention=compute / "attention_kernel_only.csv",
        gap=compute / "kernel_gap.csv",
        collective=ROOT / "data/profiling/network/h200_dgx/all_reduce_vllm_custom_ar.csv",
        sol=ROOT / "data/profiling/compute/hpp2/Qwen3-4B/linear_op_kernel_only.csv",
    )
    gpu = json.loads(paths["gpu"].read_bytes())
    scales = gpu["calibration"]["decode_kernel_scales"]

    def tp2(row):
        return int(row["num_tensor_parallel_workers"]) == 2

    linear = indexed(paths["linear"], tp2, "num_tokens")
    attn = indexed(paths["attention"], lambda r: tp2(r) and r["is_prefill"] == "False"
                   and r["is_mixed_batch"] == "False" and int(r["kv_cache_size"]) == 512, "batch_size")
    ar = indexed(paths["collective"], lambda r: int(r["num_workers"]) == 2, "size")
    gaps = indexed(paths["gap"], lambda r: tp2(r) and r["execution_mode"] == "cuda_graph",
                   "num_tensor_parallel_workers")
    gap = float(gaps[2]["kernel_gap_us"]) / 1000
    # A06 deep trace: two FP8 quantize+GEMM pairs, activation, one TP reduction.
    # The normalization before MLP remains on DA. One graph gap per removed launch.
    removed_launches = 2 * 2 + 1 + 1
    parts = {}
    for i, n in enumerate(gpu["graph_sizes"]):
        if n not in WIDTHS:
            continue
        row = linear[n]
        if row["measurement_type"] != "KERNEL_ONLY" or row["profiling_precision"] != "FP8":
            raise ValueError("Expected FP8 kernel-only linear inputs")
        kernel = float(attn[n]["time_stats.attn_decode.median"]) * LAYERS
        if not math.isclose(kernel, gpu["by_tp"]["2"]["decode_attention_ms"][i], abs_tol=1e-9):
            raise ValueError("Short KV measurements differ from the calibrated GPU model")
        gemm = sum(float(row["time_stats.mlp_" + k + "_proj.median"]) for k in ("up", "down"))
        parts[str(n)] = dict(
            mlp_projection_ms=LAYERS * scales["gemm"] * gemm,
            mlp_activation_ms=LAYERS * float(row["time_stats.mlp_act.median"]),
            mlp_reduce_ms=LAYERS * scales["ar"] * float(ar[n * VECTOR_BYTES]["time_stats.all_reduce.median"]),
            mlp_gap_ms=LAYERS * removed_launches * gap,
        )
        full = gpu["by_tp"]["2"]["graph_ms"][i]
        if not 0 < sum(parts[str(n)].values()) < full:
            raise ValueError(f"Invalid FFN budget at graph width {n}")
    # Reference amounts for auditing and existing readers only. Runtime evaluates
    # the actual width, TP and resource assumptions directly in device_cost().
    audit = audit_profile(paths["sol"])
    cost = {str(n): device_cost(n)["ffn_device_ms"] for n in WIDTHS}
    hashes = {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in paths.values()}
    return dict(schema=2, input_sha256=hashes, gpu_sha256=hashes["data/profiles/gpu_profile.json"],
                removed_launches_per_layer=removed_launches, offloaded_ms=parts, hpp2_device_ms=cost,
                hpp2_source="V7.1 analytic SOL and one TP16 ring per layer, default parameters",
                sol_audit=audit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=MODEL / "direct_m2n_profile.json")
    parser.add_argument("--check", action="store_true", help="Verify without writing")
    args = parser.parse_args()
    profile = build()
    if args.check:
        if json.loads(args.output.read_bytes()) != profile:
            raise SystemExit("Profile differs from pinned inputs")
        print("V7 Direct M2N profile verified")
    else:
        args.output.write_text(json.dumps(profile, indent=2, sort_keys=True, allow_nan=False) + "\n",
                               encoding="utf-8", newline="\n")
