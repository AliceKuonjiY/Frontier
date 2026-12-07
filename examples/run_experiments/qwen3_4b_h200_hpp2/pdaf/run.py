"""Run the matched 16-card comparison or the B32 HPP2 host/card PCIe bandwidth sweep."""

import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

from config import PROFILE_PREFIX, command_for, load_upstream_driver, set_value
from metrics import ARMS, audit_run, read_rows, summarize, summarize_smoke_components, write_rows
from pcie import NETWORK_GB_S, PCIE_RATES_GB_S, audit_pcie, make_pcie_profile, summarize_pcie


HERE = Path(__file__).resolve().parent
BASE_COMMIT = "a1afa39dabdf998c350cbf9119fdef9fafd493c1"
RUNS = {f"PD-B{batch}-R{index:02d}": batch for batch in (16, 32, 64) for index in range(1, 6)}
SWEEP_RUN = "PD-B32-R01"


def read_traces(path, run_ids):
    traces = defaultdict(list)
    for row in read_rows(path):
        if row["run_id"] in run_ids:
            traces[row["run_id"]].append(row)
    for run_id in run_ids:
        batch = RUNS[run_id]
        rows = sorted(traces[run_id], key=lambda row: int(row["request_seq"]))
        if [int(row["request_seq"]) for row in rows] != list(range(1, batch + 1)):
            raise ValueError(f"{path}: expected request_seq 1..{batch} in {run_id}")
        for row in rows:
            arrival = float(row["arrival_offset_ms"])
            if not math.isfinite(arrival) or arrival < 0 or (int(row["prompt_tokens"]), int(row["output_tokens"])) != (512, 64):
                raise ValueError(f"{run_id}: invalid workload at request {row['request_seq']}")
        traces[run_id] = rows
    return traces


def prepare(args, traces):
    """Use one kernel profile path pattern for both hardware types, as in the original run."""
    profiles = {
        "h200": args.data / "profiles/linear_op_kernel_only.csv",
        "hpp2": args.repo / "data/profiling/compute/hpp2/Qwen3-4B/linear_op_kernel_only.csv",
    }
    for device, path in profiles.items():
        dst = args.output / "profiles" / device / "Qwen3-4B" / path.name
        dst.parent.mkdir(parents=True)
        shutil.copyfile(path, dst)
    inputs = {"requests.csv": args.data / "requests.csv", **profiles}
    manifest = {
        "reference_commit": BASE_COMMIT, "python": sys.version,
        "mode": args.mode, "run_ids": sorted(traces),
        "inputs_sha256": {key: hashlib.sha256(path.read_bytes()).hexdigest() for key, path in inputs.items()},
    }
    if args.mode == "sweep":
        manifest.update(da_df_network_GB_s=NETWORK_GB_S, hpp2_pcie_GB_s=PCIE_RATES_GB_S)
    (args.output / "inputs.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    folder = args.output / "traces"
    folder.mkdir()
    for run_id, rows in traces.items():
        write_rows(folder / f"{run_id}.csv", [{
            "arrived_at": float(row["arrival_offset_ms"]) / 1000,
            "num_prefill_tokens": row["prompt_tokens"], "num_decode_tokens": row["output_tokens"],
            "session_id": row["request_seq"],
        } for row in rows])


def run_trial(args, driver, arm, run_id, trace, gbps, folder, pcie_rate=None):
    folder.mkdir(parents=True)
    command = command_for(driver, args.repo, args.output, arm, run_id, len(trace),
                          args.output / "traces" / f"{run_id}.csv", folder, args.workers, gbps)
    single_token_ms = (0.0, 0.0)  # The H200 control uses direct RDMA and resident weights.
    if pcie_rate is not None:
        profile, single_token_ms = make_pcie_profile(args.repo, folder, pcie_rate)
        set_value(command, PROFILE_PREFIX + "cpu_overhead_kernel_only_input_file", profile)
    (folder / "command.json").write_text(json.dumps(command, indent=2), encoding="utf-8")
    env = dict(os.environ, PYTHONUTF8="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
    log_path = folder / "console.log"
    with log_path.open("w", encoding="utf-8") as log:
        completed = subprocess.run(command, cwd=args.repo, env=env, stdout=log, stderr=subprocess.STDOUT)
    if completed.returncode:
        raise RuntimeError(f"Frontier exited {completed.returncode} for {run_id}/{arm}; see {log_path}")
    summary = audit_run(arm, run_id, trace, folder, gbps)
    if args.mode == "sweep":
        audit_pcie(folder, summary, pcie_rate, single_token_ms)
        print(f"{folder.name} {run_id}: {summary['output_tps']:.3f} output tokens/s", flush=True)
    else:
        print(f"{arm} {run_id} {gbps / 8:g} GB/s   {summary['output_tps']:.3f} tokens/s", flush=True)
    return summary


def sweep(args, driver, trace):
    network_gbps = NETWORK_GB_S * 8
    control = run_trial(args, driver, ARMS[0], SWEEP_RUN, trace, network_gbps, args.output / "h200_control")
    scenarios = []
    for rate in PCIE_RATES_GB_S:
        folder = args.output / f"hpp2_pcie_{rate}"
        scenarios.append(run_trial(args, driver, ARMS[1], SWEEP_RUN, trace, network_gbps, folder, rate))
    summarize_pcie(args.output, control, scenarios)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("pair", "sweep"))
    parser.add_argument("--repo", type=Path, default=HERE.parents[3], help="Frontier checkout")
    parser.add_argument("--data", type=Path, required=True, help="directory containing requests.csv and profiles/")
    parser.add_argument("--output", type=Path, required=True, help="new or empty output directory")
    parser.add_argument("--run-id", choices=sorted(RUNS), action="append", help="one PD trace for pair; repeatable")
    parser.add_argument("--workers", type=int, default=1, help="parallel jobs for random forest training")
    args = parser.parse_args()
    args.repo, args.data, args.output = (p.resolve() for p in (args.repo, args.data, args.output))
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.mode == "sweep" and args.run_id:
        parser.error("sweep uses the fixed PD-B32-R01 trace")
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error("--output must be new or empty")
    run_ids = [SWEEP_RUN] if args.mode == "sweep" else sorted(set(args.run_id or RUNS))
    traces = read_traces(args.data / "requests.csv", run_ids)
    driver = load_upstream_driver(args.repo)
    args.output.mkdir(exist_ok=True, parents=True)
    prepare(args, traces)
    if args.mode == "sweep":
        sweep(args, driver, traces[SWEEP_RUN])
    else:
        rounds = []
        for run_id in run_ids:
            for arm in ARMS:
                rounds.append(run_trial(args, driver, arm, run_id, traces[run_id], 144, args.output / arm / run_id))
        summarize(args.output, rounds)
        summarize_smoke_components(args.output)


if __name__ == "__main__":
    main()
