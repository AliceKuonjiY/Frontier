"""AI Lab 8×H200 PD traces, native Frontier timing and measured replica routes."""

import argparse
from collections import defaultdict
import csv
import json
import math
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import sys
from unittest.mock import patch


HERE = Path(__file__).resolve().parent
ROLES = {"PREFILL": "prefill_replica", "DECODE": "decode_replica"}
RF_GRID = {"num_estimators": [250, 500, 750], "max_depth": [8, 16, 32],
           "min_samples_split": [2, 5, 10]}
RUN_ID = re.compile(r"PD-B(16|32|64)-R0[1-5]")
PROFILE_SOURCE_OVERRIDES = {
    "canonical": {},
    "archive": {
        "random_forrest_execution_time_predictor_config_kernel_gap_input_file": "{data}/profiles/kernel_gap.csv",
        "random_forrest_execution_time_predictor_config_linear_op_kernel_only_input_file": "{data}/profiles/linear_op_kernel_only.csv",
        "random_forrest_execution_time_predictor_config_cpu_overhead_input_file": "{data}/profiles/cpu_overheads.csv",
        "random_forrest_execution_time_predictor_config_cpu_overhead_kernel_only_input_file": "{data}/profiles/cpu_overheads_kernel_only.csv",
    },
}


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def load_inputs(data):
    requests = defaultdict(list)
    for row in read_csv(data / "requests.csv"):
        requests[row["run_id"]].append(row)
    measured = {}
    for row in read_csv(data / "pd_measured.csv"):
        run_id, tps = row["run_id"], float(row["measured_tps"])
        if run_id in measured or not math.isfinite(tps) or tps <= 0:
            raise ValueError(f"Invalid measured result for {run_id}")
        measured[run_id] = tps
    if not requests or set(requests) != set(measured):
        raise ValueError("requests.csv and pd_measured.csv must cover the same PD rounds")
    for run_id, rows in requests.items():
        match = RUN_ID.fullmatch(run_id)
        if not match or len(rows) != int(match.group(1)):
            raise ValueError(f"Unexpected round or request count: {run_id}")
        rows.sort(key=lambda row: int(row["request_seq"]))
        times = [float(row["arrival_offset_ms"]) for row in rows]
        if times[0] != 0 or any(not math.isfinite(t) for t in times) or times != sorted(times):
            raise ValueError(f"Invalid measured arrival offsets in {run_id}")
        for seq, row in enumerate(rows, 1):
            if (int(row["request_seq"]), int(row["prompt_tokens"]), int(row["output_tokens"])) != (seq, 512, 64):
                raise ValueError(f"Unexpected request sequence or length: {run_id} #{seq}")
            if row["prefill_replica"] not in ("P-0", "P-1") or row["decode_replica"] not in ("D-0", "D-1"):
                raise ValueError(f"Unexpected TP2 replica label: {run_id} #{seq}")
    return requests, measured


def prepare(folder, rows, data, workers, repo, profile_source):
    folder.mkdir(parents=True, exist_ok=True)
    config = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
    overrides = PROFILE_SOURCE_OVERRIDES[profile_source]
    flags = []
    substitutions = dict(data=data, output=folder.parent, round=folder, run_id=folder.name, workers=workers, repo=repo)
    for name, config_value in config.items():
        value = overrides.get(name, config_value)
        flags.append("--" + name)
        if value is None:
            continue
        values = value if isinstance(value, list) else [value.format(**substitutions)]
        if isinstance(value, str) and any(key in value for key in ("{data}", "{output}", "{round}", "{repo}")):
            path = Path(values[0]).resolve()
            if name.endswith("_input_file") and not path.is_file():
                raise FileNotFoundError(path)
            values = [str(path)]
        flags.extend(values)
    write_csv(folder / "trace.csv", [
        dict(arrived_at=float(r["arrival_offset_ms"]) / 1000, num_prefill_tokens=r["prompt_tokens"],
             num_decode_tokens=r["output_tokens"], session_id=r["request_seq"]) for r in rows
    ])
    write_csv(folder / "routes.csv", [
        dict(session_id=r["request_seq"], prefill_replica=r["prefill_replica"], decode_replica=r["decode_replica"])
        for r in rows
    ])
    (folder / "command.json").write_text(json.dumps(
        dict(frontier_flags=flags, effective_default_grid=RF_GRID, cv=3, profile_source=profile_source), ensure_ascii=False, indent=2
    ) + "\n", encoding="utf-8")


def worker(repo, folder):
    sys.path.insert(0, str(repo))
    from frontier.config.execution_time_predictor_config import RandomForrestExecutionTimePredictorConfig
    from frontier.main import main as simulate
    from frontier.scheduler.cluster_scheduler.round_robin_cluster_scheduler import RoundRobinClusterScheduler

    if Path(sys.modules["frontier.main"].__file__).resolve() != repo / "frontier" / "main.py":
        raise RuntimeError(f"Frontier was imported from a different checkout than {repo}")
    defaults = RandomForrestExecutionTimePredictorConfig()
    if any(getattr(defaults, key) != value for key, value in RF_GRID.items()):
        raise ValueError("Frontier RF defaults differ from the grid used for this experiment")
    routes = {int(r["session_id"]): r for r in read_csv(folder / "routes.csv")}
    native_place = RoundRobinClusterScheduler._schedule_lane_round_robin

    def measured_placement(scheduler):
        planned = native_place(scheduler)
        role = ROLES[scheduler._cluster_type.name]
        replicas = sorted(scheduler._cluster.replicas)
        if len(replicas) != 2:
            raise ValueError(f"Expected exactly two replicas for {role}")
        return [(replicas[int(routes[req.session_id][role][-1])], lane, req) for _, lane, req in planned]

    flags = json.loads((folder / "command.json").read_text(encoding="utf-8"))["frontier_flags"]
    with patch.object(RoundRobinClusterScheduler, "_schedule_lane_round_robin", measured_placement), \
         patch.object(sys, "argv", ["frontier.main", *flags]):
        simulate()


def audit(folder, rows, measured):
    metrics_path, = (folder / "metrics").rglob("system_metrics.json")
    native = json.loads(metrics_path.read_text(encoding="utf-8"))
    throughput = native["throughput_metrics"]
    expected = len(rows)
    if (native["simulation_metadata"]["completed_requests"], throughput["total_decode_tokens_generated"]) != (expected, 64 * expected):
        raise ValueError(f"Unfinished requests or incorrect output count: {folder.name}")
    metrics = read_csv(metrics_path.with_name("request_metrics.csv"))
    sessions = {r["request_session_id"]: r for r in metrics}
    if len(metrics) != expected or set(sessions) != {r["request_seq"] for r in rows}:
        raise ValueError(f"Native request identifiers differ from trace: {folder.name}")
    steps = defaultdict(lambda: defaultdict(list))
    replicas = defaultdict(set)
    with metrics_path.with_name("frontier_stage_batch_ledger.jsonl").open(encoding="utf-8") as events:
        for line in events:
            event = json.loads(line)
            role, replica = event["cluster_type"], event["replica_id"]
            replicas[role].add(replica)
            for rid, count in zip(event["request_ids"], event["request_num_tokens"], strict=True):
                steps[str(rid)][role].append((replica, count))
    if set(replicas) != set(ROLES) or any(len(ids) != 2 for ids in replicas.values()):
        raise ValueError(f"Expected both TP2 replicas to be active in both stages: {folder.name}")
    elapsed_ms = 0
    request_checks = []
    for row in rows:
        session = sessions[row["request_seq"]]
        elapsed_ms += 1000 * float(session["request_inter_arrival_delay"] or 0)
        stages = steps[session["Request Id"]]
        for role, field in ROLES.items():
            replica = sorted(replicas[role])[int(row[field][-1])]
            if {rid for rid, _ in stages[role]} != {replica}:
                raise ValueError(f"{folder.name} #{row['request_seq']} {role} route mismatch")
        decode = stages["DECODE"]
        prefill_tokens = sum(count for _, count in stages["PREFILL"])
        arrival_error = elapsed_ms - float(row["arrival_offset_ms"])
        if abs(arrival_error) > 1e-8 or prefill_tokens != 512 or len(decode) != 64 or any(n != 1 for _, n in decode):
            raise ValueError(f"{folder.name} #{row['request_seq']} arrival or token audit failed")
        request_checks.append(dict(run_id=folder.name, request_seq=row["request_seq"],
            arrival_error_ms=arrival_error, prefill_replica=row["prefill_replica"], decode_replica=row["decode_replica"],
            prefill_tokens=prefill_tokens, decode_steps=len(decode), first_token_stage="DECODE", output_tokens=len(decode)))
    rate = float(throughput["decode_tokens_per_second"])
    if not math.isfinite(rate) or rate <= 0:
        raise ValueError(f"Invalid throughput in {metrics_path}")
    return dict(run_id=folder.name, batch=expected, output_tokens=64 * expected, matched_route_tps=rate,
                measured_tps=measured, absolute_relative_error_pct=100 * abs(rate / measured - 1)), request_checks


def grouped(rounds):
    groups = []
    for batch in sorted({r["batch"] for r in rounds}):
        members = [r for r in rounds if r["batch"] == batch]
        base = median(r["measured_tps"] for r in members)
        forecast = median(r["matched_route_tps"] for r in members)
        groups.append(dict(deployment="PD", batch_requests=batch, purpose="diagnostic" if batch == 32 else "holdout",
            completed_rounds=len(members), measured_output_tps_median=base,
            strict_default_rf_measured_route_output_tps_median=forecast, absolute_relative_error_pct=100 * abs(forecast / base - 1)))
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=HERE.parents[3], help="Frontier checkout (default inferred from examples/)")
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--run-id", action="append", help="Select a round; repeat to select several (default: all)")
    parser.add_argument("--workers", type=int, default=8, help="Random forest GridSearchCV training jobs")
    parser.add_argument(
        "--profile-source",
        choices=("canonical", "archive"),
        default="canonical",
        help="Use the merged 1210 data/profiling tables (default) or the 1209 inputs/profiles archive",
    )
    parser.add_argument("--prepare-only", action="store_true", help="Generate traces, routes and commands without training or simulation")
    parser.add_argument("--worker-round", help=argparse.SUPPRESS)
    args = parser.parse_args()
    repo, data, out = (p.resolve() for p in (args.repo, args.data, args.output))
    if args.worker_round:
        worker(repo, out / args.worker_round)
        return
    if not (repo / "frontier/main.py").is_file() or args.workers < 1:
        parser.error("Supply a Frontier checkout and a positive --workers value")
    requests, measured = load_inputs(data)
    ids = args.run_id or sorted(requests)
    if len(set(ids)) != len(ids) or set(ids) - requests.keys():
        parser.error("Expected distinct --run-id values present in requests.csv")
    if (out / "route_pd_rounds.csv").exists():
        parser.error("This output already contains a previous score; use a fresh output directory")
    if any((out / run_id / "metrics").exists() for run_id in ids):
        parser.error("Selected rounds already have simulation outputs; use a fresh output directory")
    env = dict(os.environ, PYTHONUTF8="1", PYTHONHASHSEED="42", OPENBLAS_NUM_THREADS="1",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    rounds, audits = [], []
    for run_id in ids:
        folder = out / run_id
        prepare(folder, requests[run_id], data, args.workers, repo, args.profile_source)
        if args.prepare_only:
            continue
        command = [sys.executable, "-B", str(Path(__file__).resolve()), "--repo", str(repo),
                   "--data", str(data), "--output", str(out), "--worker-round", run_id]
        print(f"Running {run_id}; log: {folder / 'frontier.log'}", flush=True)
        with (folder / "frontier.log").open("w", encoding="utf-8") as log:
            subprocess.run(command, cwd=repo, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        result, checks = audit(folder, requests[run_id], measured[run_id])
        rounds.append(result)
        audits.extend(checks)
    if rounds:
        write_csv(out / "route_pd_rounds.csv", rounds)
        write_csv(out / "pd_strict_grouped.csv", grouped(rounds))
        write_csv(out / "pd_request_audit.csv", audits)


if __name__ == "__main__":
    main()
