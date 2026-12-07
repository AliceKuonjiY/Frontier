"""Audit native request/transfer ledgers and aggregate round-level comparisons."""

from collections import Counter, defaultdict
import csv
import json
import math
from statistics import median


ARMS = ("h200_tp4x2", "hpp2_tp16_ws2")


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def json_lines(path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            yield json.loads(line)


def audit_run(arm, run_id, trace, output, bandwidth_gbps):
    ground_file, = output.rglob("metrics_ground_truth.jsonl")
    metric_file, = output.rglob("system_metrics.json")
    ledger, = output.rglob("frontier_transfer_ledger.jsonl")
    completions = sorted(
        [row for row in json_lines(ground_file) if row["event_type"] == "request_completion"],
        key=lambda row: int(row["request_id"]),
    )
    native = json.loads(metric_file.read_text(encoding="utf-8"))
    if len(trace) != len(completions) or native["simulation_metadata"]["completed_requests"] != len(trace):
        raise ValueError(f"Incomplete drain: {arm} {run_id}: {len(completions)}/{len(trace)}")
    routes = {}
    kv_cost_ms = []
    wires = Counter()
    for row in json_lines(ledger):
        if row["transfer_kind"] == "kv_cache":
            if not row["target_bound"]:
                raise ValueError(f"KV target not bound: {arm} {run_id} {row}")
            kv_cost_ms.append(row["duration_ms"])
            for request_id in row["request_ids"]:
                routes[request_id] = row["source_replica_id"], row["target_replica_id"]
        if row["transfer_kind"] == "m2n":
            wires[row["pipeline_stage"]] += 1
            if not math.isclose(row["duration_ms"], row["bytes"] * 8 / (bandwidth_gbps * 1_000_000), abs_tol=1e-8):
                raise ValueError(f"A-F transport cost changed in {arm} {run_id}: {row}")
    if not wires["attn_to_ffn"] or not wires["ffn_to_attn"]:
        raise ValueError(f"Missing transfers in {output}")
    p_replicas = sorted({value[0] for value in routes.values()})
    da_replicas = sorted({value[1] for value in routes.values()})
    verified = []
    for sim, actual in zip(completions, trace, strict=True):
        if not (
            math.isclose(sim["arrived_at_ms"], float(actual["arrival_offset_ms"]), abs_tol=1e-8)
            and sim["num_prefill_tokens"] == 512 and sim["num_decode_tokens"] == 64
        ):
            raise ValueError(f"Trace request mismatch: {arm} {run_id}: {sim}")
        p_replica, da_replica = routes[sim["request_id"]]
        first = sim["first_decode_token_completed_at_ms"]
        last = sim["completed_at_ms"]
        verified.append({
            "request_id": actual["request_seq"], "prefill_replica": p_replicas.index(p_replica),
            "decode_attn_replica": da_replicas.index(da_replica),
            "prefill_replica_native_id": p_replica, "decode_attn_replica_native_id": da_replica,
            "ai_lab_prefill_replica": actual["prefill_replica"], "ai_lab_decode_replica": actual["decode_replica"],
            "arrived_at_ms": sim["arrived_at_ms"], "prefill_completed_at_ms": sim["prefill_completed_at_ms"],
            "first_output_ms": first, "last_output_ms": last, "decode_tokens": sim["num_decode_tokens"],
            "ttft_ms": first - sim["arrived_at_ms"],
            "tpot_ms_per_token": (last - first) / 63,
            "e2e_ms": last - sim["arrived_at_ms"],
        })
    if len(p_replicas) != 2 or len(da_replicas) != 2:
        raise ValueError(f"Unexpected native P/DA placement: {arm} {run_id} {p_replicas=} {da_replicas=}")
    write_rows(output / "requests_verified.csv", verified)
    duration = max(r["last_output_ms"] for r in verified) - min(r["arrived_at_ms"] for r in verified)
    decoded = sum(r["decode_tokens"] for r in verified)
    if native["throughput_metrics"]["total_decode_tokens_generated"] != decoded:
        raise ValueError(f"Native reported token count differs for {arm} {run_id}")
    throughput = decoded * 1000 / duration
    reported = float(native["throughput_metrics"]["decode_tokens_per_second"])
    if not math.isclose(throughput, reported, abs_tol=1e-6):
        raise ValueError(f"Native throughput differs from observed completion timing: {reported=} {throughput=}")
    row = {
        "arm": arm, "run_id": run_id, "batch_requests": len(trace),
        "physical_cards": 16, "output_tokens": decoded, "output_tps": throughput,
        "ttft_p50_ms": median(r["ttft_ms"] for r in verified),
        "tpot_p50_ms_per_token": median(r["tpot_ms_per_token"] for r in verified),
        "e2e_p50_ms": median(r["e2e_ms"] for r in verified),
        "requests_with_prefill_timed_first_output": sum(r["prefill_completed_at_ms"] == r["first_output_ms"] for r in verified),
        "kv_median_ms": median(kv_cost_ms), "attn_to_ffn_events": wires["attn_to_ffn"],
        "ffn_to_attn_events": wires["ffn_to_attn"],
    }
    write_rows(output / "round_summary.csv", [row])
    return row


def summarize(root, rounds):
    write_rows(root / "rounds.csv", rounds)
    paired = []
    by_run = defaultdict(dict)
    for row in rounds:
        by_run[row["run_id"]][row["arm"]] = row
    for run_id, by_arm in sorted(by_run.items()):
        left, right = (by_arm[arm] for arm in ARMS)
        p, da = 0, 0
        route_files = [root / arm / run_id / "requests_verified.csv" for arm in ARMS]
        for left_req, right_req in zip(*(read_rows(path) for path in route_files), strict=True):
            if left_req["request_id"] != right_req["request_id"]:
                raise ValueError(f"Pair request IDs differ for {run_id}")
            p += left_req["prefill_replica"] != right_req["prefill_replica"]
            da += left_req["decode_attn_replica"] != right_req["decode_attn_replica"]
        pair = {"run_id": run_id, "batch_requests": left["batch_requests"],
                "different_prefill_routes": p, "different_decode_attn_routes": da}
        for metric in ("output_tps", "ttft_p50_ms", "tpot_p50_ms_per_token", "e2e_p50_ms"):
            pair[f"h200_{metric}"] = left[metric]
            pair[f"hpp2_{metric}"] = right[metric]
            pair[f"hpp2_vs_h200_{metric}_pct"] = 100 * (right[metric] / left[metric] - 1)
        paired.append(pair)
    write_rows(root / "matched_rounds.csv", paired)
    grouped = []
    for batch in sorted({row["batch_requests"] for row in paired}):
        members = [row for row in paired if row["batch_requests"] == batch]
        group = {"batch_requests": batch, "matched_rounds": len(members)}
        for metric in ("output_tps", "ttft_p50_ms", "tpot_p50_ms_per_token", "e2e_p50_ms"):
            for label in ("h200", "hpp2"):
                key = f"{label}_{metric}"
                group[key] = median(row[key] for row in members)
            group[f"hpp2_vs_h200_{metric}_pct"] = 100 * (group[f"hpp2_{metric}"] / group[f"h200_{metric}"] - 1)
        group["different_prefill_routes"] = sum(row["different_prefill_routes"] for row in members)
        group["different_decode_attn_routes"] = sum(row["different_decode_attn_routes"] for row in members)
        grouped.append(group)
    write_rows(root / "grouped.csv", grouped)


def summarize_smoke_components(root):
    columns = (
        "mlp_layer_up_proj_execution_time", "mlp_layer_act_execution_time",
        "mlp_layer_down_proj_execution_time", "mlp_all_reduce_time",
        "prepare_inputs_e2e_time", "process_model_outputs_time",
    )
    output = []
    for arm in ARMS:
        folder = root / arm / "PD-B32-R01"
        stage_files = list(folder.rglob("frontier_stage_batch_ledger.jsonl"))
        if len(stage_files) != 1:
            return
        shapes = defaultdict(list)
        for row in json_lines(stage_files[0]):
            if row["cluster_type"] == "DECODE_FFN":
                width = sum(row["request_num_tokens"])
                shapes[width].append(row["execution_time"]["component_ledger_ms"])
        if sum(width * len(stages) for width, stages in shapes.items()) != 32 * 63 * 36:
            raise ValueError(f"Unexpected smoke FFN work total for {arm}")
        for width, stages in sorted(shapes.items()):
            output.append({
                "arm": arm, "run_id": "PD-B32-R01", "effective_tokens": width,
                "stage_count": len(stages),
                **{f"{key}_p50_us": 1000 * median(float(stage.get(key, 0)) for stage in stages)
                   for key in columns},
            })
    write_rows(root / "smoke_ffn_components.csv", output)
