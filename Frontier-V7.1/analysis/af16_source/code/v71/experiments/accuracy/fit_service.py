"""Estimate marginal service costs from event spans. Does not load service TPS or TTFT labels."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[2]


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def stream(path):
    with path.open(encoding="utf-8-sig") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def busy_ms(intervals):
    """Union of observed D submit/poll intervals. Do not count overlap twice."""
    stop = total = 0
    for a, b in sorted(intervals):
        if b < a:
            raise ValueError("Noncausal KV interval")
        total += max(0, b - max(a, stop))
        stop = max(stop, b)
    return total / 1e6


def collect(folder, link, stats):
    clients = {a["request_id"]: a for a in stream(folder / "client/requests.jsonl")}
    first_wave = set()
    requests = defaultdict(dict)
    for e in stream(folder / "request_events.jsonl"):
        ts = e["ts_ns"]
        row = requests[e["request_id"]]
        key = e["role"], e["event"]
        row[key] = min(ts, row.get(key, ts))
    per_rep = defaultdict(list)
    for e in table(folder / "gpu_forward.csv"):
        if e["tp_rank"] == "0" and e["measurement_method"] == "cuda_event":
            per_rep[e["replica_id"]].append(e)
    by_step = {}
    for rep, seq in per_rep.items():
        ordered = sorted(seq, key=lambda e: int(e["step_id"]))
        for e in ordered:
            by_step[rep, e["step_id"]] = e
            if e["role"] != "d" and int(e["actual_num_tokens"]) == 512:
                host_span = (
                    int(e["cpu_forward_return_ns"]) - int(e["cpu_forward_submit_ns"])
                ) / 1e6
                stats[e["role"] + "_launch"].append(host_span)
        for a, b in zip(ordered, ordered[1:]):
            if int(a["actual_num_tokens"]) != int(b["actual_num_tokens"]) or a["phase"] != "decode":
                continue
            cycle = (int(b["cpu_forward_submit_ns"]) - int(a["cpu_forward_submit_ns"])) / 1e6
            gpu = float(a["gpu_elapsed_ms"])
            # Robust central step gap only. Large inter-step stalls are modeled in the KV queue.
            if 0 < cycle - gpu < 2 and gpu < 6:
                stats["dispatch_gap"].append(cycle - gpu)
    first = {}
    for rid, r in requests.items():
        role = "co" if ("co", "engine_receive") in r else "p"
        if ("client", "client_dispatch") not in r:
            continue
        rep = clients[rid]["replica_id" if role == "co" else "prefill_replica_id"]
        first[rep] = min(first.get(rep, (float("inf"), "")), (r["client", "client_dispatch"], rid))
    if link == "local":
        for arrival, rid in first.values():
            r = requests[rid]
            role = "co" if ("co", "engine_receive") in r else "p"
            stats["ingress"].append((r[role, "forward_begin"] - arrival) / 1e6)
            if role == "p":
                stats["p_first_tail"].append(
                    (r["client", "prefill_response_received"] - r["p", "forward_end"]) / 1e6
                )
            else:
                stats["co_tail"].append(
                    (r["client", "client_first_token_received"] - r["co", "forward_end"]) / 1e6
                )
        for r in requests.values():
            stats["close"].append(
                (r["client", "client_sse_done"] - r["client", "client_last_token_received"]) / 1e6
            )
            if ("d", "server_first_token_emitted") in r:
                stats["d_tail"].append(
                    (
                        r["client", "client_first_token_received"]
                        - r["d", "server_first_token_emitted"]
                    )
                    / 1e6
                )
        # Explicit joins to the reviewed P worker. Elapsed from worker start until
        # P response less max(launch, device) is a residual, not another GPU charge.
        seen = set()
        for rec in stream(folder / "scheduler_steps.jsonl"):
            if rec["role"] != "p" or rec["total_scheduled_tokens"] == 0:
                continue
            g = by_step[rec["replica_id"], str(rec["worker_step_seq"])]
            count = len(rec["request_ids"])
            if count < 2:
                continue
            if rec["replica_id"] not in seen:
                first_wave.update(rec["request_ids"])
                seen.add(rec["replica_id"])
            elapsed = [
                (
                    (
                        requests[q]["client", "prefill_response_received"]
                        - requests[q]["p", "forward_begin"]
                    )
                    / 1e6
                )
                for q in rec["request_ids"]
            ]
            stats["p_tail_per_request"].append(
                (median(elapsed) - float(g["gpu_elapsed_ms"])) / count
            )
    path = folder / "kv_transfer_events.jsonl"
    if not path.is_file():
        return
    spans = defaultdict(list)
    batch_submit = defaultdict(list)
    for e in stream(path):
        if e["event"] != "kv_handoff_derived":
            continue
        spans[e["replica_id"]].append((e["pull_submit_ns"], e["recv_done_ns"]))
        r = requests[e["request_id"]]
        # Lower envelope isolates front-end overhead from queuing behind other pulls.
        if e["request_id"] in {item[1] for item in first.values()}:
            stats[link + "_ready_to_worker"].append(
                (r["d", "forward_begin"] - e["recv_done_ns"]) / 1e6
            )
            client_first = r["client", "client_first_token_received"]
            client_send = r["client", "decode_request_sent"]
            worker = r["d", "forward_begin"]
            if link == "local":
                stats["local_to_pull"].append((e["pull_submit_ns"] - client_send) / 1e6)
                stats["local_worker_to_client"].append((client_first - worker) / 1e6)
            else:
                # Never subtract timestamps from different machines. Split
                # the remaining round trip symmetrically, as an assumption.
                receive = r["d", "engine_receive"]
                emit = r["d", "server_first_token_emitted"]
                rtt = (client_first - client_send) - (emit - receive)
                if rtt < 0:
                    raise ValueError("Invalid client/worker round trip")
                stats["cross_rtt"].append(rtt / 1e6)
                stats["cross_to_pull"].append((e["pull_submit_ns"] - receive + rtt / 2) / 1e6)
                stats["cross_worker_to_client"].append((emit - worker + rtt / 2) / 1e6)
        if e["request_id"] in first_wave:
            batch_submit[e["replica_id"]].append(
                (e["pull_submit_ns"], r["client", "decode_request_sent"])
            )
    for group in batch_submit.values():
        if len(group) > 1:
            stats["group_submit"].append(
                (min(t for t, _ in group) - median(t for _, t in group)) / 1e6
            )
    for v in spans.values():
        stats[link + "_service"].append(busy_ms(v) / len(v))


def fit(a):
    cpu = table(a.profiles / "cpu_overheads_kernel_only.csv")
    host = {}
    for e in cpu:
        if int(e["num_prefill_tokens"]) == 0:
            key = e["tensor_parallel_degree"]
            host.setdefault(key, {})[e["batch_size"]] = sum(
                float(e[k + "_median"])
                for k in ["schedule", "prepare_inputs_e2e", "sampler_e2e", "process_model_outputs"]
            )
    eager = table(a.profiles / "cpu_overheads_coloc_pdd.csv")
    launch = {}
    for e in eager:
        if int(e["num_prefill_tokens"]) == 512 and int(e["num_decode_tokens"]) == 0:
            launch[e["tensor_parallel_degree"]] = float(e["forward_launch_median"])
    stats = defaultdict(list)
    training = []
    for root, link, ids in [
        (
            a.local,
            "local",
            ["A%02d-R%02d-light" % (i, j) for i in range(1, 7) for j in range(1, 4)],
        ),
        (
            a.cross,
            "cross",
            ["T02-R01-light", "T03-R02-light", "T03-R03-light", "T04-R01-light", "T06-R01-light"],
        ),
    ]:
        for name in ids:
            folder = root / "runs" / name
            training.append(name)
            collect(folder, link, stats)
    m = {key: round(median(v), 6) for key, v in stats.items()}
    if any(v < 0 for v in m.values()):
        raise ValueError("Negative service cost")
    profile = dict(
        calibration_runs=training,
        medians_ms=m,
        counts={k: len(v) for k, v in stats.items()},
        sync_host_ms=host,
        launch_ms=launch,
        # Effective price for a 512-token request. Contains connector overhead.
        kv_bytes=36 * 2 * 8 * 128 * 2 * 512,
        local_wire_gbps=2984.0,
        local_wire_latency_ms=0.010943,
        cross_wire_gbps=272.4,
        cross_wire_latency_ms=0.050,
    )
    print(m, launch)
    a.output.write_text(json.dumps(profile, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for option in ("local", "cross", "profiles"):
        parser.add_argument("--" + option, type=Path, required=True)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "data/profiles/service_profile.json"
    )
    fit(parser.parse_args())
