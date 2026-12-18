"""Paired online AF16 traces for the two 25 QPS HPP2 frontier points.

Run python -m visualization.poisson_pair --out PATH from the project root.
Time is absolute in ms. Decode rows store start, stage end, actual commit,
request IDs and sparse [layer, FFN wait] entries. Each request lists the
zero-based local decode steps that produced its 64 client token timestamps.
"""
import argparse
import csv
import json
import math
from pathlib import Path

from experiments.qps import online
from frontier.engine.engine import Engine, LAYERS, OUTPUT

QPS = 25
SPLITS = ((4, 4, 8), (2, 6, 8))
SEEDS = (46, 42, 43, 44, 45)


class LayerLog:
    """Validate the engine's recorded layer events and keep sparse waits."""
    def __init__(self):
        self.open = {}
        self.waits = {}
        self.count = 0
        self.last_end = 0
        self.sum_wait = 0.0

    def begin(self, replica, time, budget):
        att = budget["attention_ms"] / LAYERS
        wire = (budget["wire_ms"] + budget["startup_ms"]) / (2 * LAYERS)
        ffn = budget["ffn_device_ms"] / LAYERS
        self.open[replica] = (time, 1, time + att + wire, att, wire, ffn)
        self.waits[replica, time] = []

    def append(self, event):
        w = event["replica"]
        start, i, at, att, wire, ffn = self.open[w]
        wait = event["start_ms"] - event["arrival_ms"]
        begin = at + wait
        finish = begin + ffn
        if (event["step_start_ms"] != start or i != event["layer"] or event["slot"] != 0
                or wait < 0 or begin < self.last_end or at != event["arrival_ms"]
                or begin != event["start_ms"] or finish != event["end_ms"]):
            raise RuntimeError(f"Layer replay mismatch at A{w}, {start} ms, layer {i}")
        self.count += 1
        self.last_end = finish
        if wait:
            self.waits[w, start].append([i, wait])
            self.sum_wait += wait
        if i == LAYERS:
            del self.open[w]
        else:
            self.open[w] = (start, i+1, finish + 2*wire + att, att, wire, ffn)


def collect_layers(steps, events, costs):
    """Join completed steps and layer records without changing the scheduler."""
    widths = {(int(row["worker"][1:]), row["start_ms"]): len(row["requests"])
              for row in steps if row["stage"] == "attention_ffn"}
    log = LayerLog()
    for event in events:
        if event["layer"] == 1:
            replica, start = event["replica"], event["step_start_ms"]
            log.begin(replica, start, costs[widths.pop((replica, start))])
        log.append(event)
    if widths:
        raise RuntimeError("Missing FFN layers for a recorded step")
    return log


def capture(times, seed, split, expected):
    p, a, f = split
    e = Engine.for_af16("hpp2", p, a, f, keep_steps=True, keep_details=True,
                        bandwidth=online.BANDWIDTH, hop_us=online.HOP_US)
    inputs = [(t, i % e.layout.p, i % e.layout.d) for i, t in enumerate(times)]
    result = e.run_arrival_trace(inputs)
    details, totals, req = result["details"], result["totals"], result["requests"]
    begin = online.WARMUP * 1000
    metrics = dict(group="hpp2", p=p, a=a, f=f, qps=QPS, seed=seed,
                   trace_sha256=online.digest(times), trace_size=len(times),
                   **online.window_metrics(req, begin, begin + online.WINDOW*1000))
    if {k: str(v) for k, v in metrics.items()} != expected:
        raise RuntimeError(f"Reference metrics mismatch {seed}, {split}")
    log = collect_layers(result["steps"], details["ffn_layers"], e.costs)
    if log.open or log.count != totals["f_layer_calls"] or log.sum_wait != totals["df_queue_ms"]:
        raise RuntimeError("Incomplete FFN trace")
    pre = [[] for _ in e.p]
    kv, dec, blocks, commits = ([[] for _ in e.d] for _ in range(4))
    for c in details["commits"]:
        commits[c["replica"]].append(c)
    for row in details["launch_blocks"]:
        blocks[row["replica"]].append([row["start_ms"], row["end_ms"], row["requests"]])
    for j in req:
        j.update(ready_ms=j["kv_end_ms"] + e.performance.kv_ready_ms, steps=[])
    for row in result["steps"]:
        w = int(row["worker"][1:])
        s, b, ids = row["start_ms"], row["end_ms"], row["requests"]
        if row["stage"] == "prefill":
            pre[w].append([s, b, ids])
            for i in ids:
                if req[i]["p"] != w or req[i]["prefill_end_ms"] != b:
                    raise RuntimeError("Incorrect prefill assignment")
                req[i]["prefill_start_ms"] = s
        elif row["stage"] == "kv":
            kv[w].append([s, b, ids])
            for i in ids:
                if (req[i]["d"], req[i]["kv_start_ms"], req[i]["kv_end_ms"]) != (w, s, b):
                    raise RuntimeError("Incorrect KV assignment")
        elif row["stage"] == "attention_ffn":
            idx = len(dec[w])
            commit = commits[w][idx]
            end = commit["commit_ms"]
            if commit["requests"] != ids or end < b:
                raise RuntimeError("Commit mismatch")
            dec[w].append([s, b, end, ids, log.waits.pop((w, s))])
            for i in ids:
                j = req[i]
                if j["d"] != w or j["tokens_ms"][len(j["steps"])] != end + e.performance.token_tail("d"):
                    raise RuntimeError("Wrong token time or replica")
                j["steps"].append(idx)
        else:
            raise RuntimeError(row["stage"])
    if log.waits or sum(map(len, dec)) * LAYERS != log.count:
        raise RuntimeError("Orphan layer records")
    for j in req:
        if len(j["steps"]) != OUTPUT or j["tokens_ms"] != details["tokens"][j["seq"]]:
            raise RuntimeError("Incomplete token mapping")
        j["first_step_ms"] = dec[j["d"]][j["steps"][0]][0]
        ts = [j[k] for k in ("arrival_ms", "prefill_start_ms", "prefill_end_ms", "kv_start_ms",
                             "kv_end_ms", "ready_ms", "first_step_ms", "first_ms", "last_ms", "end_ms")]
        if ts != sorted(ts):
            raise RuntimeError("Request timestamps out of order")
    delayed = sum(x[2] - x[1] for lane in dec for x in lane)
    blocked = sum(x[1] - x[0] for lane in blocks for x in lane)
    if not math.isclose(delayed + blocked, totals["d_blocked_ms"], abs_tol=1e-8):
        raise RuntimeError("Blocked time mismatch")
    print(seed, split, len(req), "requests,", log.count, "layers verified", flush=True)
    return dict(p=p, a=a, f=f, metrics=metrics, req=req, dec=dec, costs=e.costs, pre=pre, kv=kv, blocks=blocks)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    args = ap.parse_args(argv)
    src = online.ROOT / "results/poisson_qps_c"
    if json.loads((src/"parameters.json").read_bytes()) != online.parameters(online.RATES, online.SEEDS):
        raise ValueError("Incompatible archived study settings or profiles")
    with (src/"runs.csv").open(encoding="utf-8-sig", newline="") as fp:
        reference = {(int(r["seed"]), int(r["p"]), int(r["a"]), int(r["f"])): r for r in csv.DictReader(fp)
                     if r["group"] == "hpp2" and int(r["qps"]) == QPS}
    args.out.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        times = online.poisson_times(QPS, seed, 1000 * (online.WARMUP + online.WINDOW + online.GUARD))
        runs = [capture(times, seed, split, reference[(seed, *split)]) for split in SPLITS]
        doc = json.dumps(dict(seed=seed, runs=runs), separators=(",", ":"), allow_nan=False)
        path = args.out / f"seed{seed}.json"
        with path.open("x", encoding="utf-8") as fp:
            fp.write(doc)
        print(path, path.stat().st_size, flush=True)
        del runs, doc


if __name__ == "__main__":
    main()
