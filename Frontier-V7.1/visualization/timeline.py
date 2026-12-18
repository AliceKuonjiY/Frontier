"""Export the unified engine's native events for the offline timeline viewer."""
import argparse
import json
import math
from pathlib import Path
from collections import defaultdict
from statistics import mean

if __package__:
    from . import replay_batch as rb
else:
    import replay_batch as rb

EXAMPLES = [
    (260, 44, "ffn20_30"),
    (200, 63, "high_only"),
    (220, 45, "ffn20_30"),
    (200, 42, "ffn20_30"),
    (250, 42, "ffn20_30"),
]


def capture(rate, seed, mode):
    from frontier.performance.residency import capacity
    from frontier.engine.arrivals import arrivals, unit_arrivals

    inputs = arrivals(unit_arrivals(seed, 128), rate)
    if not capacity("hpp2", 4, 4, 8, 128)["fits_170"]:
        raise ValueError("Timeline requires fully resident HPP2 FFN weights and activations")
    e = rb.experiment(mode, keep_details=True)
    result = e.run(inputs)
    details = result["details"]
    outputs = details["tokens"]
    completed = defaultdict(list)
    for event in details["commits"]:
        completed[event["replica"]].append(event)
    layers = defaultdict(list)
    for service in details["ffn_layers"]:
        if service["slot"] != 0:
            raise ValueError("Timeline expects one TP16 FFN replica")
        key = (service["replica"], service["step_start_ms"])
        layers[key].append(
            (service["layer"], service["arrival_ms"], service["start_ms"], service["end_ms"])
        )
    launch_blocks = [
        (r["replica"], r["start_ms"], r["end_ms"], r["requests"]) for r in details["launch_blocks"]
    ]
    m, t = result["metrics"], result["totals"]
    ids = dict(qps=rate, seed=seed, mode=mode)
    events, services, requests, tokens = [], [], [], []
    serial = defaultdict(int)
    pre = {}
    decs = defaultdict(list)
    compact = [[], []]
    compact_req = []
    for step in sorted(result["steps"], key=lambda x: x["start_ms"]):
        worker = step["worker"]
        w = int(worker[1:])
        stage = step["stage"]
        assert stage in ("prefill", "kv", "attention_ffn")
        idx = serial[w, stage]
        serial[w, stage] += 1
        jobs = step["requests"]
        n = len(jobs)
        s, b = step["start_ms"], step["end_ms"]
        end = b
        ready = active = op = graph = compute = reduce = af = att = queue = gap = ""
        if stage == "attention_ffn":
            commit = completed[w][idx]
            if commit["requests"] != jobs:
                raise ValueError("Decode commit does not match scheduled batch")
            end = commit["commit_ms"]
            ls = layers[w, s]
            assert len(ls) == 36 and end >= b and [x[0] for x in ls] == list(range(1, 37))
            active = n
            op = rb.mapped(n, mode)
            item = e.costs[n]
            graph = item["graph_width"]
            compute = item["hpp2_compute_ms"]
            reduce = item["hpp2_reduce_ms"]
            af = item["wire_ms"]
            att = item["attention_ms"]
            queue = sum(x[2] - x[1] for x in ls)
            gap = b - s - compute - reduce - af - att - queue
            assert abs(sum(x[3] - x[2] for x in ls) - compute - reduce) < 1e-7
            for layer, arrival, start, finish_time in ls:
                services.append(
                    dict(
                        **ids,
                        replica=w,
                        step=idx,
                        layer=layer,
                        active=n,
                        operator_width=op,
                        f_arrival_ms=arrival,
                        ffn_start_ms=start,
                        ffn_end_ms=finish_time,
                        ff_queue_us=(start - arrival) * 1000,
                        ff_service_us=(finish_time - start) * 1000,
                    )
                )
            for j in jobs:
                decs[j].append((s, idx, end, n, graph))
        if stage == "kv":
            ready = b + e.performance.kv_ready_ms
        if stage == "prefill":
            for j in jobs:
                pre[j] = s
        row = dict(
            **ids,
            replica=w,
            stage=stage,
            index=idx,
            start_ms=s,
            stage_end_ms=b,
            end_ms=end,
            duration_ms=b - s,
            commit_wait_ms=end - b,
            ready_ms=ready,
            request_count=n,
            active=active,
            operator_width=op,
            graph_width=graph,
            h200_attention_ms=att,
            hpp2_ops_ms=compute,
            hpp2_reduce_ms=reduce,
            m2n_ms=af,
            ffn_queue_ms=queue,
            cycle_overhead_ms=gap,
            request_ids=" ".join(map(str, jobs)),
        )
        events.append(row)
        compact[w].append(
            [
                {"prefill": 0, "kv": 1, "attention_ffn": 2}[stage],
                idx,
                round(s, 6),
                round(b, 6),
                round(end, 6),
                n,
                op or 0,
                graph or 0,
                jobs,
            ]
        )
    for j in result["requests"]:
        k = j["seq"]
        assert j["p"] == j["d"] == k % 2
        times = outputs[k]
        a = decs[k]
        assert len(a) == len(times) == 64
        assert times[0] == j["first_ms"] and times[-1] == j["last_ms"]
        ready = j["kv_end_ms"] + e.performance.kv_ready_ms
        milestones = [
            j["arrival_ms"],
            pre[k],
            j["prefill_end_ms"],
            j["kv_start_ms"],
            j["kv_end_ms"],
            ready,
            a[0][0],
            times[0],
            times[-1],
            j["end_ms"],
        ]
        assert all(x <= y + 1e-8 for x, y in zip(milestones, milestones[1:]))
        itls = [v - u for u, v in zip(times, times[1:])]
        assert abs(mean(itls) - j["tpot"]) < 1e-8
        for i, (at, (start, idx, end, count, g)) in enumerate(zip(times, a)):
            tokens.append(
                dict(
                    **ids,
                    seq=k,
                    replica=k % 2,
                    token=i + 1,
                    step=idx,
                    active=count,
                    graph_width=g,
                    step_start_ms=start,
                    commit_ms=end,
                    token_ms=at,
                    itl_ms=itls[i - 1] if i else "",
                )
            )
        requests.append(
            dict(
                **ids,
                **j,
                prefill_start_ms=pre[k],
                ready_ms=ready,
                first_step_ms=a[0][0],
                before_prefill_ms=pre[k] - j["arrival_ms"],
                after_ready_ms=a[0][0] - ready,
                max_itl_ms=max(itls),
                max_itl_token=itls.index(max(itls)) + 2,
            )
        )
        compact_req.append([round(x, 6) for x in milestones + [j["tpot"], max(itls)]])
    launch_wait = sum(end - start for _, start, end, _ in launch_blocks)
    commit_wait = sum(x["commit_wait_ms"] for x in events)
    assert math.isclose(commit_wait + launch_wait, t["d_blocked_ms"], abs_tol=1e-7), (
        rate,
        seed,
        commit_wait,
        launch_wait,
        t["d_blocked_ms"],
    )
    for i, (w, s, b, pending) in enumerate(launch_blocks):
        r = dict.fromkeys(events[0], "")
        r.update(
            **ids,
            replica=w,
            stage="blocked_launch",
            index=i,
            start_ms=s,
            stage_end_ms=b,
            end_ms=b,
            duration_ms=b - s,
            commit_wait_ms=0,
            request_count=len(pending),
            request_ids=" ".join(map(str, pending)),
        )
        events.append(r)
    events.sort(key=lambda row: row["start_ms"])
    assert math.isclose(sum(x["ff_queue_us"] for x in services) / 1000, t["df_queue_ms"], abs_tol=1e-7)
    assert math.isclose(
        sum(x["ff_service_us"] for x in services) / 1000, t["ffn_device_ms"], abs_tol=1e-7
    )
    assert len(services) == 36 * t["da_batch_steps"]
    services.sort(key=lambda r: r["ffn_start_ms"])
    assert all(x["ffn_end_ms"] <= y["ffn_start_ms"] for x, y in zip(services, services[1:]))
    ds = [r for r in events if r["stage"] == "attention_ffn"]
    stats = dict(
        **ids,
        **{k: m[k] for k in ("duration_ms", "tps", "ttft", "tpot", "e2e")},
        decode_steps=len(ds),
        steps_waiting_commit=sum(r["commit_wait_ms"] > 1e-10 for r in ds),
        max_commit_wait_ms=max(r["commit_wait_ms"] for r in ds),
        sum_commit_wait_replica_ms=commit_wait,
        sum_launch_wait_replica_ms=launch_wait,
        sum_f_queue_ms=t["df_queue_ms"],
        sum_f_service_ms=t["ffn_device_ms"],
        max_itl_ms=max(r["max_itl_ms"] for r in requests),
        max_e2e_seq=max(requests, key=lambda r: r["e2e"])["seq"],
        ttft_max_seq=max(requests, key=lambda r: r["ttft"])["seq"],
    )
    return events, services, requests, tokens, stats, dict(mode=mode, lanes=compact, req=compact_req)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--qps", type=int)
    ap.add_argument("--seed", type=int, help="Per-run seed, default 42")
    ap.add_argument("--compare", choices=rb.MODES[1:])
    ap.add_argument("--reference", type=Path, help="Optional previous paired results directory")
    args = ap.parse_args(argv)
    if args.qps is None and (args.compare is not None or args.seed is not None):
        ap.error("Use --qps when setting --seed or --compare")
    if args.seed is None:
        args.seed = 42
    out = args.out.resolve()
    cases = [(args.qps, args.seed, args.compare)] if args.qps is not None else EXAMPLES
    reference = {}
    if args.reference:
        reference = {
            (int(r["qps"]), int(r["seed"]), r["mode"]): r
            for r in rb.read(args.reference / "rounds.csv")
            if r["workload"] == "poisson"
        }
    rb.init(args.repo.resolve())
    out.mkdir(parents=True, exist_ok=False)
    events, requests, stats, viz = [], [], [], []
    for rate, seed, other in cases:
        pair = dict(qps=rate, seed=seed, runs=[])
        for mode in ["v71", other] if other else ["v71"]:
            ev, ls, req, tok, info, compact = capture(rate, seed, mode)
            if reference:
                orig = reference[rate, seed, mode]
                for k, source in [
                    ("ttft", "ttft_ms"),
                    ("tpot", "tpot_ms"),
                    ("e2e", "e2e_ms"),
                    ("tps", "tps"),
                ]:
                    assert info[k] == float(orig[source])
            stem = "q%d_s%d_%s" % (rate, seed, mode)
            rb.dump(out, stem + "_ffn", ls)
            rb.dump(out, stem + "_tokens", tok)
            events.extend(ev)
            requests.extend(req)
            stats.append(info)
            pair["runs"].append(compact)
        viz.append(pair)
        print(rate, seed, other, "OK", flush=True)
    rb.dump(out, "events", events)
    rb.dump(out, "requests", requests)
    rb.dump(out, "runs", stats)
    (out / "compact.json").write_text(
        json.dumps(viz, separators=(",", ":"), allow_nan=False), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
