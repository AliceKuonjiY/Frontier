"""Extract minimal reproducible benchmark fixtures. Do not distribute raw logs."""
import argparse
import csv
import json
import sys
from pathlib import Path
from statistics import mean, median

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from experiments.accuracy.client_proxy import from_legacy_csv  # noqa: E402


def rows(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def parse_requests(path, layout):
    logs = [json.loads(s) for s in path.read_text(encoding="utf-8-sig").splitlines() if s.strip()]
    logs.sort(key=lambda q: q["request_seq"])
    start = min(q["arrival_ms"] for q in logs)
    finish = max(q["completion_ms"] for q in logs)
    inputs = []
    for i, q in enumerate(logs, 1):
        if (
            q["request_seq"] != i
            or q["status"] != "ok"
            or q["output_tokens"] != 64
            or q["prompt_tokens"] != 512
            or not q["arrival_ms"]
            <= q["first_token_ms"]
            <= q["last_token_ms"]
            <= q["completion_ms"]
        ):
            raise ValueError(f"Bad record {i} in {path}")
        p = int((q["replica_id"] or q["prefill_replica_id"]).split("-")[-1])
        d = 0 if layout.startswith("CO-") else int(q["decode_replica_id"].split("-")[-1])
        inputs.append([q["arrival_ms"] - start, p, d])
    truth = dict(
        tps=64000 * len(logs) / (finish - start),
        ttft=mean(q["first_token_ms"] - q["arrival_ms"] for q in logs),
        tpot=mean((q["last_token_ms"] - q["first_token_ms"]) / 63 for q in logs),
        e2e=mean(q["completion_ms"] - q["arrival_ms"] for q in logs),
    )
    truth["ttft_p50"] = median(q["first_token_ms"] - q["arrival_ms"] for q in logs)
    truth["tpot_p50"] = median((q["last_token_ms"] - q["first_token_ms"]) / 63 for q in logs)
    return inputs, truth


def capture(args):
    out = []
    for case in rows(args.local / "plan/case_plan.csv"):
        name = case["case_id"]
        for rep in range(1, int(case["baseline"]) + 1):
            run = f"{name}-R{rep:02}-baseline"
            path = args.local / "runs" / run / "client/requests.jsonl"
            inputs, truth = parse_requests(path, case["deployment_id"])
            if len(inputs) != int(case["batch"]):
                raise ValueError(run)
            out.append(
                dict(
                    suite="cal8" if name.startswith("A") else "hold8",
                    case=name,
                    run=run,
                    layout=case["deployment_id"],
                    inputs=inputs,
                    truth=truth,
                    source=path.relative_to(args.local).as_posix(),
                )
            )
    old = {
        r["run_id"]: r
        for r in rows(next(args.lab.rglob("05_*/service_runs.csv")))
        if r["phase"] == "eval"
    }
    for row in rows(args.matrix / "rounds.csv"):
        run = row["run_id"]
        record = old[run]
        layout = row["candidate"]
        inputs, truth = parse_requests(args.lab / record["request_log_file"], layout)
        if (
            abs(truth["tps"] - float(row["measured_tps"])) > 0.001
            or len(inputs) != int(row["batch"])
            or record["candidate_id"] != layout
        ):
            raise ValueError(run)
        folder = args.matrix.parent.parent / Path(row["evidence"].replace(chr(92), "/"))
        evidence = rows(next(folder.rglob("request_metrics.csv")))
        if len(evidence) != len(inputs):
            raise ValueError(run)
        native = dict(
            tps=float(row["predicted_tps"]),
            ttft=mean(float(q["ttft"]) for q in evidence),
            e2e=mean(float(q["request_e2e_time"]) for q in evidence),
            tpot=mean(float(q["tpot"]) for q in evidence),
        )
        proxy = dict(native, ttft=mean(from_legacy_csv(q)["ttft_ms"] for q in evidence))
        out.append(
            dict(
                suite="history8",
                case=layout + "-B" + row["batch"],
                run=run,
                layout=layout,
                inputs=inputs,
                truth=truth,
                native=native,
                proxy=proxy,
                source="3d83e26/rounds.csv",
            )
        )
    if len({r["run"] for r in out}) != len(out) or len(out) != 255:
        raise ValueError("Expected 60 new and 195 historical rounds")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(out, allow_nan=False) + "\n", encoding="utf8")
    print("Extracted", len(out), "rounds", sum(len(x["inputs"]) for x in out), "requests")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("local", "lab", "matrix"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--output", type=Path, default=HERE.parents[1] / "data/fixtures/local8.json")
    capture(p.parse_args())
