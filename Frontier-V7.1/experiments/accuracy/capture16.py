"""Build the two 16xH200 evaluation suites from per-request client logs."""
import argparse
import csv
import json
import statistics
import zipfile
from pathlib import Path


CO = "CO-TP2"
PD = "PD-P8TP2-D8TP2"
DEFAULT_OUTPUT = Path(__file__).resolve().parents[2] / "data/fixtures" / "history16.json"


def capture(suite, case, run, layout, source, data, batch, replay=None):
    records = [json.loads(line) for line in data.decode("utf-8-sig").splitlines() if line.strip()]
    if len(records) != batch or len({r["request_id"] for r in records}) != batch:
        raise ValueError(f"{run}: expected {batch} distinct requests")
    start = min(r["arrival_ms"] for r in records)
    inputs, ttft, tpot, e2e = [], [], [], []
    for i, r in enumerate(records):
        if (r["status"], r["prompt_tokens"], r["output_tokens"]) != ("ok", 512, 64):
            raise ValueError(f"{run}: expected successful 512/64 requests")
        arrival, first, last, end = (
            r[k + "_ms"] for k in ("arrival", "first_token", "last_token", "completion")
        )
        if not start <= arrival <= first < last <= end:
            raise ValueError(f"{run}: invalid request timing")
        # Both deployments round-robin by input order. Check this against the
        # original routing so that a different placement never passes silently.
        front, back = (i % 8, 0) if layout == CO else (i % 4, i % 4)
        if layout == CO:
            valid = r["replica_id"] == f"CO-N{front // 4}-{front % 4}"
        else:
            valid = (
                r["prefill_replica_id"] == f"P-N0-{front}"
                and r["decode_replica_id"] == f"D-N1-{back}"
            )
        if not valid:
            raise ValueError(f"{run}: unexpected route at request {i + 1}")
        inputs.append([arrival - start, front, back])
        ttft.append(first - arrival)
        tpot.append((last - first) / 63)
        e2e.append(end - arrival)
    if replay is not None:
        with replay.open(encoding="utf-8-sig", newline="") as stream:
            check = list(csv.DictReader(stream))
        if len(check) != batch:
            raise ValueError(f"{replay}: unexpected number of inputs")
        for i, row in enumerate(check):
            if (
                abs(float(row["arrived_at"]) * 1000 - inputs[i][0]) > 1e-7
                or int(row["session_id"]) != i + 1
                or int(row["num_prefill_tokens"]) != 512
                or int(row["num_decode_tokens"]) != 64
            ):
                raise ValueError(f"{replay}: replay mismatch at request {i + 1}")
    span = max(r["completion_ms"] for r in records) - start
    truth = dict(
        tps=64000 * batch / span,
        ttft=statistics.mean(ttft),
        tpot=statistics.mean(tpot),
        e2e=statistics.mean(e2e),
    )
    truth.update(ttft_p50=statistics.median(ttft), tpot_p50=statistics.median(tpot))
    return dict(
        suite=suite, case=case, run=run, layout=layout, inputs=inputs, truth=truth, source=source
    )


def collect(archive, trace_root, replay_dir=None):
    result = []
    with zipfile.ZipFile(archive) as z:
        for layout, label in ((CO, "CO-16G-TP2"), (PD, "PD-16G-8P8D-TP2")):
            for batch in (32, 64, 128):
                for i in range(1, 6):
                    run = f"{label}-B{batch}-R{i:02d}"
                    name = f"artifacts/backfill_v2/stage4_e2e_logs/{label}/burst/{run}.jsonl"
                    replay = None
                    if replay_dir is not None:
                        replay = replay_dir / f"{label[:2].lower()}16_{batch}_r{i}.csv"
                    result.append(
                        capture(
                            "history16",
                            f"{layout}-B{batch}",
                            run,
                            layout,
                            f"{archive.name}!{name}",
                            z.read(name),
                            batch,
                            replay,
                        )
                    )
    for case, layout in (("T02", CO), ("T03", PD)):
        for i in range(1, 4):
            run = f"{case}-R{i:02d}-baseline"
            name = f"runs/{run}/client/requests.jsonl"
            result.append(
                capture(
                    "new16",
                    case,
                    run,
                    layout,
                    f"{trace_root.name}/{name}",
                    (trace_root / name).read_bytes(),
                    32,
                )
            )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--zip", type=Path, required=True, help="20261209 completed archive with logs"
    )
    parser.add_argument(
        "--trace-root", type=Path, required=True, help="20261211 trace directory with runs/"
    )
    parser.add_argument(
        "--replay-dir", type=Path, help="Optional cross-check of co16_*.csv and pd16_*.csv"
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    fixtures = collect(args.zip, args.trace_root, args.replay_dir)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(
        json.dumps(fixtures, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"{len(fixtures)} runs written to {args.output}")
