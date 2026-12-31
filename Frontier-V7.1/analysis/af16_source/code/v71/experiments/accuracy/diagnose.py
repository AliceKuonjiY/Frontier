"""Post-scoring PD stage breakdown. Never imported by fitting or inference."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean


def main(reviewed, output):
    groups = defaultdict(list)
    with (reviewed / "review/pd_first_token.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row["trace_level"] == "light":
                groups[row["run_id"].split("-")[0]].append(row)
    table = []
    for name, data in sorted(groups.items()):
        keys = [k for k in data[0] if k.endswith("_ms")]
        for item in data:
            total = sum(float(item[k]) for k in keys if k != "ttft_ms")
            if abs(total - float(item["ttft_ms"])) > 1e-4:
                raise ValueError(item["request_id"])
        table.append(
            dict(
                case=name, requests=len(data), **{k: mean(float(r[k]) for r in data) for k in keys}
            )
        )
    output.mkdir(exist_ok=True, parents=True)
    with (output / "diagnostic_light.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--local", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    main(args.local, args.output)
