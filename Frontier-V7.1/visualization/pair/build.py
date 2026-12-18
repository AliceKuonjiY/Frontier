"""Assemble the offline paired timeline from V7.1's five measured simulation traces."""
import argparse
from base64 import b64encode
import csv
import gzip
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SEEDS = (46, 42, 43, 44, 45)


def build(source, output, seeds=SEEDS):
    with (ROOT / "results/poisson_qps_c/points.csv").open(encoding="utf-8-sig", newline="") as f:
        points = {int(r["p"]): r for r in csv.DictReader(f)
                  if r["group"] == "hpp2" and r["qps"] == "25" and r["group_frontier"] == "True"}
    fields = ("c_mean", "tps_user", "tps", "ttft_ms", "tpot_ms", "e2e_ms")
    medians = [{k: float(points[p][k]) for k in fields} for p in [4, 2]]
    encoded = []
    for seed in seeds:
        raw = (source / f"seed{seed}.json").read_bytes()
        pair = json.loads(raw)
        assert pair["seed"] == seed
        left, right = pair["runs"]
        assert [(r["p"], r["a"], r["f"]) for r in [left, right]] == [(4, 4, 8), (2, 6, 8)]
        assert [r["arrival_ms"] for r in left["req"]] == [r["arrival_ms"] for r in right["req"]]
        if seed == 46:
            for i, run in enumerate(pair["runs"]):
                assert all(float(run["metrics"][k]) == medians[i][k] for k in ("tps", "c_mean", "tps_user"))
        text = b64encode(gzip.compress(raw, compresslevel=6, mtime=0)).decode("ascii")
        encoded.append(f'<script id="s{seed}" type="application/octet-stream">{text}</script>')
    template = (HERE / "index.html").read_text(encoding="utf8")
    for key, data in (("@@CSS@@", (HERE / "pair.css").read_text(encoding="utf8")),
                      ("@@DATA@@", "\n".join(encoded)),
                      ("@@SUMMARY@@", json.dumps(dict(seeds=seeds, medians=medians))),
                      ("@@JS@@", (HERE / "compare.js").read_text(encoding="utf8"))):
        assert template.count(key) == 1
        template = template.replace(key, data)
    with output.open("x", encoding="utf-8", newline="\n") as f:
        f.write(template)
    print(output, output.stat().st_size)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.source, args.output)
