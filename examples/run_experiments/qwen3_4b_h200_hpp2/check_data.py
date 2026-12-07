"""Check the published input and reference tables before replay."""
import csv
from decimal import Decimal
from hashlib import sha256
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def main():
    tables = json.loads((HERE / "tables.json").read_text(encoding="utf-8"))
    for name, expected in tables.items():
        path = HERE / name
        if sha256(path.read_bytes()).hexdigest() != expected["sha256"]:
            raise ValueError(f"{name}: SHA-256 differs from tables.json")
        if len(read_csv(path)) != expected["rows"]:
            raise ValueError(f"{name}: unexpected number of records")

    for row in read_csv(HERE / "inputs" / "pd_measured.csv"):
        rate = Decimal(row["output_tokens"]) * 1000 / Decimal(row["measured_duration_ms"])
        if abs(rate - Decimal(row["measured_tps"])) > Decimal("0.000001"):
            raise ValueError(f"{row['run_id']}: measured PD throughput disagrees with duration")
    for row in read_csv(HERE / "inputs" / "ffn_confirm.csv"):
        rate = int(row["token_layers"]) * 1000 / float(row["elapsed_ms"])
        if not math.isclose(rate, float(row["token_layers_per_s"]), rel_tol=1e-12):
            raise ValueError(f"{row['run_id']}: FFN throughput disagrees with duration")
    print(f"{len(tables)} CSV checksums and row counts verified; measured throughput checked.")


if __name__ == "__main__":
    main()
