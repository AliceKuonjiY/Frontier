"""Explicit V6 service table support. V7.1 never reads this table by default."""
import csv
import math
from pathlib import Path

from frontier.performance.direct_m2n import LAYERS


def read_af(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    data = {
        int(q["batch_tokens"]): tuple(float(q[k]) for k in ("attention_ms", "ffn_ms", "wire_ms"))
        for q in rows
    }
    if (
        len(rows) != 32
        or set(data) != set(range(1, 33))
        or any(not math.isfinite(x) or x <= 0 for v in data.values() for x in v)
    ):
        raise ValueError("Expected one positive A/F service row per width 1..32")
    if any(
        not math.isclose(wire, 2 * LAYERS * 5120 * n / 18e6, rel_tol=1e-5)
        for n, (_, _, wire) in data.items()
    ):
        raise ValueError("A/F wire_ms must be the 18 GB/s reference for 36 layers")
    return data


def table_layer(table, n, bandwidth):
    attention, ffn, reference = table[n]
    wire = reference * 18 / bandwidth
    return attention / LAYERS, ffn / LAYERS, wire / (2 * LAYERS)
