#!/usr/bin/env python3
"""Migrate the HPP2sim 18 GB/s HPP2 profile data into Frontier.

This is the reproducible form of Phase 1: replace only the HPP2 network/CPU
profile inputs.  The HPP2/H200 compute tables are intentionally left alone:
their values are identical to Frontier's current Qwen3-4B tables, and Frontier
carries the extra ``profiling_precision_by_op`` column that HPP2sim omits.

Inputs are read from a HPP2sim checkout (default: ../HPP2sim next to this
Frontier checkout).  Outputs are written under ``data/profiling/``.

Usage:
    python examples/architecture/pd-af-disagg/offline/migrate_hpp2_18gbps_data.py \
        --source /home/yhu/Desktop/scale/HPP2sim

The script is idempotent.  It writes:

    network/a2f_h200_to_hpp2/m2n_transfer_lut.csv
    network/hpp2_16rank/weight_stream_lut.csv
    network/hpp2_16rank/all_reduce.csv              # die2die 266 GB/s
    network/hpp2_16rank/all_reduce_superlink.csv    # SuperLink 18 GB/s
    cpu_overhead/hpp2_16rank/Qwen3-4B/cpu_overheads_kernel_only.csv
    cpu_overhead/hpp2_16rank/Qwen3-4B/cpu_overheads_kernel_only_stream{1,2,3}.csv
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
DEST_PROFILES = REPO_ROOT / "data/profiling"

MODEL = "Qwen3-4B"
DIE2DIE_GBPS = 266.0
SUPERLINK_GBPS = 18.0
LAYERS = 36


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or []), list(reader)


def write_csv(
    path: Path, fieldnames: list[str], rows: list[dict[str, str]]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=fieldnames,
            extrasaction="ignore",
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(
            {key: (value.rstrip() if isinstance(value, str) else value)
             for key, value in row.items()}
            for row in rows
        )


def copy_csv(source: Path, destination: Path) -> None:
    fieldnames, rows = read_csv(source)
    write_csv(destination, fieldnames, rows)


def migrate_all_reduce(source: Path, dest_dir: Path) -> None:
    fieldnames, rows = read_csv(source / "network/hpp2_16rank/all_reduce.csv")
    fields = list(fieldnames)
    for column in (
        "roofline.ring.link",
        "roofline.ring.die2die_ms",
        "roofline.ring.superlink_ms",
    ):
        if column not in fields:
            fields.append(column)

    def build(link: str, bandwidth_gbps: float, source_label: str) -> list[dict[str, str]]:
        result: list[dict[str, str]] = []
        for row in rows:
            out = dict(row)
            send_bytes = float(row["roofline.ring.send_bytes_per_rank"])
            ms = send_bytes / (bandwidth_gbps * 1e6)
            out["time_stats.all_reduce.median"] = f"{ms:.12g}"
            out["all_reduce_median_source"] = source_label
            out["roofline.ring.link"] = link
            out["roofline.ring.die2die_ms"] = f"{send_bytes / (DIE2DIE_GBPS * 1e6):.12g}"
            out["roofline.ring.superlink_ms"] = f"{send_bytes / (SUPERLINK_GBPS * 1e6):.12g}"
            result.append(out)
        return result

    write_csv(dest_dir / "all_reduce.csv", fields, build(
        "die2die", DIE2DIE_GBPS, "estimated_ring_intranode_bandwidth"
    ))
    write_csv(dest_dir / "all_reduce_superlink.csv", fields, build(
        "superlink", SUPERLINK_GBPS, "estimated_ring_superlink_direct"
    ))


def migrate_stream_cpu_tables(
    cpu_source: Path, weight_source: Path, dest_dir: Path
) -> None:
    fieldnames, base_rows = read_csv(cpu_source)
    _, weight_rows = read_csv(weight_source)
    stream_ms: dict[tuple[int, int], float] = {}
    for row in weight_rows:
        key = (int(row["num_workers"]), int(row["num_layers"]))
        stream_ms[key] = float(row["time_stats.weight_stream.median"])

    for depth in (1, 2, 3):
        per_layer_ms = stream_ms[(16, depth)] / LAYERS
        rows: list[dict[str, str]] = []
        for base in base_rows:
            row = dict(base)
            if row["tensor_parallel_degree"] == "16":
                for column in ("prepare_inputs_e2e_mean", "prepare_inputs_e2e_median"):
                    row[column] = f"{float(row[column]) + per_layer_ms:.12g}"
                row["prepare_inputs_e2e_source"] = (
                    f"{row['prepare_inputs_e2e_source']}"
                    f"_plus_weight_stream_{depth}_layers_per_step_div_{LAYERS}"
                )
            rows.append(row)
        write_csv(
            dest_dir / f"cpu_overheads_kernel_only_stream{depth}.csv",
            fieldnames,
            rows,
        )
        print(
            f"stream{depth}: {stream_ms[(16, depth)]:.9f} ms / {LAYERS} layers "
            f"= {per_layer_ms:.9f} ms per layer"
        )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source",
        type=Path,
        default=REPO_ROOT.parent / "HPP2sim",
        help="HPP2sim checkout containing data/profiles",
    )
    args = parser.parse_args()
    source = args.source / "data/profiles"
    if not (source / "network/hpp2_16rank/all_reduce.csv").is_file():
        raise SystemExit(f"not a HPP2sim profile source: {source}")

    network_dest = DEST_PROFILES / "network"
    cpu_dest = DEST_PROFILES / "cpu_overhead/hpp2_16rank" / MODEL

    copy_csv(
        source / "network/a2f_h200_to_hpp2/m2n_transfer_lut.csv",
        network_dest / "a2f_h200_to_hpp2/m2n_transfer_lut.csv",
    )
    copy_csv(
        source / "network/hpp2_16rank/weight_stream_lut.csv",
        network_dest / "hpp2_16rank/weight_stream_lut.csv",
    )
    copy_csv(
        source / "cpu_overhead/hpp2_16rank/cpu_overheads_kernel_only.csv",
        cpu_dest / "cpu_overheads_kernel_only.csv",
    )
    migrate_all_reduce(source, network_dest / "hpp2_16rank")
    migrate_stream_cpu_tables(
        cpu_dest / "cpu_overheads_kernel_only.csv",
        network_dest / "hpp2_16rank/weight_stream_lut.csv",
        cpu_dest,
    )

    print("migrated HPP2 18 GB/s profile data:")
    for path in (
        network_dest / "a2f_h200_to_hpp2/m2n_transfer_lut.csv",
        network_dest / "hpp2_16rank/weight_stream_lut.csv",
        network_dest / "hpp2_16rank/all_reduce.csv",
        network_dest / "hpp2_16rank/all_reduce_superlink.csv",
        cpu_dest / "cpu_overheads_kernel_only.csv",
        cpu_dest / "cpu_overheads_kernel_only_stream1.csv",
        cpu_dest / "cpu_overheads_kernel_only_stream2.csv",
        cpu_dest / "cpu_overheads_kernel_only_stream3.csv",
    ):
        print(f"  {path.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())