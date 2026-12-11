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
        --source /path/to/HPP2sim

The script is idempotent.  It writes:

    network/a2f_h200_to_hpp2/m2n_transfer_lut.csv
    network/hpp2_16rank/weight_stream_lut.csv
    network/hpp2_16rank/all_reduce.csv              # die2die 266 GB/s
    network/hpp2_16rank/all_reduce_superlink.csv    # SuperLink 18 GB/s
    cpu_overhead/hpp2_16rank/Qwen3-4B/cpu_overheads_kernel_only.csv
    cpu_overhead/hpp2_16rank/Qwen3-4B/cpu_overheads_kernel_only_stream{0,1,2,3}.csv

All inputs are validated and every output is generated in a staging directory
before any destination file is replaced.  A partial HPP2sim profile therefore
cannot leave Frontier with a mix of old and new tables.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
DEST_PROFILES = REPO_ROOT / "data/profiling"

MODEL = "Qwen3-4B"
# Ring-table values are byte-based (GB/s); source link values are bit-based
# (Gbps), matching the profiling CSV column names.
DIE2DIE_GB_PER_S = 266.0
SUPERLINK_GB_PER_S = 18.0
SOURCE_LINK_GBPS = 144.0
SOURCE_RING_GB_PER_S = 18.0
LAYERS = 36

OUTPUT_FILES = (
    Path("network/a2f_h200_to_hpp2/m2n_transfer_lut.csv"),
    Path("network/hpp2_16rank/weight_stream_lut.csv"),
    Path("network/hpp2_16rank/all_reduce.csv"),
    Path("network/hpp2_16rank/all_reduce_superlink.csv"),
    Path(f"cpu_overhead/hpp2_16rank/{MODEL}/cpu_overheads_kernel_only.csv"),
    Path(f"cpu_overhead/hpp2_16rank/{MODEL}/cpu_overheads_kernel_only_stream0.csv"),
    Path(f"cpu_overhead/hpp2_16rank/{MODEL}/cpu_overheads_kernel_only_stream1.csv"),
    Path(f"cpu_overhead/hpp2_16rank/{MODEL}/cpu_overheads_kernel_only_stream2.csv"),
    Path(f"cpu_overhead/hpp2_16rank/{MODEL}/cpu_overheads_kernel_only_stream3.csv"),
)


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


def _require_columns(path: Path, fieldnames: list[str], required: set[str]) -> None:
    missing = sorted(required - set(fieldnames))
    if missing:
        raise SystemExit(f"{path}: missing required columns: {', '.join(missing)}")


def _positive_float(text: str | None, label: str) -> float:
    try:
        value = float(text or "")
    except (TypeError, ValueError):
        raise SystemExit(f"{label}: expected a number, got {text!r}")
    if not math.isfinite(value) or value <= 0:
        raise SystemExit(f"{label}: expected a finite positive number, got {text!r}")
    return value


def validate_m2n(path: Path) -> None:
    fieldnames, rows = read_csv(path)
    _require_columns(
        path,
        fieldnames,
        {
            "link_type",
            "transfer_mode",
            "size",
            "roofline.m2n.single_link_gbps",
            "roofline.m2n.hpp2_host_pcie_ms",
        },
    )
    if not rows:
        raise SystemExit(f"{path}: no M2N rows")

    link_types = {row["link_type"] for row in rows}
    required_links = {"RDMA_IB_400G_Direct", "RDMA_IB_400G_HostBounce"}
    if not required_links <= link_types:
        raise SystemExit(
            f"{path}: missing link types: {', '.join(sorted(required_links - link_types))}"
        )
    for index, row in enumerate(rows, start=2):
        link_bandwidth_gbps = _positive_float(
            row["roofline.m2n.single_link_gbps"],
            f"{path}:{index} roofline.m2n.single_link_gbps",
        )
        if not math.isclose(link_bandwidth_gbps, SOURCE_LINK_GBPS, rel_tol=1e-12):
            raise SystemExit(
                f"{path}:{index}: expected {SOURCE_LINK_GBPS:g} Gbps IB bandwidth, "
                f"got {link_bandwidth_gbps:g}"
            )
        pcie_ms = float(row["roofline.m2n.hpp2_host_pcie_ms"] or 0.0)
        if row["link_type"] == "RDMA_IB_400G_Direct" and pcie_ms != 0.0:
            raise SystemExit(
                f"{path}:{index}: Direct RDMA must not carry a HostBounce PCIe term"
            )
        if row["link_type"] == "RDMA_IB_400G_HostBounce" and pcie_ms <= 0.0:
            raise SystemExit(
                f"{path}:{index}: HostBounce needs a positive PCIe term"
            )


def validate_weight_stream(path: Path) -> None:
    fieldnames, rows = read_csv(path)
    _require_columns(
        path,
        fieldnames,
        {
            "num_workers",
            "num_layers",
            "time_stats.weight_stream.median",
            "effective_bw_gbps",
        },
    )
    for depth in (1, 2, 3):
        matches = [
            row
            for row in rows
            if int(row["num_workers"]) == 16 and int(row["num_layers"]) == depth
        ]
        if not matches:
            raise SystemExit(
                f"{path}: missing TP16 weight-stream rows for {depth} layer(s)"
            )
        medians = {
            _positive_float(
                row["time_stats.weight_stream.median"],
                f"{path}: TP16 stream-{depth} median",
            )
            for row in matches
        }
        if len(medians) != 1:
            raise SystemExit(
                f"{path}: inconsistent TP16 stream-{depth} medians: {sorted(medians)}"
            )
        link_bandwidths_gbps = {
            _positive_float(
                row["effective_bw_gbps"],
                f"{path}: TP16 stream-{depth} effective bandwidth",
            )
            for row in matches
        }
        if link_bandwidths_gbps != {SOURCE_LINK_GBPS}:
            raise SystemExit(
                f"{path}: expected {SOURCE_LINK_GBPS:g} Gbps for TP16 "
                f"stream-{depth}, got {sorted(link_bandwidths_gbps)}"
            )


def validate_cpu_table(path: Path) -> None:
    fieldnames, rows = read_csv(path)
    _require_columns(
        path,
        fieldnames,
        {
            "tensor_parallel_degree",
            "prepare_inputs_e2e_mean",
            "prepare_inputs_e2e_median",
            "prepare_inputs_e2e_source",
        },
    )
    tp16 = [row for row in rows if row["tensor_parallel_degree"] == "16"]
    if not tp16:
        raise SystemExit(f"{path}: no TP16 CPU-overhead rows")
    for index, row in enumerate(rows, start=2):
        _positive_float(
            row["prepare_inputs_e2e_mean"],
            f"{path}:{index} prepare_inputs_e2e_mean",
        )
        _positive_float(
            row["prepare_inputs_e2e_median"],
            f"{path}:{index} prepare_inputs_e2e_median",
        )


def validate_all_reduce(path: Path) -> None:
    fieldnames, rows = read_csv(path)
    _require_columns(
        path,
        fieldnames,
        {
            "num_workers",
            "roofline.ring.send_bytes_per_rank",
            "time_stats.all_reduce.median",
            "estimate.local_ddr_copy_8sdma_ms",
        },
    )
    if not any(int(row["num_workers"]) == 16 for row in rows):
        raise SystemExit(f"{path}: no 16-rank all-reduce rows")
    for index, row in enumerate(rows, start=2):
        send_bytes = _positive_float(
            row["roofline.ring.send_bytes_per_rank"],
            f"{path}:{index} roofline.ring.send_bytes_per_rank",
        )
        median_ms = _positive_float(
            row["time_stats.all_reduce.median"],
            f"{path}:{index} time_stats.all_reduce.median",
        )
        _positive_float(
            row["estimate.local_ddr_copy_8sdma_ms"],
            f"{path}:{index} estimate.local_ddr_copy_8sdma_ms",
        )
        ring_bandwidth_gb_per_s = send_bytes / (median_ms * 1e6)
        if not math.isclose(
            ring_bandwidth_gb_per_s, SOURCE_RING_GB_PER_S, rel_tol=1e-6
        ):
            raise SystemExit(
                f"{path}:{index}: expected a {SOURCE_RING_GB_PER_S:g} GB/s ring "
                f"table, derived {ring_bandwidth_gb_per_s:.6g} GB/s"
            )


def validate_sources(source: Path) -> None:
    validate_m2n(source / "network/a2f_h200_to_hpp2/m2n_transfer_lut.csv")
    validate_weight_stream(source / "network/hpp2_16rank/weight_stream_lut.csv")
    validate_cpu_table(
        source / f"cpu_overhead/hpp2_16rank/cpu_overheads_kernel_only.csv"
    )
    validate_all_reduce(source / "network/hpp2_16rank/all_reduce.csv")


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

    def build(link: str, bandwidth_gb_per_s: float, source_label: str) -> list[dict[str, str]]:
        result: list[dict[str, str]] = []
        for row in rows:
            out = dict(row)
            send_bytes = float(row["roofline.ring.send_bytes_per_rank"])
            ms = send_bytes / (bandwidth_gb_per_s * 1e6)
            out["time_stats.all_reduce.median"] = f"{ms:.12g}"
            out["all_reduce_median_source"] = source_label
            out["roofline.ring.link"] = link
            out["roofline.ring.die2die_ms"] = f"{send_bytes / (DIE2DIE_GB_PER_S * 1e6):.12g}"
            out["roofline.ring.superlink_ms"] = f"{send_bytes / (SUPERLINK_GB_PER_S * 1e6):.12g}"
            result.append(out)
        return result

    write_csv(dest_dir / "all_reduce.csv", fields, build(
        "die2die", DIE2DIE_GB_PER_S, "estimated_ring_intranode_bandwidth"
    ))
    write_csv(dest_dir / "all_reduce_superlink.csv", fields, build(
        "superlink", SUPERLINK_GB_PER_S, "estimated_ring_superlink_direct"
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

    write_csv(
        dest_dir / "cpu_overheads_kernel_only_stream0.csv",
        fieldnames,
        [dict(row) for row in base_rows],
    )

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

    required_sources = (
        source / "network/a2f_h200_to_hpp2/m2n_transfer_lut.csv",
        source / "network/hpp2_16rank/weight_stream_lut.csv",
        source / "network/hpp2_16rank/all_reduce.csv",
        source / "cpu_overhead/hpp2_16rank/cpu_overheads_kernel_only.csv",
    )
    missing = [path for path in required_sources if not path.is_file()]
    if missing:
        raise SystemExit(
            "not a complete HPP2sim 18 GB/s profile source; missing:\n  "
            + "\n  ".join(str(path) for path in missing)
        )
    validate_sources(source)

    DEST_PROFILES.mkdir(parents=True, exist_ok=True)
    # Stage inside data/profiling so os.replace() stays on one filesystem.
    with tempfile.TemporaryDirectory(
        prefix=".hpp2-18gbps-migration-", dir=DEST_PROFILES
    ) as temporary:
        stage = Path(temporary)
        network_dest = stage / "network"
        cpu_dest = stage / "cpu_overhead/hpp2_16rank" / MODEL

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

        missing_outputs = [
            rel for rel in OUTPUT_FILES if not (stage / rel).is_file()
        ]
        if missing_outputs:
            raise SystemExit(
                "staged migration is incomplete; no destination files replaced:\n  "
                + "\n  ".join(str(path) for path in missing_outputs)
            )

        for rel in OUTPUT_FILES:
            destination = DEST_PROFILES / rel
            destination.parent.mkdir(parents=True, exist_ok=True)
            os.replace(stage / rel, destination)

    print("migrated HPP2 18 GB/s profile data:")
    for rel in OUTPUT_FILES:
        print(f"  data/profiling/{rel}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
