"""Contract checks for the migrated HPP2 18 GB/s profile data."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
PROFILES = REPO_ROOT / "data/profiling"


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def test_hpp2_m2n_uses_18_gbps_links() -> None:
    rows = _rows(PROFILES / "network/a2f_h200_to_hpp2/m2n_transfer_lut.csv")
    assert {row["effective_bw_gbps"] for row in rows} == {"144", "72"}
    assert {row["roofline.m2n.single_link_gbps"] for row in rows} == {"144"}


def test_hpp2_weight_stream_is_18_gbps() -> None:
    rows = _rows(PROFILES / "network/hpp2_16rank/weight_stream_lut.csv")
    assert {row["effective_bw_gbps"] for row in rows} == {"144"}
    tp16_one_layer = next(
        row for row in rows
        if row["num_workers"] == "16" and row["num_layers"] == "1"
    )
    assert float(tp16_one_layer["time_stats.weight_stream.median"]) == pytest.approx(
        0.2594133333, rel=1e-9
    )


def test_hpp2_cpu_overhead_is_18_gbps() -> None:
    rows = _rows(
        PROFILES
        / "cpu_overhead/hpp2_16rank/Qwen3-4B/cpu_overheads_kernel_only.csv"
    )
    tp16_one_token = next(
        row for row in rows
        if row["tensor_parallel_degree"] == "16" and row["batch_size"] == "1"
    )
    assert float(tp16_one_token["prepare_inputs_e2e_median"]) == pytest.approx(
        0.0002844444444, rel=1e-9
    )


def test_hpp2_stream0_cpu_table_matches_no_stream_baseline() -> None:
    base = (
        PROFILES
        / "cpu_overhead/hpp2_16rank/Qwen3-4B/cpu_overheads_kernel_only.csv"
    )
    stream0 = base.with_name("cpu_overheads_kernel_only_stream0.csv")
    assert stream0.read_bytes() == base.read_bytes()


def test_hpp2_allreduce_die2die_and_superlink_tables() -> None:
    die2die = _rows(PROFILES / "network/hpp2_16rank/all_reduce.csv")
    superlink = _rows(
        PROFILES / "network/hpp2_16rank/all_reduce_superlink.csv"
    )
    die2die_row = next(
        row for row in die2die
        if row["num_workers"] == "16" and row["size"] == "5120"
    )
    superlink_row = next(
        row for row in superlink
        if row["num_workers"] == "16" and row["size"] == "5120"
    )
    assert die2die_row["roofline.ring.link"] == "die2die"
    assert float(die2die_row["time_stats.all_reduce.median"]) == pytest.approx(
        3.60902255639e-05, rel=1e-9
    )
    assert superlink_row["roofline.ring.link"] == "superlink"
    assert float(superlink_row["time_stats.all_reduce.median"]) == pytest.approx(
        0.000533333333333, rel=1e-9
    )
    assert float(die2die_row["roofline.ring.superlink_ms"]) == pytest.approx(
        float(superlink_row["time_stats.all_reduce.median"]), rel=1e-9
    )
