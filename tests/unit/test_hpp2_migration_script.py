"""Transactional behaviour of the Phase 1 HPP2 profile migration."""

from __future__ import annotations

import csv
import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPT = (
    Path(__file__).resolve().parents[2]
    / "examples"
    / "architecture"
    / "pd-af-disagg"
    / "offline"
    / "migrate_hpp2_18gbps_data.py"
)
_SPEC = importlib.util.spec_from_file_location("migrate_hpp2_18gbps_data", SCRIPT)
migration = importlib.util.module_from_spec(_SPEC)
assert _SPEC and _SPEC.loader
sys.modules[_SPEC.name] = migration
_SPEC.loader.exec_module(migration)


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _valid_source(root: Path) -> Path:
    source = root / "data/profiles"
    _write_csv(
        source / "network/a2f_h200_to_hpp2/m2n_transfer_lut.csv",
        [
            "link_type",
            "transfer_mode",
            "size",
            "roofline.m2n.single_link_gbps",
            "roofline.m2n.hpp2_host_pcie_ms",
            "effective_bw_gbps",
        ],
        [
            {
                "link_type": "RDMA_IB_400G_Direct",
                "transfer_mode": "gpudirect_or_dev_rdma",
                "size": "5120",
                "roofline.m2n.single_link_gbps": "144",
                "roofline.m2n.hpp2_host_pcie_ms": "0",
                "effective_bw_gbps": "144",
            },
            {
                "link_type": "RDMA_IB_400G_HostBounce",
                "transfer_mode": "host_staged_rdma",
                "size": "5120",
                "roofline.m2n.single_link_gbps": "144",
                "roofline.m2n.hpp2_host_pcie_ms": "0.0002844444444",
                "effective_bw_gbps": "72",
            },
        ],
    )
    _write_csv(
        source / "network/hpp2_16rank/weight_stream_lut.csv",
        [
            "num_workers",
            "num_layers",
            "time_stats.weight_stream.median",
            "effective_bw_gbps",
        ],
        [
            {
                "num_workers": "16",
                "num_layers": str(depth),
                "time_stats.weight_stream.median": median,
                "effective_bw_gbps": "144",
            }
            for depth, median in (
                (1, "0.2594133333"),
                (2, "0.5188266667"),
                (3, "0.77824"),
            )
        ],
    )
    _write_csv(
        source / "cpu_overhead/hpp2_16rank/cpu_overheads_kernel_only.csv",
        [
            "tensor_parallel_degree",
            "prepare_inputs_e2e_mean",
            "prepare_inputs_e2e_median",
            "prepare_inputs_e2e_source",
        ],
        [
            {
                "tensor_parallel_degree": "16",
                "prepare_inputs_e2e_mean": "0.0002844444444",
                "prepare_inputs_e2e_median": "0.0002844444444",
                "prepare_inputs_e2e_source": "estimated_hostbounce_pcie",
            }
        ],
    )
    _write_csv(
        source / "network/hpp2_16rank/all_reduce.csv",
        [
            "num_workers",
            "roofline.ring.send_bytes_per_rank",
            "time_stats.all_reduce.median",
            "estimate.local_ddr_copy_8sdma_ms",
        ],
        [
            {
                "num_workers": "16",
                "roofline.ring.send_bytes_per_rank": "9600",
                "time_stats.all_reduce.median": "0.0005333333333",
                "estimate.local_ddr_copy_8sdma_ms": "9.069437884e-05",
            }
        ],
    )
    return root


def test_incomplete_source_leaves_destination_untouched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = _valid_source(tmp_path / "source")
    weight = source / "data/profiles/network/hpp2_16rank/weight_stream_lut.csv"
    with weight.open(newline="", encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle) if row["num_layers"] != "3"]
        fieldnames = list(rows[0])
    _write_csv(weight, fieldnames, rows)

    dest = tmp_path / "dest"
    sentinel = dest / "network/hpp2_16rank/all_reduce.csv"
    sentinel.parent.mkdir(parents=True)
    sentinel.write_bytes(b"old-table")
    monkeypatch.setattr(migration, "DEST_PROFILES", dest)
    monkeypatch.setattr(
        sys, "argv", ["migrate_hpp2_18gbps_data.py", "--source", str(source)]
    )

    with pytest.raises(SystemExit, match="missing TP16 weight-stream rows for 3"):
        migration.main()
    assert sentinel.read_bytes() == b"old-table"
    assert not (dest / "network/a2f_h200_to_hpp2/m2n_transfer_lut.csv").exists()


def test_complete_source_publishes_all_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = _valid_source(tmp_path / "source")
    dest = tmp_path / "dest"
    monkeypatch.setattr(migration, "DEST_PROFILES", dest)
    monkeypatch.setattr(
        sys, "argv", ["migrate_hpp2_18gbps_data.py", "--source", str(source)]
    )

    assert migration.main() == 0
    for relative in migration.OUTPUT_FILES:
        assert (dest / relative).is_file(), relative
    with (dest / "network/hpp2_16rank/all_reduce.csv").open(
        newline="", encoding="utf-8"
    ) as handle:
        row = next(csv.DictReader(handle))
    assert row["roofline.ring.link"] == "die2die"
    assert float(row["time_stats.all_reduce.median"]) == pytest.approx(
        3.60902255639e-05, rel=1e-9
    )
