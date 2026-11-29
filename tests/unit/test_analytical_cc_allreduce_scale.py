"""Tests for the analytical all-reduce latency and local-copy scale knobs."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from frontier.cc_backend.backends.analytical_cc_backend import AnalyticalCCBackend
from frontier.cc_backend.cc_backend_config import AnalyticalCCBackendConfig
from frontier.types import ClusterType

ALL_REDUCE_LUT = (
    Path(__file__).resolve().parents[2]
    / "data"
    / "profiling"
    / "network"
    / "hpp2_16rank"
    / "all_reduce.csv"
)
RING_BANDWIDTH_GBPS = 2984.0


def _lut_row(size: int = 5120) -> dict[str, str]:
    with ALL_REDUCE_LUT.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row.get("num_workers") == "16" and row.get("size") == str(size):
                return row
    raise AssertionError(f"missing 16-rank all-reduce row for size={size}")


def _backend(scale: float = 1.0, latency_us: float = 0.0) -> AnalyticalCCBackend:
    return AnalyticalCCBackend(
        AnalyticalCCBackendConfig(
            network_bandwidth_gbps=292.8,
            network_latency_us=latency_us,
            intra_node_bandwidth_gbps=RING_BANDWIDTH_GBPS,
            all_reduce_time_scale=scale,
        ),
        ClusterType.DECODE_FFN,
        "hpp2",
        "hpp2_16rank",
        16,
    )


def test_ring_model_matches_profiling_lut() -> None:
    row = _lut_row()
    predicted = _backend().predict_allreduce(5120, 16)
    assert predicted == pytest.approx(
        float(row["time_stats.all_reduce.median"]), rel=1e-9
    )


def test_local_copy_scale_reproduces_lut_estimate() -> None:
    row = _lut_row()
    scale = float(row["estimate.local_ddr_copy_8sdma_ms"]) / float(
        row["time_stats.all_reduce.median"]
    )
    predicted = _backend(scale=scale).predict_allreduce(5120, 16)
    assert predicted == pytest.approx(
        float(row["estimate.local_ddr_copy_8sdma_ms"]), rel=1e-9
    )


def test_fixed_latency_is_not_scaled() -> None:
    scale = 3.5238545109
    scaled_transfer = _backend(scale=scale).predict_allreduce(5120, 16)
    with_latency = _backend(scale=scale, latency_us=5.0).predict_allreduce(5120, 16)
    assert with_latency - scaled_transfer == pytest.approx(0.005, abs=1e-12)


@pytest.mark.parametrize("scale", [0.0, -1.0, float("nan"), float("inf")])
def test_rejects_non_positive_or_non_finite_scale(scale: float) -> None:
    with pytest.raises(ValueError, match="all_reduce_time_scale"):
        _backend(scale=scale)