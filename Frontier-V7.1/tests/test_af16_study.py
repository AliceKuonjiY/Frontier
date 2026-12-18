"""Checks for the unified V7.1 16-card experiment."""
import math

import pytest

from experiments.heterogeneous.model import (
    AF16, BANDWIDTH, CONCURRENCY, GROUPS, SPLITS, f_pool, point, sram_mib,
)
from experiments.heterogeneous.study import frontier, mark, read_points, verify_reference, write_csv
from frontier.performance.direct_m2n import LAYERS, VECTOR_BYTES
from frontier.engine.engine import OUTPUT


@pytest.mark.parametrize("split", SPLITS)
@pytest.mark.parametrize("group", GROUPS)
def test_conserved_cards_payload_and_rates(group, split):
    p, a, f = split
    tp, replicas = f_pool(group, f)
    assert tp * replicas == f * (1 if group == "h200" else 2)
    assert (tp in (4, 8, 16)) if group == "hpp2" else tp == 2
    row = point(group, p, a, f, 48)
    assert row["kv_profile"] == "cross"
    assert row["tps"] == pytest.approx(48 * OUTPUT * 1000 / row["duration_ms"])
    assert row["tps_user"] == pytest.approx(1000 / row["tpot_ms"])
    assert row["max_width"] <= 32
    assert row["m2n_bytes"] == LAYERS * 2 * VECTOR_BYTES * 48 * OUTPUT
    assert row["wire_ms"] == pytest.approx(row["m2n_bytes"] / (BANDWIDTH * 1e6))
    assert row["hops"] == LAYERS * 2 * row["da_batch_steps"]
    assert row["attention_ms"] + row["gpu_ffn_ms"] == pytest.approx(row["gpu_full_ms"])
    assert (row["weight_stream_ms"], row["pcie_activation_ms"], row["endpoint_ms"]) == (0, 0, 0)
    assert row["fits_192"] == (group == "h200" or f == 8)
    if group == "h200":
        assert row["ffn_device_ms"] == row["gpu_ffn_ms"]


@pytest.mark.parametrize("group", GROUPS)
@pytest.mark.parametrize("count", (1, 31, 32, 33, 64, 128))
def test_admission(group, count):
    engine = AF16(group, 6, 2, 8)
    jobs = engine.layout.burst(count)
    assert set(t for t, _, _ in jobs) == {0}
    res = engine.run(jobs)
    assert len(res["requests"]) == count
    assert all(r["output"] == OUTPUT and r["first_ms"] >= r["kv_end_ms"]
               for r in res["requests"])
    assert res["totals"]["max_width"] <= 32
    assert (res["totals"]["max_waiting"] > 0) == (count > 32)


def test_grid_and_sram():
    assert len(set(SPLITS)) == 21
    assert len(set(CONCURRENCY)) == 19 and 48 in CONCURRENCY
    assert len([s for s in SPLITS if s[2] == 8]) == 3
    assert 170 < sram_mib(16, 1) < sram_mib(16, 32) < 192
    assert sram_mib(8, 1) > 192 and sram_mib(4, 1) > 192
    for p, a, f in SPLITS:
        assert p + a + f == 16 and all(n % 2 == 0 and n > 0 for n in (p, a, f))


def test_invalid_inputs():
    with pytest.raises(ValueError):
        AF16("h200", 4, 4, 4)
    with pytest.raises(ValueError):
        AF16("hpp2", 2, 6, 8, replay_local=True)
    with pytest.raises(ValueError):
        AF16("other", 4, 4, 8)
    with pytest.raises(ValueError):
        frontier([dict(tps=1, tps_user=math.nan)])


def test_maximize_both_axes_with_ties():
    rows = [dict(group=g, tps_user=x, tps=y) for g, x, y in (
        ("h200", 4, 1), ("h200", 4, 3), ("h200", 4, 3), ("h200", 3, 3),
        ("h200", 2, 4), ("hpp2", 5, 3), ("hpp2", 2, 4), ("hpp2", 2, 2))]
    scored = mark(rows)
    assert [i for i,r in enumerate(scored) if r["group_frontier"]] == [1, 2, 4, 5, 6]
    assert [i for i,r in enumerate(scored) if r["joint_frontier"]] == [4, 5, 6]


def test_historical_replays(tmp_path):
    verify_reference(tmp_path)


def test_mixed_stalls_csv(tmp_path):
    rows = mark([point(group, 2, 2, 12, c) for group in GROUPS for c in (1, 4, 48)])
    assert rows[0]["d_blocked_ms"] == 0 and any(r["d_blocked_ms"] > 0 for r in rows)
    dest = tmp_path / "points.csv"
    write_csv(dest, rows)
    assert read_points(dest) == rows
    with pytest.raises(ValueError):
        write_csv(dest, [rows[0], {"tps": 1}])
    assert read_points(dest) == rows
