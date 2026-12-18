"""The V7.1 resident experiment must preserve the hardware planning defaults."""
import pytest

from experiments.heterogeneous import ideal
from experiments.heterogeneous.model import CONCURRENCY, point as original_point
from frontier.performance.residency import HPP2DeviceSKUConfig


def test_sku_remains_strict_after_ideal_admission():
    mem, act = ideal.admission()
    assert mem.usable_memory_bytes == 170 * 2**20
    assert mem.nominal_memory_bytes - mem.usable_memory_bytes == 22 * 2**20
    assert mem.planning_overhead_bytes == mem.streamed_ffn_layers == mem.staging_buffer_count == 0
    assert act.activation_bytes_per_token == 19008
    strict = HPP2DeviceSKUConfig()
    assert strict.get_planning_overhead_bytes() == 10*2**20
    assert strict.get_usable_memory_bytes() == 170*2**20
    assert mem.resident_weight_bytes + strict.get_planning_overhead_bytes() > mem.usable_memory_bytes


@pytest.mark.parametrize("p,a,f", ideal.HPP2_SPLITS)
@pytest.mark.parametrize("c", CONCURRENCY)
def test_all_resident(p, a, f, c):
    r = ideal.point("hpp2", p, a, f, c)
    assert r["hpp2_resident_layers"] == 36 and r["f_tp"] == 16 and r["f_replicas"] == 1
    assert r["hpp2_fp8_weights_mib_per_die"] == 160.3125
    buffers = min(c, 32*(a//2))
    assert r["max_width"] <= min(32, buffers)
    assert r["hpp2_activation_slots"] == buffers
    assert r["hpp2_bf16_buffers_mib_per_die"] == buffers*19008/2**20
    assert r["hpp2_free_mib_per_die"] == 170 - (168099840 + buffers*19008)/2**20
    assert r["hpp2_free_mib_per_die"] > 7.94
    assert r["weight_stream_ms"] == r["pcie_activation_ms"] == r["endpoint_ms"] == 0
    assert r["wire_ms"] == pytest.approx(64*c*72*5120/18e6)
    assert r["fits_170"] and r["streamed_ffn_layers"] == 0


@pytest.mark.parametrize("bad", [("hpp2", 6, 6, 4, 48), ("hpp2", 2, 4, 10, 48),
                                 ("hpp2", 4, 4, 8, 129), ("h200", 4, 4, 4, 32)])
def test_no_substitution_for_unavailable_configuration(bad):
    with pytest.raises(ValueError):
        ideal.point(*bad)


@pytest.mark.parametrize("g", ("h200", "hpp2"))
def test_unchanged_simulation_clock(g):
    args = (g, 4, 4, 8, 48)
    old, new = original_point(*args), ideal.point(*args)
    assert "fits_192" not in new and "fits_170" not in old
    for k in ("tps", "tps_user", "ttft_ms", "e2e_ms", "tpot_ms", "m2n_bytes", "df_queue_ms"):
        assert old[k] == new[k]
    if g == "hpp2":
        assert new["hpp2_activation_slots"] == 48 and new["max_width"] == 24


def test_counts():
    keys = list(ideal.keys())
    assert len(set(keys)) == len(keys) == 456
    assert len([r for r in keys if r[0] == "hpp2"]) == 57
    assert len([r for r in keys if r[3] == 8]) == 114
    assert len([r for r in keys if r[1:4] == ideal.FIXED]) == 38
