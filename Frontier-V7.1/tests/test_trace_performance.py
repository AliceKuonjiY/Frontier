"""Regression tests for the shared Trace timing model, independent of queues."""
import pytest

from frontier.engine.deployment import Layout
from frontier.performance.gpu import gpu_ms
from frontier.performance.hpp2_sol import LAYERS, SOLConfig, VECTOR_BYTES, device_cost
from frontier.performance.performance import PerformanceModel


def test_af16_kv_placement_and_inclusive_service():
    local = Layout.af16("hpp2", 4, 4, 8, replay_local=True)
    cross = Layout.af16("hpp2", 4, 4, 8)
    assert local.cards == cross.cards == 16
    a, b = PerformanceModel(local, 7), PerformanceModel(cross, 7)
    assert (a.link, b.link) == ("local", "cross")
    assert a.wire < b.wire
    for model in (a, b):
        assert model.kv_cost(4) == 4 * model.m[model.link + "_service"]
        assert model.kv_ready_ms == model.m[model.link + "_ready_to_worker"]
        assert model.token_tail("d") == pytest.approx(
            model.m[model.link + "_worker_to_client"] - model.cycle("2", 1, model.forward("d", 2, 0, 1))
        )
    assert a.prefill_overhead(1) == a.m["p_first_tail"] + a.m["local_to_pull"]
    assert a.prefill_overhead(8) == pytest.approx(8 * a.m["p_tail_per_request"] + a.m["group_submit"])
    assert b.prefill_overhead(8) == 8 * b.m["p_tail_per_request"] + b.m["cross_to_pull"]


@pytest.mark.parametrize("version", range(2, 8))
@pytest.mark.parametrize("ptp,dtp", [(1, 2), (4, 2), (2, 4), (4, 4)])
def test_wire_floor_and_version_boundaries(version, ptp, dtp):
    layout = Layout.parse(f"PD-P8TP{ptp}-D8TP{dtp}", "cross")
    model = PerformanceModel(layout, version)
    profile = model.profile
    ranks = min(ptp, dtp) if version >= 5 else 1
    bits_per_rank = 8 * profile["kv_bytes"] / ranks
    wire = profile["cross_wire_latency_ms"] + bits_per_rank / (profile["cross_wire_gbps"] * 1e6)
    assert model.wire == pytest.approx(wire)
    expected = 3 * max(wire, model.m["cross_service"]) if version >= 5 else wire
    assert model.kv_cost(3) == pytest.approx(expected)
    delays = (model.ingress_ms, model.close_ms, model.kv_ready_ms,
              model.prefill_overhead(1), model.token_tail("d"))
    for delay in delays:
        assert (delay > 0) == (version >= 4)


def test_colocated_worker_skips_kv_and_keeps_cpu_overheads():
    layout = Layout.parse("CO-TP2")
    model = PerformanceModel(layout, 7)
    assert model.kv_cost(3) == model.wire == model.kv_ready_ms == model.prefill_overhead(3) == 0.0
    assert model.token_tail("co") == model.m["co_tail"]
    assert model.forward("co", 2, 512, 1) == pytest.approx(model.m["co_launch"])
    cpu = model.profile["sync_host_ms"]["2"]
    host = (cpu["16"] + cpu["32"]) / 2
    assert model.cycle("2", 24, 0.1) == pytest.approx(host)
    assert model.cycle("2", 24, 4.0) == 4.0 + model.m["dispatch_gap"]
    assert PerformanceModel(layout, 2).cycle("2", 24, 4.0) == pytest.approx(4.0 + host)


@pytest.mark.parametrize("tp", (1, 2, 4, 8))
@pytest.mark.parametrize("tokens", (512, 4096))
def test_prefill_launch_floor(tp, tokens):
    model = PerformanceModel(Layout.parse(f"PD-P8TP{tp}-D8TP2", "cross"), 7)
    launch = model.profile["launch_ms"]
    floor = model.m["p_launch"] * launch[str(tp)] / launch["2"]
    assert model.forward("p", tp, tokens, 0) == max(gpu_ms(model.gpu, tp, tokens, 0), floor)


@pytest.mark.parametrize("n", range(1, 33))
def test_same_h200_attention_actual_ffn_and_m2n_width(n):
    model = PerformanceModel(Layout.af16("hpp2", 4, 4, 8), 7)
    sol = SOLConfig(0.8, 0.6, 0.5)
    gpu = model.budget(n, 18, 2, hpp2_tp=None)
    hybrid = model.budget(n, 18, 2, hpp2_tp=16, sol=sol)
    assert gpu["attention_ms"] == hybrid["attention_ms"]
    assert gpu["gpu_full_ms"] == hybrid["gpu_full_ms"] == model.forward("d", 2, 0, n)
    assert gpu["ffn_device_ms"] == gpu["gpu_ffn_ms"]
    assert hybrid["ffn_device_ms"] == device_cost(n, 16, sol)["ffn_device_ms"]
    assert hybrid["wire_ms"] == gpu["wire_ms"] == 2 * LAYERS * n * VECTOR_BYTES / 18e6
    assert hybrid["startup_ms"] == gpu["startup_ms"] == 2 * LAYERS * 2 / 1000
    assert hybrid["weight_stream_ms"] == hybrid["pcie_activation_ms"] == 0.0
