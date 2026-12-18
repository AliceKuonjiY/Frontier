"""V7.1 regression, conservation, network accounting and historical CLI compatibility."""
import json
from pathlib import Path

import pytest

from frontier.performance.build_direct_m2n import build
from experiments.accuracy.evaluate import check_budget
from frontier.engine.cli import main
from frontier.performance.direct_m2n import budget
from frontier.engine.engine import Engine, Layout, read_af
from frontier.performance.gpu import gpu_ms

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MODEL = ROOT / "data/profiles"
PD = "PD-P4TP2-D4TP2"
GPU = json.loads((MODEL / "gpu_profile.json").read_bytes())


def test_rebuild_profile():
    assert build() == json.loads((MODEL / "direct_m2n_profile.json").read_bytes())


@pytest.mark.parametrize("n", range(1, 33))
@pytest.mark.parametrize("rate", [9, 18, 36])
def test_split_and_transfer(n, rate):
    item = budget(GPU, n, rate, 5)
    full = gpu_ms(GPU, 2, 0, n)
    assert item["gpu_full_ms"] == full
    assert item["graph_width"] == 1 << (n - 1).bit_length()
    assert 0 < item["attention_ms"] < full
    assert item["attention_ms"] + item["gpu_ffn_ms"] == pytest.approx(full)
    assert item["ffn_device_ms"] > 0
    assert item["pcie_activation_ms"] == item["weight_stream_ms"] == item["endpoint_ms"] == 0
    assert item["wire_ms"] == pytest.approx(n * 5120 * 72 / (rate * 1e6))
    assert item["startup_ms"] == pytest.approx(.36)
    assert item["total_ms"] == pytest.approx(item["attention_ms"] + item["ffn_device_ms"]
                                              + item["wire_ms"] + .36)


def test_padding_is_not_network_traffic():
    x, y = (budget(GPU, n, 36, 0) for n in (25, 32))
    assert x["attention_ms"] == y["attention_ms"]
    assert x["wire_ms"] / y["wire_ms"] == pytest.approx(25 / 32)
    assert y["wire_ms"] == pytest.approx(.32768)


@pytest.mark.parametrize("rate", [9, 18, 36])
@pytest.mark.parametrize("hop", [0, 2, 5, 10, 15, 20])
def test_per_hop_timing_without_queue(rate, hop):
    layout = Layout.parse(PD)
    def once(us):
        return Engine(layout, 7, bandwidth=rate, direct_m2n=True, hop_us=us,
                      keep_steps=True).run(layout.burst(1))
    first, result = once(0), once(hop)
    assert result["version"] == 7 and result["hpp2_projection"]
    assert result["totals"]["da_batch_steps"] == 64
    assert result["totals"]["df_queue_ms"] == 0
    assert result["requests"][0]["output"] == 64
    check_budget(result["totals"], 1, rate, hop)
    assert result["metrics"]["tpot"] - first["metrics"]["tpot"] == pytest.approx(72 * hop / 1000)
    assert result["metrics"]["e2e"] - first["metrics"]["e2e"] == pytest.approx(64 * 72 * hop / 1000)


@pytest.mark.parametrize("batch", [2, 16, 32, 64])
def test_shared_df_and_matched_prefill(batch):
    layout = Layout.parse(PD)
    inputs = layout.burst(batch)
    pure = Engine(layout).run(inputs)
    direct = Engine(layout, direct_m2n=True, bandwidth=36, hop_us=5).run(inputs)
    assert pure["version"] == 7 and not pure["hpp2_projection"]
    assert "wire_ms" not in pure["totals"]
    assert direct["totals"]["df_queue_ms"] > 0
    check_budget(direct["totals"], batch, 36, 5)
    for a, b in zip(pure["requests"], direct["requests"], strict=True):
        for key in ("arrival_ms", "p", "d", "kv_start_ms", "kv_end_ms", "prefill_end_ms", "output"):
            assert a[key] == b[key]
        assert b["output"] == 64 and b["kv_end_ms"] < b["first_ms"] < b["last_ms"]


@pytest.mark.parametrize("name", ["local8.json", "history16.json"])
def test_v7_pure_gpu_replay_is_v6(name):
    samples = json.loads((DATA / "fixtures" / name).read_bytes())
    for q in samples:
        layout = Layout.parse(q["layout"], "cross" if q["suite"].endswith("16") else "local")
        a, b = [Engine(layout, version=v).run(q["inputs"]) for v in (6, 7)]
        for field in ("requests", "metrics", "totals"):
            assert a[field] == b[field], q["run"]


@pytest.mark.parametrize("kw", [
    dict(version=6, direct_m2n=True), dict(version=7, af={}),
    dict(direct_m2n=True, hop_us=-1), dict(direct_m2n=True, hop_us=float("nan")),
    dict(direct_m2n=True, bandwidth=0), dict(direct_m2n=True, bandwidth=float("inf")),
    dict(version=7, hop_us=2),
])
def test_invalid_options(kw):
    with pytest.raises(ValueError):
        Engine(Layout.parse(PD), **kw)


def test_legacy_separation_and_capacity():
    layout = Layout.parse(PD)
    af = read_af(DATA / "legacy/service_18GBps.csv")
    with pytest.raises(ValueError):
        Engine(layout, 7, af=af, direct_m2n=True)
    with pytest.raises(ValueError):
        Engine(Layout.parse("CO-TP2"), direct_m2n=True)
    with pytest.raises(ValueError):
        Engine(layout, direct_m2n=True).run(layout.burst(65))
    with pytest.raises(ValueError):
        Engine(layout, direct_m2n=True).run([(0, 0, 0)] * 33)
    assert Engine(layout, 6, af=af).run(layout.burst(2))["version"] == 6


def test_cli_v7(capsys):
    base = ["--deployment", PD, "--batch", "32"]
    main(base + ["--direct-m2n", "--bandwidth", "36", "--hop-us", "5"])
    result = json.loads(capsys.readouterr().out)
    assert result["version"] == 7 and result["direct_m2n"]
    assert result["weight_stream_layers"] == 0 and result["m2n_protocol"] == "rdma"
    check_budget(result["totals"], 32, 36, 5)
    for bad in (["--hop-us", "1"], ["--direct-m2n", "--version", "6"],
                ["--direct-m2n", "--af-table", "no.csv"]):
        with pytest.raises(SystemExit):
            main(base + bad)
