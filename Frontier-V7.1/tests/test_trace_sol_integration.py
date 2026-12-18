"""Cross-entry and isolation checks for V7.1, using the real service scheduler."""
import json
import math
from pathlib import Path

import pytest

from experiments.heterogeneous import ideal, study
from experiments.heterogeneous.model import AF16
from frontier.performance.build_direct_m2n import build
from frontier.engine.cli import main
from frontier.performance.direct_m2n import WIDTHS, budget
from frontier.engine.engine import Engine, Layout
from frontier.performance.hpp2_sol import DEFAULT_SOL, SOLConfig, device_cost

PD = "PD-P4TP2-D4TP2"
CUSTOM = SOLConfig(.53, .72, .35)


def test_profile_and_runtime_independent_of_legacy_ffn(monkeypatch):
    original = Path.open

    def no_legacy_file(path, *args, **kwargs):
        assert path.name != "service_18GBps.csv"
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", no_legacy_file)
    profile = build()
    assert profile["schema"] == 2 and profile["sol_audit"]["operators"] == 180
    assert not any("service_18GBps" in path for path in profile["input_sha256"])
    engine = AF16("hpp2", 4, 4, 8, sol=CUSTOM)
    assert engine.run(engine.layout.burst(48))["sol"]["overlap"] == .35


@pytest.mark.parametrize("split,tp", [((4, 4, 8), 16), ((4, 8, 4), 8), ((6, 8, 2), 4)])
@pytest.mark.parametrize("sol", [DEFAULT_SOL, SOLConfig(.4, .4), SOLConfig(overlap=0), CUSTOM])
def test_hpp2_used_once_without_changing_gpu_or_wire(split, tp, sol):
    model = AF16("hpp2", *split, sol=sol)
    gpu_model = AF16("h200", *split)
    for n in WIDTHS:
        x, y = model.costs[n], gpu_model.costs[n]
        assert x["ffn_device_ms"] == device_cost(n, tp, sol)["ffn_device_ms"]
        assert x["ffn_device_ms"] == x["hpp2_compute_ms"] + x["hpp2_reduce_ms"]
        assert x["total_ms"] == pytest.approx(x["attention_ms"] + x["ffn_device_ms"] + x["wire_ms"])
        assert y["ffn_device_ms"] == y["gpu_ffn_ms"]
        assert y["hpp2_compute_ms"] == y["hpp2_reduce_ms"] == 0
        for k in ("graph_width", "attention_ms", "gpu_ffn_ms", "wire_ms", "hops", "bytes_per_hop"):
            assert x[k] == y[k]
        assert x["startup_ms"] == x["weight_stream_ms"] == x["pcie_activation_ms"] == 0


def test_real_width_at_graph_boundary():
    model = AF16("hpp2", 4, 4, 8)
    a, b = model.costs[17], model.costs[24]
    assert a["graph_width"] == b["graph_width"] == 32
    assert b["attention_ms"] == a["attention_ms"]
    for k in ("hpp2_up_ms", "hpp2_act_ms", "hpp2_down_ms", "hpp2_reduce_ms", "wire_ms"):
        assert b[k] / a[k] == pytest.approx(24/17)
    for n in range(16, 25):
        assert model.costs[n + 1]["ffn_device_ms"] > model.costs[n]["ffn_device_ms"]
    assert budget(model.gpu, 24, 18, 10, sol=CUSTOM)["startup_ms"] == pytest.approx(.72)


def test_configurable_main_and_af16_replay(tmp_path):
    study.verify_reference(tmp_path, sol=CUSTOM)
    assert len(study.load_csv(tmp_path / "v7_replay.csv")) == 15
    with pytest.raises(ValueError, match="matching V7.1"):
        study.verify_reference(tmp_path, tmp_path / "v7_replay.csv")


def test_capacity_and_cli_with_nondefault_inputs(capsys):
    row = ideal.point("hpp2", 4, 4, 8, 128, sol=CUSTOM)
    assert row["hpp2_free_mib_per_die"] == pytest.approx(8.52734375)
    assert row["ffn_device_ms"] == pytest.approx(row["hpp2_reduce_ms"] + row["hpp2_compute_ms"])
    opts = ["--deployment", PD, "--batch", "32"]
    main(opts + ["--direct-m2n", "--compute-efficiency", ".53",
                 "--memory-efficiency", ".72", "--overlap", ".35"])
    cli = json.loads(capsys.readouterr().out)
    layout = Layout.parse(PD)
    expected = Engine(layout, direct_m2n=True, sol=CUSTOM).run(layout.burst(32))
    assert cli["metrics"] == expected["metrics"]
    assert cli["sol"] == expected["sol"] and not cli["measured_hpp2"]
    assert sum(int(k)*v for k,v in cli["width_counts"].items()) == 32*64
    assert sum(cli["width_counts"].values()) == cli["totals"]["da_batch_steps"]
    for wrong in (["--overlap", "0"], ["--direct-m2n", "--overlap", "nan"],
                  ["--direct-m2n", "--memory-efficiency", "0"]):
        with pytest.raises(SystemExit):
            main(opts + wrong)


def test_sensitivity_isolated():
    l = Layout.parse(PD)
    with pytest.raises(ValueError):
        Engine(l, sol=CUSTOM)
    with pytest.raises(ValueError):
        AF16("h200", 4, 4, 8, sol=CUSTOM)
    a, b = (AF16("hpp2", 4, 4, 8, sol=s) for s in (DEFAULT_SOL, CUSTOM))
    for n in WIDTHS:
        assert a.costs[n]["hpp2_reduce_ms"] == b.costs[n]["hpp2_reduce_ms"]
        assert a.costs[n]["hpp2_compute_ms"] < b.costs[n]["hpp2_compute_ms"]
        assert math.isfinite(b.costs[n]["total_ms"])
    assert AF16("hpp2", 4, 4, 8).costs == a.costs
