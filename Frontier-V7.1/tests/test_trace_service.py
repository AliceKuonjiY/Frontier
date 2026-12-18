"""Service model contract and causal invariants. No benchmark outcome targets."""
import copy
import json
import math
from pathlib import Path

import pytest

from frontier.engine.cli import main
from frontier.engine.engine import Engine, Layout, read_af
from experiments.accuracy.fit_service import busy_ms
from experiments.accuracy.evaluate import pareto

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PD = "PD-P4TP2-D4TP2"
NAMES = ["CO-TP" + str(t) for t in (1, 2, 4, 8)] + [
    f"PD-P4TP{p}-D4TP{d}" for p in (1, 2, 4) for d in (1, 2, 4)
]


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("batch", [1, 16, 32, 64])
def test_output_count_and_order(name, batch):
    layout = Layout.parse(name)
    result = Engine(layout, keep_steps=True).run(layout.burst(batch))
    assert len(result["requests"]) == batch
    for q in result["requests"]:
        assert q["arrival_ms"] < q["prefill_end_ms"] <= q["first_ms"] < q["last_ms"] < q["end_ms"]
        assert q["ttft"] + 63 * q["tpot"] == pytest.approx(q["last_ms"] - q["arrival_ms"])
        assert q["output"] == 64
        if layout.d:
            assert q["prefill_end_ms"] <= q["kv_start_ms"] < q["kv_end_ms"] < q["first_ms"]
            assert (
                sum(q["seq"] in r["requests"] for r in result["steps"] if r["stage"] == "decode")
                == 64
            )
        else:
            assert q["kv_end_ms"] == 0
    m = result["metrics"]
    assert m["tps"] == pytest.approx(batch * 64000 / max(q["end_ms"] for q in result["requests"]))
    assert m["tps_per_user"] == pytest.approx(1000 / m["tpot"])
    assert m["tps_per_h200"] == pytest.approx(m["tps"] / 8)


@pytest.mark.parametrize("v", range(2, 7))
@pytest.mark.parametrize("name", ["CO-TP2", "PD-P8TP2-D8TP2"])
def test_cross_and_translation(v, name):
    layout = Layout.parse(name, "cross")
    data = [(i * 0.25, p, d) for i, (_, p, d) in enumerate(layout.burst(128))]
    first = Engine(layout, v).run(data)
    other = Engine(layout, v).run([(t + 50, p, d) for t, p, d in data])
    assert first["metrics"] == pytest.approx(other["metrics"])
    assert first["metrics"]["tps_per_h200"] == pytest.approx(first["metrics"]["tps"] / 16)


def test_calibration_partition():
    profile = json.loads((ROOT / "data/profiles/service_profile.json").read_text())
    assert all(
        r.startswith(("A", "T")) and r.endswith("-light") for r in profile["calibration_runs"]
    )
    assert len(set(profile["calibration_runs"])) == 23
    assert 0 < profile["medians_ms"]["cross_service"] < profile["medians_ms"]["local_service"]
    assert profile["kv_bytes"] == 72 * 1024**2


def test_union():
    assert busy_ms([(1, 11), (11, 14), (5, 9), (2, 10), (18, 23)]) == 18 / 1e6
    with pytest.raises(ValueError):
        busy_ms([(4, 2)])


def test_intervals_and_freeze():
    layout = Layout.parse(PD)
    xs = layout.burst(64)
    before = copy.deepcopy(xs)
    r = Engine(layout, keep_steps=True).run(xs)
    assert before == xs
    assert r["totals"]["d_blocked_ms"] > 0
    for index in (0, 1):
        kv = [s for s in r["steps"] if s["stage"] == "kv" and s["worker"] == "d" + str(index)]
        assert all(a["end_ms"] <= b["start_ms"] for a, b in zip(kv, kv[1:]))
    assert r == Engine(layout, keep_steps=True).run(xs)


def test_df_contention_and_wires():
    layout = Layout.parse(PD)
    table = read_af(DATA / "legacy/service_18GBps.csv")
    x = Engine(layout, af=table, bandwidth=9).run(layout.burst(2))
    y = Engine(layout, af=table, bandwidth=36).run(layout.burst(2))
    assert x["totals"]["df_queue_ms"] > 0
    assert x["metrics"]["tps"] < y["metrics"]["tps"]
    with pytest.raises(ValueError):
        Engine(layout, af=table).run(layout.burst(65))
    with pytest.raises(ValueError):
        Engine(Layout.parse("CO-TP2"), af=table)


@pytest.mark.parametrize(
    "inputs",
    [[], [(math.nan, 0, 0)], [(0, 1, 2)], [(-1.0, 0, 0)], [(0.0, 0, -1)], [(0, 0, 0)] * 129],
)
def test_reject_invalid(inputs):
    with pytest.raises(ValueError):
        Engine(Layout.parse(PD)).run(inputs)


def test_pareto_ties():
    points = [
        dict(tps_user=x, tps_h200=y) for x, y in [(1, 4), (3, 1), (2, 2), (1, 3), (1, 4), (2, 1)]
    ]
    pareto(points)
    assert [p["frontier"] for p in points] == [True, True, True, False, True, False]


def test_cli(tmp_path):
    arr = tmp_path / "arr.csv"
    arr.write_text("arrival_ms,p,d\n12.5,0,0\n12.75,1,1\n")
    out = tmp_path / "res.json"
    main(["--deployment", PD, "--arrivals", str(arr), "--output", str(out)])
    data = json.loads(out.read_text())
    assert data["batch"] == 2
    assert data["requests"][0]["arrival_ms"] == 12.5
    with pytest.raises(SystemExit):
        main(["--deployment", PD, "--batch", "3", "--bandwidth", "18"])
