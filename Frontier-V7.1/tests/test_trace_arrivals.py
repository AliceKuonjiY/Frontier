"""Arrival order, routing and randomness shared by replay and synthetic traces."""
import random

import pytest

from experiments.qps import sweep as qps
from frontier.engine.arrivals import arrivals, burst, replay, unit_arrivals
from frontier.engine.engine import Engine, Layout


@pytest.mark.parametrize("name", ["CO-TP4", "PD-P4TP1-D4TP2", "PD-P4TP4-D4TP1"])
def test_routing_uses_replica_counts(name):
    layout = Layout.parse(name)
    p, d = layout.p, layout.d
    simultaneous = burst(128, p, d)
    poisson = arrivals(unit_arrivals(42, 128), 200, p, d)
    expected = [(i % p, i % (d or 1)) for i in range(128)]
    assert simultaneous == layout.burst(128)
    assert all(t == 0.0 for t, _, _ in simultaneous)
    assert [row[1:] for row in simultaneous] == [row[1:] for row in poisson] == expected
    assert replay(simultaneous, p, d) == simultaneous
    assert replay(poisson, p, d) == poisson


def test_paired_poisson_preserves_the_original_sample_and_api():
    assert qps.arrivals is arrivals
    assert qps.unit_arrivals is unit_arrivals
    state = random.getstate()
    times = unit_arrivals(42, 4)
    assert random.getstate() == state
    before = times.copy()
    assert arrivals(times, 50) == [
        (0.0, 0, 0), (20.40120574549602, 1, 1),
        (20.907782526350797, 0, 0), (27.340263807850107, 1, 1),
    ]
    assert times == before


def test_replay_keeps_recorded_order_ties_and_routes():
    rows = [[1.5, 1, 0], [0.0, 0, 0], [0.0, 0, 1]]
    layout = Layout.parse("PD-P4TP2-D4TP2")
    trace = replay(rows, layout.p, layout.d)
    assert trace == rows
    jobs = Engine(layout).run(trace)["requests"]
    assert [[j["arrival_ms"], j["p"], j["d"]] for j in jobs] == rows
    assert [j["seq"] for j in jobs] == [0, 1, 2]


@pytest.mark.parametrize("bad", [
    (float("nan"), 0, 0), (float("inf"), 0, 0), (-1, 0, 0), ("0", 0, 0),
    (0, False, 0), (0, 0, True), (0, 0, 0.5), (0, -1, 0), (0, 2, 0),
    (0, 0, -1), (0, 0, 1), (0, 1), (0, 0, 0, 0),
])
def test_replay_refuses_invalid_records(bad):
    with pytest.raises(ValueError, match="Invalid routing or arrival time"):
        replay([(0, 0, 0), bad], 2, 0)


@pytest.mark.parametrize("n", [0, 129])
def test_invalid_trace_sizes(n):
    with pytest.raises(ValueError, match="1..128"):
        burst(n, 1, 1)
    with pytest.raises(ValueError, match="1..128"):
        replay([(0, 0, 0)] * n, 1, 1)


@pytest.mark.parametrize("p,d", [(0, 1), (True, 1), (1, -1), (2, 1.5)])
def test_invalid_replica_counts(p, d):
    with pytest.raises(ValueError, match="replica counts"):
        burst(1, p, d)
    with pytest.raises(ValueError, match="replica counts"):
        arrivals([0.0, 1.0], 200, p, d)
    with pytest.raises(ValueError, match="replica counts"):
        replay([(0, 0, 0)], p, d)
