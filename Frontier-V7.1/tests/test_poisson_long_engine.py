"""AF16 arrival replay uses the original scheduler and never truncates a trace."""
import math

import pytest

from frontier.engine.engine import Engine, Layout, LAYERS, OUTPUT
from frontier.engine.arrivals import replay


@pytest.mark.parametrize("group,p,a,f", [
    ("hpp2", 4, 4, 8), ("h200", 4, 8, 4), ("h200", 6, 2, 8),
])
@pytest.mark.parametrize("sample", ["simultaneous", "poisson", "unsorted"])
def test_online_matches_finite_replay_exactly(group, p, a, f, sample):
    layout = Layout.af16(group, p, a, f, max_active=9)
    if sample == "simultaneous":
        inputs = layout.burst(128)
    elif sample == "poisson":
        inputs = layout.poisson(200, 42, 64)
    else:
        inputs = [(t, i % layout.p, i % layout.d)
                  for i, t in enumerate([4.5, 0, 12, 7, 0, 0.5, 7, 0.5])]
    finite = Engine(layout, keep_steps=True, keep_details=True)
    online = Engine(layout, keep_steps=True, keep_details=True)
    expected = finite.run(inputs)
    result = online.run_arrival_trace(iter(inputs))
    for request in result["requests"]:
        times = request.pop("tokens_ms")
        assert times == expected["details"]["tokens"][request["seq"]]
        assert len(times) == OUTPUT
        assert (times[0], times[-1]) == (request["first_ms"], request["last_ms"])
    assert result == expected
    assert online.residency == finite.residency
    assert online.slots == finite.slots
    assert online._event_id == finite._event_id


@pytest.mark.parametrize("group,p,a,f,limit", [
    ("hpp2", 2, 6, 8, 32), ("hpp2", 4, 4, 8, 7), ("h200", 2, 12, 2, 32),
])
def test_overload_drains_all_requests_with_bounded_activation_storage(group, p, a, f, limit):
    engine = Engine.for_af16(group, p, a, f, max_active=limit, keep_steps=True)
    # Route all KV to A0 so that even a single Prefill replica overflows it.
    inputs = [(10 + i * .01, i % (p // 2), 0) for i in range(257)]
    result = engine.run_arrival_trace(inputs)
    assert result["batch"] == len(result["requests"]) == len(inputs)
    assert engine.residency["hpp2_activation_slots"] == (a // 2 * limit if group == "hpp2" else 0)
    assert result["totals"]["decode_tokens"] == OUTPUT * len(inputs)
    assert result["totals"]["f_layer_calls"] == LAYERS * sum(result["width_counts"].values())
    assert result["totals"]["max_width"] == limit
    assert result["totals"]["max_waiting"] > 0
    admitted = dict.fromkeys(seq for step in result["steps"] if step["stage"] == "attention_ffn"
                             for seq in step["requests"])
    kv_order = [seq for step in result["steps"] if step["stage"] == "kv" for seq in step["requests"]]
    assert list(admitted) == kv_order
    assert all(not w.active and not w.waiting for w in engine.p + engine.d)
    for i, request in enumerate(result["requests"]):
        assert request["seq"] == i
        assert (request["arrival_ms"], request["p"], request["d"]) == inputs[i]
        tokens = request["tokens_ms"]
        assert len(tokens) == OUTPUT and tokens[0] > request["kv_end_ms"]
        assert all(t1 < t2 for t1, t2 in zip(tokens, tokens[1:]))
    with pytest.raises(ValueError, match="fresh engine"):
        engine.run_arrival_trace(inputs)


def test_finite_limits_are_unchanged_and_online_inputs_are_still_validated():
    layout = Layout.af16("hpp2", 4, 4, 8)
    rows = [(0, 0, 0)] * 129
    with pytest.raises(ValueError, match="1..128"):
        Engine(layout).run(rows)
    with pytest.raises(ValueError, match="1..128"):
        replay(rows, layout.p, layout.d)
    with pytest.raises(ValueError, match="AF16"):
        Engine(Layout.parse("PD-P4TP2-D4TP2")).run_arrival_trace(rows)
    with pytest.raises(ValueError, match="at least one"):
        Engine(layout).run_arrival_trace([])
    for invalid in ((-1, 0, 0), (math.inf, 0, 0), (0, 2, 0), (0, 0, 2)):
        with pytest.raises(ValueError, match="routing or arrival"):
            Engine(layout).run_arrival_trace(rows + [invalid])
