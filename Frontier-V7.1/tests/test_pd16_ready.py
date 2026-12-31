"""Small reproducible counterexamples for PD transport and frontier extraction."""
import argparse
import heapq
import pytest
from frontier.engine.engine import Engine, Job, Layout
from frontier.performance.kv_policy import KVPolicy, DEFAULT_KV, add_kv_options, parse_kv
from experiments.pd16.ingest import duration_union
from experiments.pd16.profiles import LayoutPD, Model
from experiments.pd16.analysis import pareto
from experiments.pd16.runner import unit


def client(dispatch="ready", blocking=1.0):
    e = Engine(Layout.parse("PD-P8TP2-D8TP2", "cross"),
               kv=KVPolicy(link="cross", sender="wire", blocking=blocking, dispatch=dispatch))
    e.performance.service = 5.0
    e.performance.wire = 2.0
    e.performance.kv_ready_ms = 1.25
    e.admitted = []
    e.submit = lambda w, jobs: e.admitted.extend((j.seq, e.now) for j in jobs)
    return e


def drain(e):
    while e.queue:
        t, _, _, action = heapq.heappop(e.queue)
        assert t >= e.now
        e.now = t
        action.handle_event(None)
    assert not e._kv_waiting


def test_ready_does_not_reserve_an_idle_sender_for_a_congested_destination():
    slow = client("reserve")
    good = client()
    for engine in [slow, good]:
        # P1->D0 starts at 0. P0->D0 must wait until 5. P0->D1 can start at 0.
        reqs = [Job(0, 0, 1, 0), Job(1, 0, 0, 0), Job(2, 0, 0, 1)]
        for req in reqs:
            engine.reserve(req.p, req.d, [req])
        drain(engine)
        assert reqs[2].pull_start == (0 if engine is good else 7)
        assert reqs[1].pull_start == 5.0
        assert all(r.kv_end-r.pull_start == 5.0 for r in reqs)
        assert engine.totals["kv_busy_replica_ms"] == 15
        assert sorted(engine.admitted) == [(r.seq, r.kv_end+1.25) for r in reqs]


def test_sender_released_before_receiver_no_duplicate_on_simultaneous_release():
    e = client(blocking=0.0)
    jobs = [Job(0,0,0,0), Job(1,0,0,0), Job(2,0,0,1), Job(3,0,1,1)]
    e.reserve(0,0,jobs[:2])
    e.reserve(0,1,[jobs[2]])
    e.reserve(1,1,[jobs[3]])
    drain(e)
    assert [r.pull_start for r in jobs] == [0,5,7,0]
    assert sorted(n for n,t in e.admitted) == [0,1,2,3]
    assert all(r.kv_end-r.pull_start == 5.0 for r in jobs)


def test_two_tickets_one_sender_take_wire_time():
    e = client()
    a, b = Job(0,0,0,0), Job(1,0,0,1)
    e.reserve(0,0,[a])
    e.reserve(0,1,[b])
    drain(e)
    assert [a.pull_start,b.pull_start,a.kv_end,b.kv_end] == [0,2,5,7]


def test_legacy_metadata_and_profile_default(monkeypatch):
    from frontier.performance import kv_policy as k
    parser = argparse.ArgumentParser()
    add_kv_options(parser)
    assert parse_kv(parser, parser.parse_args([])) == DEFAULT_KV
    assert "dispatch" not in DEFAULT_KV.metadata()
    with pytest.raises(ValueError):
        KVPolicy(dispatch="drop")
    monkeypatch.setattr(k, "read_services", lambda path: ((k.Service("cross", 2, 2, "X22", 2.1, 1, 1),), "test"))
    args = ["--kv-mode","profile","--kv-profile","04_replica_service.csv","--kv-sender","wire"]
    assert parse_kv(parser, parser.parse_args(args)).dispatch == "ready"
    assert parse_kv(parser, parser.parse_args(args+["--kv-dispatch","reserve"])).dispatch == "reserve"


def test_shape_transfer_union_and_budget():
    assert Model("q3",2560,9728,32,8).payload() == 72 * 2**20
    assert Model("q25",2048,11008,16,2).payload() == 18 * 2**20
    assert duration_union([(1,6),(3,5),(6,9),(8,10),(13,14)]) == pytest.approx(10e-6)
    assert LayoutPD(8,16,"DDR",128).nd == 1
    assert LayoutPD(8,2,"GPU",128).nd == 4
    assert LayoutPD(4,8,"HBM",32).nd == 3
    with pytest.raises(ValueError):
        LayoutPD(6,16,"DDR",128)
    with pytest.raises(ValueError):
        LayoutPD(8,32,"HBM",32)


def test_ties_and_dominated_points_do_not_inflate_frontier():
    xy = [(2,2),(1,3),(2,1),(2,2),(3,1),(1,1),(1,2)]
    rows = [dict(tps=x,user=y,config="c",cap=i) for i,(x,y) in enumerate(xy)]
    assert [r["cap"] for r in pareto(rows)] == [1,0,4]
    assert unit(401,100).startswith(unit(401,50))
    assert not unit(401,100).startswith(unit(402,50))


def test_unsplit_table_uses_stock_engine_and_keeps_fifo_after_admission():
    from frontier.performance.pd_steps import PDSteps
    table = PDSteps("DDR", 2, (0,) + (3.,)*8, (0,1.5,2.), .001, 1., 2., "fixture")
    layout = Layout("PD16",16,4,1,2,16,placement="cross")
    e = Engine(layout, kv=KVPolicy(dispatch="ready", sender="wire"), pd_steps=table,
               keep_steps=True, keep_details=True)
    out = e.run_arrival_trace([(0., i%4, 0) for i in range(9)])
    assert type(e) is Engine and out["pd_only"] and out["hpp2_count"] == 8
    assert len(out["requests"]) == 9
    assert all(len(r["tokens_ms"])==64 for r in out["requests"])
    assert all(len(row["requests"]) <= 2 for row in out["details"]["commits"])
    assert out["totals"]["kv_busy_replica_ms"] == 9*2.
    assert e.performance.kv_report()["source"] == "fixture"
    assert out["metrics"]["tps_per_h200"] == out["metrics"]["tps"]/8
    with pytest.raises(ValueError):
        Engine(Layout("PD16",16,4,2,2,16,placement="cross"),pd_steps=table)
    with pytest.raises(ValueError):
        Engine(layout,kv=KVPolicy("wire"),pd_steps=table)

