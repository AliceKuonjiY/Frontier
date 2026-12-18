"""Check boundaries, pairing, screening and frontier construction without a long sweep."""
import json
import random

import pytest

from experiments.qps import online as p
from experiments.pareto import chart


def test_clock_uses_exponential_first_wait_and_common_random_numbers():
    first = random.Random(42).expovariate(1.0)
    times = p.poisson_times(200, 42, 5000)
    assert times[0] == first*1000/200 > 0
    assert all(0 < a < b < 5000 for a, b in zip(times, times[1:]))
    assert times == p.poisson_times(200, 42, 5000)
    assert times == [2*t for t in p.poisson_times(400, 42, 2500)]
    assert p.digest(times) != p.digest(p.poisson_times(200, 43, 5000))


def test_window_counts_warmup_tokens_excludes_drain_and_follows_arrival_cohort():
    def job(at, end, times):
        return dict(arrival_ms=at, end_ms=end, tokens_ms=times,
                    tpot=2., ttft=times[0]-at, e2e=end-at)
    requests = [job(1, 10, [4, 9]), job(5, 19, [10, 11, 18]),
                job(10, 22, [12, 19, 20, 21]), job(20, 30, [21, 23])]
    m = p.window_metrics(requests, 10, 20)
    assert (m["wip_start"], m["wip_end"], m["growth"]) == (2, 1, -1)
    assert m["tokens"] == 5 and m["tps"] == 500
    assert m["ttft_ms"] == 2 and m["e2e_ms"] == 12 and m["tps_user"] == 500
    assert m["arrivals"] == 1 and m["completions"] == 2
    assert m["c_mean"] == pytest.approx((9+10)/10)
    assert p.percentile([1, 2, 3], .95) == pytest.approx(2.9)


def test_concurrency_clips_both_window_edges_and_includes_queue_time():
    spans = [(0, 1), (0, 13), (2, 21), (10, 20), (13, 17), (18, 30), (20, 25)]
    requests = [dict(arrival_ms=a, end_ms=b) for a, b in spans]
    # Independent event occupancy at the midpoint of each unit interval.
    count = sum(a <= t+.5 < b for t in range(10,20) for a,b in spans)
    assert p.mean_concurrency(requests, 10, 20) == count/10 == 2.9
    with pytest.raises(ValueError, match="Invalid measurement"):
        p.mean_concurrency(requests, 20, 20)


def test_concurrency_annotations_pair_each_rate_with_its_own_measurement():
    rows = [dict(tps_user=x, tps=y, qps=q, c_mean=c, group_frontier=True)
            for x, y, q, c in [(240, 600, 50, 11.14), (241, 590, 50, 13.89),
                               (241, 590, 60, 12.98)]]
    assert chart._concurrencies(rows, "qps_c") == {
        (240,600): "50 / 11.1", (241,590): "50 / 13.9\n60 / 13.0"}


def test_reject_backlog_or_low_output_and_check_capacity():
    base = dict(wip_start=1, wip_1=4, wip_2=8, wip_end=11, growth_ratio=.01,
                ttft_part1_ms=1, ttft_part2_ms=2, ttft_part3_ms=3, output_ratio=.99)
    assert not p.passes(base)
    assert p.passes(dict(base, ttft_part3_ms=1))
    assert not p.passes(dict(base, growth_ratio=0, output_ratio=.97))
    assert 214 < p.capacity_bound("h200", 4, 4, 8) < 215
    assert 292 < p.capacity_bound("hpp2", 4, 4, 8) < 293


def test_grid_pairing_frontier_flags_and_rate_labels():
    trials = [dict(zip(p.KEY, (*layout, 50, seed)), trace_size=2000, trace_sha256=str(seed),
                   c_mean=seed/2,
                   arrivals=1500, completions=1500, growth=0, growth_ratio=0, output_ratio=1,
                   wip_start=10, wip_end=10, wip_1=10, wip_2=10,
                   ttft_part1_ms=10, ttft_part2_ms=10, ttft_part3_ms=10,
                   tps=3200, tokens=96000, tps_user=1000/layout[1], tpot_ms=layout[1])
              for layout in p.LAYOUTS for seed in p.SEEDS]
    views = p.scored_views(p.aggregate(trials, [50], p.SEEDS))
    assert all(r["c_mean"] == 22 for r in views[""])
    with pytest.raises(ValueError, match="concurrency"):
        p.aggregate([dict(trials[0], c_mean=-1)]+trials[1:], [50], p.SEEDS)
    assert [len(v) for v in views.values()] == [24, 6, 2]
    assert all(r["group_frontier"] for r in views["fixed_p4a4f8"])
    assert chart._concurrencies(views[""], "qps") == {(500,3200): "50"}
    assert all(r["p"] == 2 for r in views[""] if r["group_frontier"])
    with pytest.raises(ValueError, match="Incomplete"):
        p.aggregate(trials[1:], [50], p.SEEDS)
    trials[0]["trace_sha256"] = "mismatch"
    with pytest.raises(ValueError, match="Unequal"):
        p.aggregate(trials, [50], p.SEEDS)


def test_resume_refuses_torn_or_duplicate_records(tmp_path):
    row = json.dumps(dict(zip(p.KEY, ("h200", 4, 4, 8, 25, 42))))
    cache = tmp_path / "cache"
    cache.write_text(row)
    with pytest.raises(ValueError, match="Incomplete"):
        p.read_cache(cache)
    cache.write_text((row+"\n")*2)
    with pytest.raises(ValueError, match="Duplicate"):
        p.read_cache(cache)


def test_repeated_qps_are_not_inferred_from_frontier_order():
    samples = [dict(qps=q, tps=x, tps_user=y, group_frontier=visible)
               for q,x,y,visible in [(50,3100,249,True), (50,3110,243,True),
                                      (75,4220,220,True), (50,3000,218,False)]]
    assert chart._concurrencies(samples, "qps") == {(249,3100):"50", (243,3110):"50", (220,4220):"75"}
