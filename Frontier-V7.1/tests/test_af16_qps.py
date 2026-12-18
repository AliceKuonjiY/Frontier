"""Checks for paired finite Poisson traces and AF16 width accounting."""
import json
import math
from statistics import mean, median

import pytest

from experiments.heterogeneous import study
from experiments.qps import sweep as qps
from frontier.performance.hpp2_sol import SOLConfig


def test_common_random_numbers_no_clipping():
    times = qps.unit_arrivals(42, 128)
    assert times == qps.unit_arrivals(42, 128) != qps.unit_arrivals(43, 128)
    assert times[0] == 0
    assert times[1] == pytest.approx(-math.log(1 - 0.6394267984578837))
    gaps = [b - a for a, b in zip(times, times[1:])]
    assert min(gaps) > 0 and max(gaps) > 3
    low, high = (qps.arrivals(times, r) for r in (200, 250))
    for i, ((t, p, d), (u, x, y)) in enumerate(zip(low, high)):
        assert t * 200 == pytest.approx(u * 250)
        assert p == d == x == y == i % 2


@pytest.mark.parametrize("kwargs", [
    {"count": 1}, {"count": 129}, {"seeds": [-1]}, {"seeds": []}, {"seeds": [7, 7]},
    {"rates": [200, 200]}, {"rates": []}, {"rates": [0]}, {"rates": [-1]},
    {"rates": [True]}, {"sensitivity_rates": [-4]},
])
def test_invalid_design_never_creates_outputs(tmp_path, kwargs):
    folder = tmp_path / "invalid"
    with pytest.raises(ValueError):
        qps.sweep(folder, **kwargs)
    assert not folder.exists()


def test_actual_width_and_integrated_device_work():
    inputs = qps.arrivals(qps.unit_arrivals(42, 128), 200)
    row, widths, jobs = qps._run("hpp2_ideal", qps.DEFAULT_SOL, 42, 200, inputs)
    assert len(widths) == 32
    assert sum(b["decode_tokens"] for b in widths) == 128 * 64
    assert all(b["ffn_layer_calls"] == b["da_steps"] * 36 for b in widths)
    band = [b for b in widths if 17 <= b["width"] <= 24]
    assert sum(b["da_steps"] for b in band) / row["da_batch_steps"] == row["fraction_steps_17_24"]
    assert sum(b["decode_tokens"] for b in band) / (128 * 64) == row["fraction_tokens_17_24"]
    assert 0 < row["fraction_steps_17_24"] < 1
    assert row["tps"] == pytest.approx(128 * 64 * 1000 / max(j["end_ms"] for j in jobs))
    assert row["drain_ms"] == pytest.approx(max(j["end_ms"] for j in jobs) - inputs[-1][0])
    assert row["tps_card"] * 16 == pytest.approx(row["tps"])
    assert row["tps_user"] == pytest.approx(1000 / mean((j["last_ms"] - j["first_ms"]) / 63 for j in jobs))
    assert row["ttft_ms"] == pytest.approx(mean(j["first_ms"] - j["arrival_ms"] for j in jobs))
    assert row["e2e_ms"] == pytest.approx(mean(j["end_ms"] - j["arrival_ms"] for j in jobs))
    assert row["hpp2_activation_slots"] == 64
    assert row["hpp2_fp8_weights_mib_per_die"] == 160.3125
    assert row["weight_stream_ms"] == row["pcie_activation_ms"] == 0


def test_paired_sweep_can_be_audited(tmp_path):
    folder = tmp_path / "paired"
    qps.sweep(folder, rates=[150, 200], seeds=[42, 43], count=4,
              sol=SOLConfig(compute_efficiency=.75))
    record = json.loads((folder / "manifest.json").read_bytes())
    rows = study.load_csv(folder / "rounds.csv")
    traces = study.load_csv(folder / "arrivals.csv")
    jobs = study.load_csv(folder / "requests.csv")
    assert len(rows) == record["runs"] == (3+7)*2
    assert len(jobs) == 4*len(rows)
    assert record["scenarios"]["hpp2_custom"]["compute_efficiency"] == .75
    assert record["baseline_sol"] == record["scenarios"]["hpp2_ideal"] and "sol" not in record
    assert record["reference_audit"]["operators"] == 180
    assert record["sensitivity_qps"] == [200]
    assert all(study.digest(folder / name) == digest for name, digest in record["outputs"].items())
    assert len(traces) == 2 * 2 * 4
    keys = ("qps", "seed", "seq", "arrival_ms", "p", "d")
    observed = {tuple(r[k] for k in keys) for r in traces}
    assert all(tuple(j[k] for k in keys) in observed for j in jobs)
    for row in rows:
        assert (row["f_tp"], row["f_replicas"]) == (("2", "4") if row["group"] == "h200" else ("16", "1"))
        if row["scenario"] in qps.SENSITIVITY:
            assert row["qps"] == "200"
    summary = study.load_csv(folder / "summary.csv")
    assert len(summary) == 10
    for cell in summary:
        seed_values = [float(r["tps"]) for r in rows
                       if (r["scenario"], r["qps"]) == (cell["scenario"], cell["qps"])]
        assert len(seed_values) == 2
        assert float(cell["tps"]) == median(seed_values)
        assert float(cell["tps_min"]) == min(seed_values)
        assert float(cell["tps_max"]) == max(seed_values)
    assert study.load_csv(folder / "group_frontier.csv") == [r for r in summary if r["group_frontier"] == "True"]
    with pytest.raises(FileExistsError):
        qps.sweep(folder, rates=[200], seeds=[0], count=8)


def test_nondominance_is_per_scenario_with_tied_coordinates():
    rows = []
    for scenario, rate, tps, user in [
        ("x", 50, 100, 50), ("x", 100, 100, 51), ("x", 200, 100, 51), ("y", 200, 5, 7),
    ]:
        rows.append(dict(scenario=scenario, qps=rate, tps=tps, tps_user=user, tps_card=tps/16,
                         ttft_ms=1, tpot_ms=2, e2e_ms=3, duration_ms=5, drain_ms=4, realized_qps=rate,
                         mean_width=1, fraction_steps_17_24=0, fraction_tokens_17_24=0,
                         attention_ms=1, ffn_device_ms=1, wire_ms=1, df_queue_ms=0))
    assert [r["group_frontier"] for r in qps.summarize(rows)] == [False, True, True, True]
