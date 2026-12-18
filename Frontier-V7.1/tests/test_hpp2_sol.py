"""Analytical HPP2 timing and reproduction of the repository's SOL assumptions."""
import csv
import json
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from frontier.performance.hpp2_sol import DEFAULT_SOL, SOLConfig, audit_profile, device_cost


PROFILE = (Path(__file__).resolve().parents[1]
           / "data/profiling/compute/hpp2/Qwen3-4B/linear_op_kernel_only.csv")


def test_complete_audit_and_device_api_against_both_original_targets():
    stats = audit_profile(PROFILE)
    assert json.loads(json.dumps(stats, allow_nan=False)) == stats
    assert (stats["rows"], stats["operators"]) == (60, 180)
    assert stats["max_relative_error"] < 1e-9
    assert stats["max_serial_relative_error"] < 1e-9
    with PROFILE.open(encoding="utf-8-sig", newline="") as src:
        for row in csv.DictReader(src):
            n = int(row["num_tokens"])
            tp = int(row["num_tensor_parallel_workers"])
            for overlap, mode in ((1, "roofline"), (0, "serial")):
                result = device_cost(n, tp, SOLConfig(overlap=overlap))
                # Independent sum published in the original per-layer profile.
                target = float(row[f"roofline.resident_mlp.rank_fp16_{mode}_floor_ms"])
                assert result["compute_ms"] == pytest.approx(36 * target, rel=1e-9)


@pytest.mark.parametrize("n", range(1, 65))
def test_tp16_integer_widths_and_accounting(n):
    cost = device_cost(n)
    assert all(v > 0 for v in cost.values())
    assert cost["compute_ms"] == cost["up_ms"] + cost["act_ms"] + cost["down_ms"]
    assert cost["reduce_ms"] == pytest.approx(36 * 9600 * n / 266e6)
    assert cost["ffn_device_ms"] == cost["compute_ms"] + cost["reduce_ms"]
    if n > 1:
        assert cost["ffn_device_ms"] > device_cost(n - 1)["ffn_device_ms"]
    if n >= 5:
        # Both TP16 projections are compute-bound here. The unprofiled
        # widths must have identical per-token cost, including 17..24.
        assert cost["ffn_device_ms"] / n == pytest.approx(
            device_cost(16)["ffn_device_ms"] / 16, rel=1e-12
        )


@pytest.mark.parametrize("n, expected_us", [
    (1, 4.850465793), (4, 8.788070067), (5, 10.932474438),
    (16, 34.983918201), (17, 37.170413088), (20, 43.729897751),
    (24, 52.475877301), (25, 54.662372189), (32, 69.967836401),
])
def test_known_device_costs_without_profile(monkeypatch, n, expected_us):
    monkeypatch.setattr(Path, "open", lambda *args, **kwargs: pytest.fail("runtime profile read"))
    assert device_cost(n)["ffn_device_ms"] * 1000 == pytest.approx(expected_us, abs=1e-9)


def test_timing_assumptions_are_independent():
    nominal = device_cost(16)
    serial = device_cost(16, sol=SOLConfig(overlap=0))
    half = device_cost(16, sol=SOLConfig(overlap=0.5))
    slower = device_cost(16, sol=SOLConfig(compute_efficiency=0.5))
    assert serial["compute_ms"] == pytest.approx(0.017902241379, rel=1e-9)
    assert half["compute_ms"] == pytest.approx((nominal["compute_ms"] + serial["compute_ms"]) / 2)
    assert slower["up_ms"] == pytest.approx(2 * nominal["up_ms"])
    assert slower["act_ms"] == serial["act_ms"] == half["act_ms"] == nominal["act_ms"]
    assert slower["reduce_ms"] == serial["reduce_ms"] == half["reduce_ms"] == nominal["reduce_ms"]
    # At one token all three operators are limited by SRAM access.
    one = device_cost(1)
    slower_memory = device_cost(1, sol=SOLConfig(memory_efficiency=0.5))
    assert slower_memory["compute_ms"] == pytest.approx(2 * one["compute_ms"])
    assert slower_memory["reduce_ms"] == one["reduce_ms"]
    assert device_cost(32, tp=1)["reduce_ms"] == 0
    with pytest.raises(FrozenInstanceError):
        DEFAULT_SOL.overlap = 0


@pytest.mark.parametrize("name", ["memory_efficiency", "compute_efficiency", "overlap"])
@pytest.mark.parametrize("bad", [True, None, "1", -0.001, 1.001, float("inf"), float("nan")])
def test_invalid_coefficients(name, bad):
    with pytest.raises(ValueError, match=name):
        SOLConfig(**{name: bad})


@pytest.mark.parametrize("name", ["memory_efficiency", "compute_efficiency"])
def test_zero_efficiency(name):
    with pytest.raises(ValueError, match=name):
        SOLConfig(**{name: 0})


@pytest.mark.parametrize("kwargs", [
    {"n": 0}, {"n": -1}, {"n": True}, {"n": 16.0},
    {"n": 17, "tp": 3}, {"n": 17, "tp": False}, {"n": 17, "tp": 16.0},
    {"n": 17, "sol": None}, {"n": 17, "sol": SOLConfig(memory_efficiency=5e-324)},
])
def test_reject_unusable_device_inputs(kwargs):
    with pytest.raises(ValueError):
        device_cost(**kwargs)


@pytest.mark.parametrize("field", [
    "missing", "duplicate", "wrong_tp", "n_expanded_embd", "mlp_act_median_source",
    "roofline.mlp_down_proj.rank_dm_write_bytes", "roofline.mlp_up_proj.rank_flops",
    "time_stats.mlp_up_proj.median", "roofline.mlp_up_proj.rank_fp16_serial_ms",
    "roofline.mlp_act.rank_dm_ms", "profiling_precision_by_op",
    "roofline.mlp_up_proj.rank_dm_read_ms", "roofline.resident_mlp.rank_fp16_serial_floor_ms",
])
def test_reject_incomplete_or_inconsistent_profile(tmp_path, field):
    with PROFILE.open(encoding="utf-8-sig", newline="") as src:
        reader = csv.DictReader(src)
        rows = list(reader)
    if field == "missing":
        rows.pop()
    elif field == "duplicate":
        rows[-1] = rows[0]
    elif field == "wrong_tp":
        contract = json.loads(rows[0]["typed_operator_contracts"])
        contract["mlp_up_proj"]["selected_tensor_parallel_size"] = 8
        rows[0]["typed_operator_contracts"] = json.dumps(contract)
    else:
        rows[0][field] = "0"
    path = tmp_path / "mutated.csv"
    with path.open("w", encoding="utf-8", newline="") as dst:
        writer = csv.DictWriter(dst, fieldnames=reader.fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError):
        audit_profile(path)
