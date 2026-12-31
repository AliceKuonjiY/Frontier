"""Read-only AF16 geometry checks, including layouts rejected by the simulator."""
import json
from pathlib import Path
import subprocess
import sys

import pytest

from experiments.heterogeneous import model_check
from frontier.performance import residency

RUN = Path(__file__).resolve().parents[1] / "run.py"


def test_model_check_cli_from_unrelated_directory(tmp_path):
    out = subprocess.run(
        [sys.executable, "-B", "-S", "-X", "utf8", str(RUN), "model-check"],
        cwd=tmp_path, capture_output=True, encoding="utf8", check=True, timeout=30,
    )
    data = json.loads(out.stdout)
    assert not list(tmp_path.iterdir())
    assert data["selected"]["split"] == [4, 4, 8]
    assert data["feasible_splits"] == [[2, 6, 8], [4, 4, 8], [6, 2, 8]]
    assert data["assumptions"]["planning_mib_per_die"] == 0
    assert data["assumptions"]["usable_mib_per_die"] == 170
    assert "尚未校准" in data["scope"]
    assert data["example_p7_a4_f5"]["weight_lower_bound_mib_per_die"]["Qwen2.5-3B"] == 232.2


@pytest.mark.parametrize("name,weight,kv,one_way,roundtrip", [
    ("Qwen3-4B", 160.3125, 72, 5120, 368640),
    ("Qwen2.5-3B", 145.125, 18, 4096, 294912),
])
def test_ffn_and_bf16_traffic(name, weight, kv, one_way, roundtrip):
    row = model_check.report((4, 4, 8))["models"][name]
    assert row["tp16_weight_mib_per_die"] == weight
    assert row["kv_mib_per_request"] == kv
    assert row["kv_mib_per_tp_rank"] == kv / 2
    assert row["af_bytes_per_hop_per_token"] == one_way
    assert row["af_roundtrip_bytes_per_decode_token"] == roundtrip


@pytest.mark.parametrize("split,slots", [((2, 6, 8), 96), ((4, 4, 8), 64), ((6, 2, 8), 32)])
def test_buffers_cover_all_a_replicas(split, slots):
    placement = model_check.report(split)["selected"]
    assert placement["feasible"] and placement["activation_slots"] == slots
    actual = residency.capacity("hpp2", *split, 128)
    assert placement["sram"]["Qwen3-4B"]["used_mib_per_die"] == actual["hpp2_sram_mib_per_die"]
    candidate = placement["sram"]["Qwen2.5-3B"]
    assert candidate["buffers_mib_per_die"] == slots * 16416 / 1024**2
    assert candidate["free_mib_per_die"] == 170 - 145.125 - slots * 16416 / 1024**2


def test_infeasible_split_reports_lower_bound_only(capsys):
    model_check.main(["--split", "7", "4", "5"])
    selected = json.loads(capsys.readouterr().out)["selected"]
    assert not selected["feasible"] and "sram" not in selected
    assert selected["weight_lower_bound_mib_per_die"] == {"Qwen3-4B": 256.5, "Qwen2.5-3B": 232.2}
    reasons = " ".join(selected["reasons"])
    assert "TP2" in reasons and "10 个 die" in reasons and "SRAM" in reasons


@pytest.mark.parametrize("split", [("4", "4", "7"), ("0", "8", "8"), ("-2", "10", "8")])
def test_bad_card_counts(split):
    with pytest.raises(SystemExit) as exc:
        model_check.main(["--split", *split])
    assert exc.value.code == 2
