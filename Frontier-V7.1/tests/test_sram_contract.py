"""Per-die SRAM accounting and rejection of conflicting release inputs."""
import csv
import json
from dataclasses import replace

import pytest

from frontier.performance import residency as sram


@pytest.fixture
def uncached():
    sram.admission.cache_clear()
    yield
    sram.admission.cache_clear()


def test_bundled_files_and_per_die_working_set(monkeypatch, tmp_path, uncached):
    # An unrelated project may have a different model with the same filename.
    monkeypatch.chdir(tmp_path)
    stray = tmp_path / "data/config/models/Qwen3-4B.json"
    stray.parent.mkdir(parents=True)
    stray.write_text("{}", encoding="utf8")
    strict = sram.HPP2DeviceSKUConfig()
    mem, act = sram.admission()
    assert mem.nominal_memory_bytes == strict.get_nominal_memory_bytes() == 192 * sram.MIB
    assert mem.usable_memory_bytes == strict.get_usable_memory_bytes() == 170 * sram.MIB
    assert mem.resident_weight_bytes == 3 * 36 * 2560 * (9728 // 16)
    assert mem.planning_overhead_bytes == 0
    assert mem.available_memory_bytes < strict.get_planning_overhead_bytes() == 10 * sram.MIB
    assert act.tensor_breakdown_bytes_per_token == {
        "input_hidden": 5120, "output_hidden": 5120, "tp_allreduce_buffer": 5120,
        "gate_up_intermediate": 2432, "act_output": 1216,
    }
    assert act.max_batch_tokens_from_sram == mem.available_memory_bytes // 19008
    assert sram.sram_mib(16, 32) == (10 * sram.MIB + mem.resident_weight_bytes + 32 * 19008) / sram.MIB


@pytest.mark.parametrize("p,a", [(2, 6), (4, 4), (6, 2)])
@pytest.mark.parametrize("count,limit", [(1, 1), (33, 16), (64, 32), (128, 32)])
def test_slots_cover_all_a_replicas_and_stop_at_request_count(p, a, count, limit):
    result = sram.capacity("hpp2", p, a, 8, count, max_active=limit)
    slots = min(count, (a // 2) * limit)
    assert result["hpp2_activation_slots"] == slots
    assert result["hpp2_free_mib_per_die"] == 170 - (168099840 + slots * 19008) / sram.MIB


@pytest.mark.parametrize("attr,key,bad", [
    ("MODEL", "num_hidden_layers", 35),
    ("MODEL", "hidden_size", 4096),
    ("MODEL", "intermediate_size", 4864),
    ("MODEL", "quantization_config", {"quant_method": "bf16"}),
    ("MODEL", "dtype", "float16"),
    ("SKU", "scale_kib_per_reservation", 175),
    ("SKU", "ideal_planning_mib_per_die", 10),
    ("SKU", "physical_mib_per_die", 180),
])
def test_changed_model_or_device_rejected(monkeypatch, tmp_path, uncached, attr, key, bad):
    data = json.loads(getattr(sram, attr).read_bytes())
    data[key] = bad
    path = tmp_path / "inconsistent.json"
    path.write_text(json.dumps(data), encoding="utf8")
    monkeypatch.setattr(sram, attr, path)
    with pytest.raises(ValueError):
        sram.admission()


@pytest.mark.parametrize("key,bad", [
    ("sram_headroom_mb", "1.901"),
    ("rank_fp8_weight_mb", "160.3125"),  # decimal MB in CSV, binary MiB in allocator
    ("sram_fit_170mb", "False"),
    ("sram_fit_with_10mb_overhead", "True"),
    ("weight_streaming_required", "False"),
    ("profiling_precision_by_op", "{}"),
])
def test_conflicting_profile_metadata(monkeypatch, tmp_path, uncached, key, bad):
    with sram.SOL.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    row = next(r for r in rows if r["num_tensor_parallel_workers"] == "16")
    row[key] = bad
    path = tmp_path / "bad.csv"
    with path.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    monkeypatch.setattr(sram, "SOL", path)
    with pytest.raises(ValueError):
        sram.admission()


def test_no_host_fallback_when_sram_is_insufficient(monkeypatch):
    mem, act = sram.admission()
    monkeypatch.setattr(sram, "admission", lambda: (mem, replace(act, max_batch_tokens_from_sram=63)))
    with pytest.raises(ValueError, match="Streaming and PCIe fallback are disabled"):
        sram.capacity("hpp2", 4, 4, 8, 128)
    assert sram.capacity("h200", 4, 4, 8, 128)["hpp2_activation_slots"] == 0
