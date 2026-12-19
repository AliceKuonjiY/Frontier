"""Unit tests for the opt-in Full-SRAM + Direct-M2N (zero endpoint) study stage and guards."""

from __future__ import annotations

import argparse
import importlib.util
import logging
from pathlib import Path
import sys

import pytest

from frontier.config import ReplicaConfig
from frontier.errors import FrontierMemoryOOMError
from frontier.scheduler.utils.memory_planner import MemoryPlanner
from frontier.scheduler.utils.sram_budget import load_sram_profile_contract
from frontier.types import ClusterType

REPO_ROOT = Path(__file__).resolve().parents[2]
RUNNER_PATH = REPO_ROOT / "examples" / "run_experiments" / "run_pdaf_experiments.py"
SCRIPT_PATH = (
    REPO_ROOT / "examples" / "architecture" / "pd-af-disagg" / "offline" / "qwen3_4b_pd_af.sh"
)
HPP2_LINEAR_CSV = (
    REPO_ROOT / "data" / "profiling" / "compute" / "hpp2" / "Qwen3-4B" / "linear_op_kernel_only.csv"
)

_SPEC = importlib.util.spec_from_file_location("run_pdaf_experiments_direct_m2n", RUNNER_PATH)
assert _SPEC and _SPEC.loader
runner = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = runner
_SPEC.loader.exec_module(runner)


def _flag_value(cmd: list[str], flag: str) -> str:
    return cmd[cmd.index(flag) + 1]


def _make_args(**overrides) -> argparse.Namespace:
    base = dict(
        profile="core",
        stage=[],
        name=[],
        suite=None,
        include_experimental=False,
        capacity_requests=None,
    )
    base.update(overrides)
    return argparse.Namespace(**base)


def test_direct_m2n_stage_is_strictly_opt_in_and_leaves_default_profiles_unchanged() -> None:
    for profile in ("smoke", "core", "full"):
        selected = runner.select_configs(_make_args(profile=profile))
        assert all(c.stage != "direct_m2n" for c in selected)
        for cfg in selected:
            assert cfg.hpp2_usable_memory_mb is None
            assert cfg.hpp2_planning_overhead_mb is None

    cal8 = runner.select_configs(_make_args(suite="calibration8"))
    assert all(c.stage != "direct_m2n" for c in cal8)

    direct = runner.select_configs(_make_args(stage=["direct_m2n"]))
    assert len(direct) == len(runner.DIRECT_M2N_SPECS) == 15
    assert {c.stage for c in direct} == {"direct_m2n"}


def test_direct_m2n_commands_strip_endpoint_overhead_and_preserve_s2_ablation() -> None:
    direct = {c.name: c for c in runner.select_configs(_make_args(stage=["direct_m2n"]))}

    # S3 zero-endpoint Direct-M2N arm (36 GB/s, 5 us/hop)
    s3 = direct["direct_m2n_288_lat5us"]
    cmd_s3 = runner.build_command(s3)
    assert _flag_value(cmd_s3, "--cluster_config_decode_ffn_replica_config_streamed_ffn_layers") == "0"
    assert _flag_value(cmd_s3, "--cluster_config_decode_ffn_replica_config_usable_memory_mb") == "192.0"
    assert _flag_value(cmd_s3, "--cluster_config_decode_ffn_replica_config_planning_overhead_mb") == "10.0"
    assert _flag_value(cmd_s3, "--analytical_m2_n_transfer_config_p2p_protocol") == "rdma"
    assert _flag_value(cmd_s3, "--analytical_m2_n_transfer_config_memory_bandwidth_gbps") == "288.0"
    assert _flag_value(cmd_s3, "--analytical_m2_n_transfer_config_network_latency_ms") == "0.005"
    assert "--random_forrest_execution_time_predictor_config_skip_cpu_overhead_modeling" in cmd_s3
    assert "--random_forrest_execution_time_predictor_config_cpu_overhead_kernel_only_input_file" not in cmd_s3

    # S2 ablation arm: full SRAM (no weight stream), keeps HostBounce PCIe activation bounce
    s2 = direct["direct_m2n_full_sram_keep_pcie_288"]
    cmd_s2 = runner.build_command(s2)
    assert _flag_value(cmd_s2, "--cluster_config_decode_ffn_replica_config_streamed_ffn_layers") == "0"
    assert _flag_value(cmd_s2, "--cluster_config_decode_ffn_replica_config_usable_memory_mb") == "192.0"
    assert _flag_value(cmd_s2, "--analytical_m2_n_transfer_config_p2p_protocol") == "host_bounce"
    assert "--no-random_forrest_execution_time_predictor_config_skip_cpu_overhead_modeling" in cmd_s2
    assert (
        _flag_value(
            cmd_s2,
            "--random_forrest_execution_time_predictor_config_cpu_overhead_kernel_only_input_file",
        )
        == "./data/profiling/cpu_overhead/hpp2_16rank/{MODEL}/cpu_overheads_kernel_only.csv"
    )

    # Default baseline p4d4_tp2 command does not emit relaxed SRAM overrides
    default_base = next(c for c in runner.build_all_configs() if c.name == "p4d4_tp2")
    cmd_base = runner.build_command(default_base)
    assert "--cluster_config_decode_ffn_replica_config_usable_memory_mb" not in cmd_base
    assert "--cluster_config_decode_ffn_replica_config_planning_overhead_mb" not in cmd_base
    assert _flag_value(cmd_base, "--cluster_config_decode_ffn_replica_config_streamed_ffn_layers") == "2"


def test_default_sram_guard_still_blocks_stream0_while_relaxed_192mib_override_succeeds(
    caplog: pytest.LogCaptureFixture,
) -> None:
    contract = load_sram_profile_contract(str(HPP2_LINEAR_CSV), tensor_parallel_size=16)
    assert contract is not None and contract.rejects_all_resident

    # Default 170 MiB / 10 MiB physical guard MUST still reject stream=0
    strict_cfg = ReplicaConfig(
        model_name="Qwen3-4B",
        device="hpp2",
        network_device="hpp2_16rank",
        moe_tensor_parallel_size=16,
        streamed_ffn_layers=0,
        memory_margin_fraction=0.0,
    )
    strict_planner = MemoryPlanner(
        strict_cfg,
        None,
        cluster_type=ClusterType.DECODE_FFN,
        sram_profile_contract=contract,
    )
    with pytest.raises(FrontierMemoryOOMError):
        strict_planner.validate_decode_ffn_activation_budget(strict_planner.get_memory_budget())

    # Relaxed architectural-ceiling override (192 MiB usable, 10 MiB overhead) succeeds with warning
    relaxed_cfg = ReplicaConfig(
        model_name="Qwen3-4B",
        device="hpp2",
        network_device="hpp2_16rank",
        moe_tensor_parallel_size=16,
        streamed_ffn_layers=0,
        usable_memory_mb=192.0,
        planning_overhead_mb=10.0,
        memory_margin_fraction=0.0,
    )
    relaxed_planner = MemoryPlanner(
        relaxed_cfg,
        None,
        cluster_type=ClusterType.DECODE_FFN,
        sram_profile_contract=contract,
    )
    with caplog.at_level(logging.WARNING):
        act = relaxed_planner.validate_decode_ffn_activation_budget(
            relaxed_planner.get_memory_budget()
        )
    assert act.fits_workspace and act.max_batch_tokens_from_sram >= 64
    assert any("SRAM_BUDGET_DIAGNOSTIC_OVERRIDE" in rec.message for rec in caplog.records)


def test_qwen3_4b_pd_af_script_exposes_direct_m2n_opt_in_guards() -> None:
    text = SCRIPT_PATH.read_text(encoding="utf-8")
    assert 'HPP2_M2N_PROTOCOL="${HPP2_M2N_PROTOCOL:-host_bounce}"' in text
    assert 'HPP2_M2N_LATENCY_MS="${HPP2_M2N_LATENCY_MS:-0.0}"' in text
    assert 'HPP2_SKIP_ENDPOINT_OVERHEAD="${HPP2_SKIP_ENDPOINT_OVERHEAD:-0}"' in text
    assert 'WEIGHT_STREAM_LAYERS="${WEIGHT_STREAM_LAYERS:-2}"' in text
    assert 'HPP2_USABLE_MEMORY_MB="${HPP2_USABLE_MEMORY_MB:-170}"' in text
    assert 'HPP2_PLANNING_OVERHEAD_MB="${HPP2_PLANNING_OVERHEAD_MB:-10}"' in text
    assert "DIRECT_M2N_ARCHITECTURAL_CEILING" in text
    assert '--analytical_m2_n_transfer_config_p2p_protocol "$HPP2_M2N_PROTOCOL"' in text
    assert '--analytical_m2_n_transfer_config_network_latency_ms "$HPP2_M2N_LATENCY_MS"' in text
