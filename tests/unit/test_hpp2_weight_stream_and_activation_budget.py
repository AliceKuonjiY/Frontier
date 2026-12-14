"""Focused unit tests for Issue #12: physical FFN activation/workspace budget,
HPP2 weight-stream contention & DMA overlap, double-buffer SRAM feasibility,
HostBounce non-double-counting, and 4-perspective memory utilization.
"""

from __future__ import annotations

from collections import deque
import json, logging, math, os, subprocess, sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from frontier.config import (
    MetricsConfig, OrcaSchedulerConfig, RandomForrestExecutionTimePredictorConfig,
    ReplicaConfig, SimulationConfig, SyntheticRequestGeneratorConfig, global_vars,
)
from frontier.config.device_sku_config import BINARY_MIB_BYTES
from frontier.entities import Batch, Request
from frontier.entities.replica import Replica
from frontier.errors import FrontierMemoryOOMError
from frontier.metrics.metrics_store import MetricsStore
from frontier.scheduler.cluster_scheduler.round_robin_cluster_scheduler import (
    RoundRobinClusterScheduler,
)
from frontier.scheduler.replica_scheduler.orca_replica_scheduler import OrcaReplicaScheduler
from frontier.scheduler.replica_stage_scheduler.stage_execution_context import StageExecutionContext
from frontier.scheduler.utils.memory_planner import MemoryPlanner
from frontier.scheduler.utils.sram_budget import estimate_ffn_activation_budget
from frontier.scheduler.utils.weight_stream_model import (
    adjust_decode_ffn_prepare_inputs_ms, adjust_predictor_decode_ffn_prepare_inputs,
    detect_baked_weight_stream_info, evaluate_step_dma_timing, resolve_weight_stream_profile,
)
from frontier.types import ClusterType, MeasurementType
from frontier.utils.param_counter import ParamCounter

REPO_ROOT = Path(__file__).resolve().parents[2]
QWEN_SCRIPT = REPO_ROOT / "examples/architecture/pd-af-disagg/offline/qwen3_4b_pd_af.sh"
CPU_DIR = REPO_ROOT / "data/profiling/cpu_overhead/hpp2_16rank/Qwen3-4B"


def _ffn(streamed: int = 2, **kw) -> ReplicaConfig:
    return ReplicaConfig(**(dict(
        model_name="Qwen3-4B", cluster_prefix="decode_ffn", device="hpp2",
        network_device="hpp2_16rank", moe_tensor_parallel_size=16,
        streamed_ffn_layers=streamed, memory_margin_fraction=0.0,
    ) | kw))


def test_physical_ffn_activation_budget_overrides_and_sub_token_oom() -> None:
    planner_s2 = MemoryPlanner(_ffn(2), None, ClusterType.DECODE_FFN)
    act = planner_s2.get_decode_ffn_activation_budget(planner_s2.get_memory_budget())
    assert act.source == "analytical_ffn_formula" and act.activation_bytes_per_token == 19_008
    assert act.max_batch_tokens_from_sram == 228 and planner_s2.get_max_batch_size() == 228
    assert MemoryPlanner(_ffn(3), None, ClusterType.DECODE_FFN).get_max_batch_size() == 474

    assert estimate_ffn_activation_budget(_ffn(0, moe_tensor_parallel_size=1), 10 * BINARY_MIB_BYTES).tensor_breakdown_bytes_per_token["tp_allreduce_buffer"] == 0
    moe_cfg = ReplicaConfig(model_name="step-moe-noquant", cluster_prefix="decode_ffn", device="h200", network_device="h200_dgx", moe_tensor_parallel_size=2, moe_expert_parallel_size=4, memory_margin_fraction=0.0)
    assert estimate_ffn_activation_budget(moe_cfg, 64 * BINARY_MIB_BYTES).tensor_breakdown_bytes_per_token["ep_dispatch_buffer"] > 0

    # Shared-expert activations on DECODE_FFN shard by moe_tensor_parallel_size, never attn_tensor_parallel_size.
    moe_tp8_a1 = ReplicaConfig(
        model_name="step-moe-noquant", cluster_prefix="decode_ffn", device="h200", network_device="h200_dgx",
        attn_tensor_parallel_size=1, moe_tensor_parallel_size=8, moe_expert_parallel_size=4, memory_margin_fraction=0.0,
    )
    moe_tp8_a4 = ReplicaConfig(
        model_name="step-moe-noquant", cluster_prefix="decode_ffn", device="h200", network_device="h200_dgx",
        attn_tensor_parallel_size=4, moe_tensor_parallel_size=8, moe_expert_parallel_size=4, memory_margin_fraction=0.0,
    )
    moe_tp2_a8 = ReplicaConfig(
        model_name="step-moe-noquant", cluster_prefix="decode_ffn", device="h200", network_device="h200_dgx",
        attn_tensor_parallel_size=8, moe_tensor_parallel_size=2, moe_expert_parallel_size=4, memory_margin_fraction=0.0,
    )
    b_a1 = estimate_ffn_activation_budget(moe_tp8_a1, 64 * BINARY_MIB_BYTES)
    b_a4 = estimate_ffn_activation_budget(moe_tp8_a4, 64 * BINARY_MIB_BYTES)
    b_tp2 = estimate_ffn_activation_budget(moe_tp2_a8, 64 * BINARY_MIB_BYTES)
    assert b_a1.tensor_breakdown_bytes_per_token["shared_expert_intermediate"] == 3 * math.ceil(5120 / 8) * 2
    assert b_a4.tensor_breakdown_bytes_per_token["shared_expert_intermediate"] == b_a1.tensor_breakdown_bytes_per_token["shared_expert_intermediate"]
    assert b_a4.activation_bytes_per_token == b_a1.activation_bytes_per_token
    assert b_tp2.tensor_breakdown_bytes_per_token["shared_expert_intermediate"] == 3 * math.ceil(5120 / 2) * 2

    ov = MemoryPlanner(_ffn(2, ffn_activation_bytes_per_token=32_768, ffn_workspace_bytes=BINARY_MIB_BYTES), None, ClusterType.DECODE_FFN)
    assert ov.get_max_batch_size() == (4_341_760 - BINARY_MIB_BYTES) // 32_768

    for kw, msg in (
        ({"ffn_workspace_bytes": 5 * BINARY_MIB_BYTES}, "workspace"),
        ({"ffn_activation_bytes_per_token": 5 * BINARY_MIB_BYTES}, "even 1 token"),
        ({"ffn_workspace_bytes": 4_341_760 - 1_000}, "even 1 token"),
    ):
        with pytest.raises(FrontierMemoryOOMError, match=msg) as oom:
            MemoryPlanner(_ffn(2, **kw), None, ClusterType.DECODE_FFN).get_max_batch_size()
        assert oom.value.reason == "insufficient_activation_budget"


@pytest.mark.parametrize("overrides", [
    {"ffn_activation_bytes_per_token": 0}, {"ffn_workspace_bytes": -1},
    {"weight_stream_bandwidth_mode": "bad"}, {"weight_stream_overlap_mode": "bad"},
    {"weight_stream_aggregate_bandwidth_gbps": -1.0}, {"weight_stream_per_card_bandwidth_gbps": 0.0},
])
def test_invalid_configs_fail_fast(overrides: dict) -> None:
    with pytest.raises(ValueError):
        _ffn(2, **overrides)


def test_weight_stream_contention_overlap_and_edge_cases(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg_s2 = _ffn(2)
    p_rank = resolve_weight_stream_profile(cfg_s2)
    assert p_rank.effective_per_rank_bandwidth_gbps == pytest.approx(144.0)
    assert p_rank.unoverlapped_dma_ms_per_layer == pytest.approx(0.2594133333, rel=1e-9)

    p_agg = resolve_weight_stream_profile(_ffn(2, weight_stream_bandwidth_mode="aggregate_limited"))
    assert p_agg.bandwidth_bottleneck == "host_aggregate" and p_agg.effective_per_rank_bandwidth_gbps == pytest.approx(64.0)

    p_card = resolve_weight_stream_profile(_ffn(2, weight_stream_bandwidth_mode="aggregate_limited", weight_stream_aggregate_bandwidth_gbps=1600.0))
    assert p_card.bandwidth_bottleneck == "per_card_pcie" and p_card.effective_per_rank_bandwidth_gbps == pytest.approx(72.0)

    # Single active rank on HPP2 is not halved by dies_per_card=2
    p_1rank = resolve_weight_stream_profile(_ffn(2, moe_tensor_parallel_size=1, weight_stream_bandwidth_mode="aggregate_limited"))
    assert p_1rank.active_ranks_on_host == 1 and p_1rank.effective_per_rank_bandwidth_gbps == pytest.approx(144.0)

    # Overlap monotonicity, single/double-buffer bounds, and non-finite window guard
    p_none, p_pre, p_dbl = (resolve_weight_stream_profile(_ffn(3, weight_stream_overlap_mode=m)) for m in ("none", "prefetch", "double_buffer"))
    for w in (0.0005, 0.01, 0.2):
        assert evaluate_step_dma_timing(p_none, w)[0] >= evaluate_step_dma_timing(p_pre, w)[0] >= evaluate_step_dma_timing(p_dbl, w)[0] >= 0.0
    assert evaluate_step_dma_timing(p_pre, 1.0)[1] == pytest.approx(p_pre.unoverlapped_dma_ms_per_layer)
    assert evaluate_step_dma_timing(p_dbl, 1.0)[0] == pytest.approx(0.0)
    p_full_dbl = resolve_weight_stream_profile(_ffn(36, weight_stream_overlap_mode="double_buffer"))
    for bad_w in (float("inf"), float("-inf"), float("nan")):
        res = evaluate_step_dma_timing(p_full_dbl, bad_w)
        assert all(math.isfinite(x) for x in res) and res[0] == pytest.approx(p_full_dbl.unoverlapped_dma_ms_per_step)

    # LUT model_name filtering + repo-root fallback from outside REPO_ROOT
    lut = tmp_path / "lut.csv"
    lut.write_text("model_name,num_workers,num_layers,time_stats.weight_stream.median\nOtherModel,16,2,9.999\nQwen3-4B,16,2,0.5188266667\n", encoding="utf-8")
    assert detect_baked_weight_stream_info(str(CPU_DIR / "cpu_overheads_kernel_only_stream2.csv"), 16, cfg_s2, lut_path=str(lut))[2] == pytest.approx(0.5188266667 / 36.0)
    monkeypatch.chdir(tmp_path)
    assert detect_baked_weight_stream_info(str(CPU_DIR / "cpu_overheads_kernel_only_stream2.csv"), 16, cfg_s2)[2] == pytest.approx(0.5188266667 / 36.0)


def test_double_buffer_sram_and_hostbounce_non_double_counting() -> None:
    layer_bytes = 3 * 2560 * 9728 // 16
    s2_dbl = _ffn(2, weight_stream_overlap_mode="double_buffer")
    c2 = ParamCounter(s2_dbl, ClusterType.DECODE_FFN)
    assert c2.get_ffn_streaming_buffer_count() == 2 and c2.get_ffn_streaming_buffer_bytes_per_device() == 2 * layer_bytes
    assert c2.get_streamed_ffn_weight_bytes_per_device() == 2 * layer_bytes
    with pytest.raises(FrontierMemoryOOMError, match="staging_buffers=2"):
        MemoryPlanner(s2_dbl, None, ClusterType.DECODE_FFN).get_max_batch_size()
    assert MemoryPlanner(_ffn(3, weight_stream_overlap_mode="double_buffer"), None, ClusterType.DECODE_FFN).get_max_batch_size() == 228

    baked_base = detect_baked_weight_stream_info(str(CPU_DIR / "cpu_overheads_kernel_only.csv"), 16, _ffn(2))
    baked_s2 = detect_baked_weight_stream_info(str(CPU_DIR / "cpu_overheads_kernel_only_stream2.csv"), 16, _ffn(2))
    hostbounce_b8, raw_s2_b8 = 0.002275555556, 0.0166874074088
    assert adjust_decode_ffn_prepare_inputs_ms(raw_prepare_inputs_ms=raw_s2_b8, profile=resolve_weight_stream_profile(_ffn(2)), baked_info=baked_s2, layer_exec_window_ms=0.0005) == raw_s2_b8
    expected_agg = hostbounce_b8 + (0.5188266666667 * (144.0 / 64.0) / 36.0)
    prof_agg = resolve_weight_stream_profile(_ffn(2, weight_stream_bandwidth_mode="aggregate_limited"))
    for raw_val, baked in ((raw_s2_b8, baked_s2), (hostbounce_b8, baked_base)):
        assert adjust_decode_ffn_prepare_inputs_ms(raw_prepare_inputs_ms=raw_val, profile=prof_agg, baked_info=baked, layer_exec_window_ms=0.0005) == pytest.approx(expected_agg, rel=1e-7)


def test_metrics_store_scheduler_log_cli_and_shell_contract(tmp_path: Path) -> None:
    global_vars.reset_global_vars()
    try:
        bad = subprocess.run(["bash", str(QWEN_SCRIPT)], cwd=REPO_ROOT, capture_output=True, text=True, timeout=30,
                             env={**os.environ, "OUT_DIR": str(tmp_path / "fail"), "WEIGHT_STREAM_LAYERS": "2", "WEIGHT_STREAM_OVERLAP_MODE": "double_buffer"})
        assert bad.returncode != 0 and "WEIGHT_STREAM_LAYERS=3" in bad.stderr

        cap_path, fake_py = tmp_path / "cap.argv", tmp_path / "py.sh"
        fake_py.write_bytes(b"#!/bin/bash\nprintf '%s\\n' \"$@\" > \"$CAPTURE_PATH\"\n")
        fake_py.chmod(0o755)
        ok = subprocess.run(["bash", str(QWEN_SCRIPT)], cwd=REPO_ROOT, capture_output=True, text=True, timeout=30, env={
            **os.environ, "CAPTURE_PATH": str(cap_path), "PYTHON_BIN": str(fake_py), "OUT_DIR": str(tmp_path / "ok"),
            "WEIGHT_STREAM_LAYERS": "3", "WEIGHT_STREAM_BANDWIDTH_MODE": "aggregate_limited",
            "WEIGHT_STREAM_OVERLAP_MODE": "double_buffer", "WEIGHT_STREAM_AGGREGATE_BW_GBPS": "1024",
            "FFN_ACTIVATION_BYTES_PER_TOKEN": "20480", "FFN_WORKSPACE_BYTES": "262144",
        })
        assert ok.returncode == 0, ok.stderr
        with patch.object(sys, "argv", ["frontier.main", *cap_path.read_text().splitlines()[2:]]):
            sim_cfg = SimulationConfig.create_from_cli_args()

        sim_cfg.metrics_config = MetricsConfig(output_dir=str(tmp_path / "m"), store_plots=False, store_utilization_metrics=False, store_operation_metrics=False, store_frontier_stage_batch_ledger=False)
        store = MetricsStore(sim_cfg, sim_cfg.get_clusters())
        store._decode_ffn_layer_exec_window_ms_sum, store._decode_ffn_layer_exec_count = 0.005 * 36, 36
        store._write_system_metrics()
        ffn = json.loads((Path(store._config.output_dir) / "system_metrics.json").read_text())["model_weight_memory"]["DECODE_FFN"]
        assert set(ffn["utilization_percent"]) == {"resident_of_nominal", "resident_plus_buffer_of_nominal", "reserved_with_overhead_of_nominal", "resident_of_usable", "resident_plus_buffer_of_usable", "reserved_with_overhead_of_usable"}
        assert ffn["weight_residency"]["staging_buffer_count"] == 2 and ffn["activation_budget"]["activation_bytes_per_token"] == 20_480
        assert ffn["weight_stream_model"]["applied"] is True and ffn["weight_stream_model"]["modeled_hidden_dma_ms_per_step"] == pytest.approx(35 * 0.005)

        clusters = sim_cfg.get_clusters()
        clusters[ClusterType.DECODE_FFN].execution_time_predictor_config.skip_cpu_overhead_modeling = True
        store2 = MetricsStore(sim_cfg, clusters)
        store2._write_system_metrics()
        ws_skip = json.loads((Path(store2._config.output_dir) / "system_metrics.json").read_text())["model_weight_memory"]["DECODE_FFN"]["weight_stream_model"]
        assert ws_skip["applied"] is True and ws_skip["modeled_exposed_dma_ms_per_step"] > 0.0

        clusters_dummy = sim_cfg.get_clusters()
        clusters_dummy[ClusterType.DECODE_FFN].execution_time_predictor_config.enable_dummy_mode = True
        store3 = MetricsStore(sim_cfg, clusters_dummy)
        store3._write_system_metrics()
        ws_dummy = json.loads((Path(store3._config.output_dir) / "system_metrics.json").read_text())["model_weight_memory"]["DECODE_FFN"]["weight_stream_model"]
        assert ws_dummy["applied"] is False and ws_dummy["modeled_exposed_dma_ms_per_step"] == 0.0

        msgs: list[str] = []
        handler = logging.Handler()
        handler.emit = lambda r: msgs.append(r.getMessage())  # type: ignore[method-assign]
        log = logging.getLogger("frontier.scheduler.replica_scheduler.base_replica_scheduler")
        log.addHandler(handler)
        try:
            gen_cfg = SyntheticRequestGeneratorConfig(num_requests=1)
            OrcaReplicaScheduler(
                replica_config=_ffn(3, weight_stream_overlap_mode="double_buffer"), replica_scheduler_config=OrcaSchedulerConfig(),
                request_generator_config=gen_cfg, replica=Replica(_ffn(3, weight_stream_overlap_mode="double_buffer"), gen_cfg, ClusterType.DECODE_FFN),
                predictor=SimpleNamespace(_config=RandomForrestExecutionTimePredictorConfig(enable_dummy_mode=True)),
                cluster_scheduler=SimpleNamespace(get_stage_execution_context=lambda rid, sid: StageExecutionContext(replica_id=rid, stage_id=sid, ep_size=1)),
                cluster_type=ClusterType.DECODE_FFN,
            )
        finally:
            log.removeHandler(handler)
        cap = [m for m in msgs if "[ACTIVATION_MEMORY_CAPACITY]" in m]
        assert len(cap) == 1 and "activation_bytes_per_token=19008B" in cap[0] and "max_batch_tokens_from_sram=228" in cap[0]
    finally:
        global_vars.reset_global_vars()


def test_weight_stream_dma_decoupled_from_skip_cpu_overhead_modeling() -> None:
    """Direct CLI default (skip_cpu_overhead_modeling=True) must still price weight-stream DMA."""
    baked_csv = str(CPU_DIR / "cpu_overheads_kernel_only_stream2.csv")
    for cfg in (
        _ffn(2),
        _ffn(2, weight_stream_bandwidth_mode="aggregate_limited"),
        _ffn(3, weight_stream_bandwidth_mode="aggregate_limited", weight_stream_overlap_mode="double_buffer"),
    ):
        pred = SimpleNamespace(
            _config=RandomForrestExecutionTimePredictorConfig(
                skip_cpu_overhead_modeling=True, enable_dummy_mode=False
            ),
            _cluster_config=SimpleNamespace(decode_ffn_cluster_num_replicas=1),
            _step_measurement_type=MeasurementType.KERNEL_ONLY,
            _cpu_overhead_input_file_kernel_only=baked_csv,
        )
        expected = evaluate_step_dma_timing(resolve_weight_stream_profile(cfg), 0.005)[2]
        actual = adjust_predictor_decode_ffn_prepare_inputs(
            pred,
            cluster_replica_config=cfg,
            raw_prepare_inputs_ms=0.0,
            layer_exec_window_ms=0.005,
            include_stage_owned=True,
        )
        assert expected > 0.0 and actual == pytest.approx(expected, rel=1e-9)

    dummy_pred = SimpleNamespace(
        _config=RandomForrestExecutionTimePredictorConfig(
            skip_cpu_overhead_modeling=True, enable_dummy_mode=True
        ),
        _cluster_config=SimpleNamespace(decode_ffn_cluster_num_replicas=1),
    )
    assert adjust_predictor_decode_ffn_prepare_inputs(
        dummy_pred,
        cluster_replica_config=_ffn(2, weight_stream_bandwidth_mode="aggregate_limited"),
        raw_prepare_inputs_ms=0.0,
        layer_exec_window_ms=0.005,
        include_stage_owned=True,
    ) == 0.0


def test_decode_ffn_runtime_enqueue_enforces_peak_activation_budget() -> None:
    """Runtime DECODE_FFN enqueue enforces peak per-token SRAM bounds (228 ok, 229 OOM)."""
    global_vars.reset_global_vars()
    try:
        def _make_sched(cfg: ReplicaConfig) -> OrcaReplicaScheduler:
            gen_cfg = SyntheticRequestGeneratorConfig(num_requests=1)
            return OrcaReplicaScheduler(
                replica_config=cfg,
                replica_scheduler_config=OrcaSchedulerConfig(),
                request_generator_config=gen_cfg,
                replica=Replica(cfg, gen_cfg, ClusterType.DECODE_FFN),
                predictor=SimpleNamespace(_config=RandomForrestExecutionTimePredictorConfig(enable_dummy_mode=True)),
                cluster_scheduler=SimpleNamespace(
                    get_stage_execution_context=lambda rid, sid: StageExecutionContext(replica_id=rid, stage_id=sid, ep_size=1)
                ),
                cluster_type=ClusterType.DECODE_FFN,
            )

        def _make_cs(replica_scheduler: OrcaReplicaScheduler) -> RoundRobinClusterScheduler:
            cs = object.__new__(RoundRobinClusterScheduler)
            cs._cluster_type = ClusterType.DECODE_FFN
            cs._cluster = SimpleNamespace(replicas={0: object()})
            cs._batch_group_creation_counter = 0
            cs._raw_batch_waiting_for_m2n_back = {}
            stage_ctx = StageExecutionContext(replica_id=0, stage_id=0, ep_size=1)
            cs.get_full_stage_replica_scheduler = lambda rid: replica_scheduler
            cs.get_stage_execution_context = lambda rid, sid: stage_ctx
            cs._aggregate_decode_ffn_afd_metadata = lambda raw_batches: (None, False)
            return cs

        def _ready_group(n_tokens: int) -> deque:
            reqs = [Request(arrived_at=0.0, num_prefill_tokens=0, num_decode_tokens=2) for _ in range(n_tokens)]
            batch = Batch(replica_id=0, requests=reqs, num_tokens=[1] * n_tokens, is_moe=False)
            batch.afd_stage_idx = 0
            transfer = SimpleNamespace(
                layer_id=0, afd_stage_idx=0, target_ffn_replica_id=0, activation_size_bytes=n_tokens * 5120
            )
            return deque([[(batch, transfer)]])

        log = logging.getLogger(__name__)
        sched = _make_sched(_ffn(2))
        assert sched._activation_memory_capacity_bytes == 4_341_760
        assert sched._activation_bytes_per_token == 19_008
        cs = _make_cs(sched)

        # 229 tokens: M2N payload (1,172,480 B) fits, but peak FFN activation (4,352,832 B) exceeds 4,341,760 B.
        rg_229 = _ready_group(229)
        with pytest.raises(FrontierMemoryOOMError) as oom:
            cs._schedule_dense_ffn_from_m2n_group(rg_229, log)
        assert oom.value.reason == "insufficient_activation_budget"
        assert oom.value.details["incoming_activation_bytes"] == 229 * 19_008
        assert sched._activation_bytes_allocated == 0 and sched._m2n_immediate_batch_queue == [] and len(rg_229) == 1

        # 228 tokens: peak FFN activation (4,333,824 B) fits and releases cleanly back to 0.
        rg_228 = _ready_group(228)
        assert cs._schedule_dense_ffn_from_m2n_group(rg_228, log) == [(0, None)]
        assert sched._activation_bytes_allocated == 228 * 19_008
        assert sched._m2n_immediate_batch_queue[0].activation_bytes == 228 * 19_008
        assert sched.memory_usage_percent == pytest.approx((228 * 19_008 * 100.0) / 4_341_760)
        sched.release_activation_memory_bytes(sched._m2n_immediate_batch_queue.pop().activation_bytes)
        assert sched._activation_bytes_allocated == 0

        # Concurrent queued batches: 100 + 129 -> OOM (first batch untouched), 100 + 128 -> admitted.
        assert cs._schedule_dense_ffn_from_m2n_group(_ready_group(100), log) == [(0, None)]
        rg_129 = _ready_group(129)
        with pytest.raises(FrontierMemoryOOMError) as multi_oom:
            cs._schedule_dense_ffn_from_m2n_group(rg_129, log)
        assert multi_oom.value.reason == "insufficient_activation_budget"
        assert sched._activation_bytes_allocated == 100 * 19_008 and len(sched._m2n_immediate_batch_queue) == 1 and len(rg_129) == 1
        assert cs._schedule_dense_ffn_from_m2n_group(_ready_group(128), log) == [(0, None)]
        assert sched._activation_bytes_allocated == 228 * 19_008 and len(sched._m2n_immediate_batch_queue) == 2

        # Measured overrides (32,768 B/tok + 1 MiB workspace -> 100 tok max) enforced on direct enqueue.
        sched_ov = _make_sched(_ffn(2, ffn_activation_bytes_per_token=32_768, ffn_workspace_bytes=BINARY_MIB_BYTES))
        assert sched_ov._activation_memory_capacity_bytes == 4_341_760 - BINARY_MIB_BYTES
        assert sched_ov._activation_bytes_per_token == 32_768
        b_101 = SimpleNamespace(total_num_tokens=101, activation_bytes=101 * 5120)
        with pytest.raises(FrontierMemoryOOMError) as ov_oom:
            sched_ov.add_batch_to_m2n_queue(b_101)
        assert ov_oom.value.reason == "insufficient_activation_budget"
        assert sched_ov._activation_bytes_allocated == 0 and sched_ov._m2n_immediate_batch_queue == [] and b_101.activation_bytes == 101 * 5120
        b_100 = SimpleNamespace(total_num_tokens=100, activation_bytes=100 * 5120)
        sched_ov.add_batch_to_m2n_queue(b_100)
        assert b_100.activation_bytes == 100 * 32_768 and sched_ov._activation_bytes_allocated == 100 * 32_768

        # EP pre-routing source-token enforcement in atomic queue commit.
        sched_ep = _make_sched(_ffn(2))
        ep_stub = SimpleNamespace(moe_pre_routing_effective_total_tokens=229, total_num_tokens=50, activation_bytes=50 * 5120)
        with pytest.raises(FrontierMemoryOOMError) as ep_oom:
            RoundRobinClusterScheduler._commit_decode_ffn_m2n_queue_operations(SimpleNamespace(), [(sched_ep, ep_stub)])
        assert ep_oom.value.reason == "insufficient_activation_budget" and ep_oom.value.details["incoming_activation_bytes"] == 229 * 19_008
        assert sched_ep._activation_bytes_allocated == 0 and ep_stub.activation_bytes == 50 * 5120
    finally:
        global_vars.reset_global_vars()
