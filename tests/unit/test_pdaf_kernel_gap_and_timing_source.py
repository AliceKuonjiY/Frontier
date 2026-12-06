"""Unit tests for Issue #9: PD-AF kernel gap, HPP2 SOL timing bounds, and timing provenance."""

from __future__ import annotations

import os, stat, subprocess
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from frontier.config import (
    ClusterConfig, MetricsConfig, QuantizationManager,
    RandomForrestExecutionTimePredictorConfig, ReplicaConfig, SarathiSchedulerConfig, global_vars,
)
from frontier.config.model_config import BaseModelConfig
from frontier.config.precision_type import PrecisionType
from frontier.entities.execution_time import ExecutionTime
from frontier.entities.stage_execution_time import StageExecutionTime
from frontier.execution_time_predictor.kernel_gap import (
    KernelGapPricing, describe_kernel_gap_config, kernel_count_column, load_kernel_gap_ms,
)
from frontier.execution_time_predictor.prediction_model_registry import PredictionModelRegistry
from frontier.execution_time_predictor.random_forrest_execution_time_predictor import RandomForrestExecutionTimePredictor
from frontier.execution_time_predictor.shared_prediction_model_manager import ExecutionTimePredictionModelManager
from frontier.execution_time_predictor.sklearn_execution_time_predictor import SklearnExecutionTimePredictor
from frontier.execution_time_predictor.sklearn_moe_execution_time_predictor import SklearnMoEExecutionTimePredictor
from frontier.execution_time_predictor.timing_source import (
    build_system_metrics_timing_provenance, filter_compute_ops_for_cluster_role,
    infer_timing_sources_by_op, resolve_compute_target_column,
)
from frontier.training.base_trainer import BaseTrainer
from frontier.types import ClusterType, MeasurementType

REPO_ROOT = Path(__file__).resolve().parents[2]
HPP2_CSV = REPO_ROOT / "data/profiling/compute/hpp2/Qwen3-4B/linear_op_kernel_only.csv"
H200_CSV = REPO_ROOT / "data/profiling/compute/h200/Qwen3-4B/linear_op_kernel_only.csv"
SCRIPT_PATH = REPO_ROOT / "examples/architecture/pd-af-disagg/offline/qwen3_4b_pd_af.sh"


def _replica(*, attn_tp=8, moe_tp=16, gdn_layers=0, spec_decode=False, device="hpp2"):
    return SimpleNamespace(
        device=device, network_device="hpp2_16rank" if device == "hpp2" else "h200_dgx",
        model_name="Qwen3-4B", attn_tensor_parallel_size=attn_tp, moe_tensor_parallel_size=moe_tp,
        model_config=SimpleNamespace(get_num_gdn_layers=lambda: gdn_layers, get_name=lambda: "Qwen3-4B"),
        speculative_decoding_config=SimpleNamespace(enabled=spec_decode),
    )


def _write_gap_csv(path: Path, rows: list[tuple[int, str, float]]) -> str:
    pd.DataFrame([{"num_tensor_parallel_workers": tp, "execution_mode": m, "kernel_gap_us": us} for tp, m, us in rows]).to_csv(path, index=False)
    return str(path)


def test_pdaf_load_kernel_gap_cluster_tp_override_prefill_disabled_and_guards(tmp_path):
    csv_path = _write_gap_csv(tmp_path / "kernel_gap.csv", [(8, "eager", 3.0), (8, "cuda_graph", 1.0), (16, "eager", 2.0), (16, "cuda_graph", 0.5)])
    cfg, rep = SimpleNamespace(enable_dummy_mode=False, kernel_gap_us=None), _replica(attn_tp=8, moe_tp=16)

    assert load_kernel_gap_ms(cfg, csv_path, rep, sys_arch="pd-af-disaggregation", cluster_type=ClusterType.DECODE_FFN) == pytest.approx({"eager": 0.002, "cuda_graph": 0.0005})
    assert load_kernel_gap_ms(cfg, csv_path, rep, sys_arch="pd-af-disaggregation", cluster_type=ClusterType.DECODE_ATTN) == pytest.approx({"eager": 0.003, "cuda_graph": 0.001})
    assert load_kernel_gap_ms(cfg, csv_path, rep, sys_arch="pd-af-disaggregation", cluster_type=ClusterType.PREFILL) is None

    # P1-1 & P2-2: PD-AF PREFILL stays disabled even under global kernel_gap_us; disabled clusters emit active_execution_mode=None.
    override_cfg = SimpleNamespace(enable_dummy_mode=False, kernel_gap_us=1.5)
    assert load_kernel_gap_ms(override_cfg, str(tmp_path / "missing.csv"), rep, sys_arch="pd-af-disaggregation", cluster_type=ClusterType.PREFILL) is None
    prefill_desc = describe_kernel_gap_config(override_cfg, rep, sys_arch="pd-af-disaggregation", cluster_type=ClusterType.PREFILL)
    assert prefill_desc["enabled"] is False and prefill_desc["source"] == "disabled" and prefill_desc["active_execution_mode"] is None
    disabled_ffn = describe_kernel_gap_config(cfg, rep, sys_arch="pd-af-disaggregation", cluster_type=ClusterType.DECODE_FFN)
    assert disabled_ffn["enabled"] is False and disabled_ffn["active_execution_mode"] is None

    assert load_kernel_gap_ms(override_cfg, str(tmp_path / "missing.csv"), rep, sys_arch="pd-af-disaggregation", cluster_type=ClusterType.DECODE_FFN) == pytest.approx({"eager": 0.0015, "cuda_graph": 0.0015})
    zero_cfg = SimpleNamespace(enable_dummy_mode=False, kernel_gap_us=0.0)
    assert load_kernel_gap_ms(zero_cfg, str(tmp_path / "missing.csv"), rep, sys_arch="pd-af-disaggregation", cluster_type=ClusterType.DECODE_FFN) == pytest.approx({"eager": 0.0, "cuda_graph": 0.0})

    for bad in (-0.1, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="kernel_gap_us"):
            RandomForrestExecutionTimePredictorConfig(kernel_gap_us=bad)
    for guarded_rep, msg in ((_replica(gdn_layers=2), "GDN layers"), (_replica(spec_decode=True), "speculative decoding")):
        with pytest.raises(ValueError, match=msg):
            load_kernel_gap_ms(override_cfg, str(tmp_path / "missing.csv"), guarded_rep, sys_arch="pd-af-disaggregation", cluster_type=ClusterType.DECODE_FFN)


def test_pdaf_kernel_gap_mode_and_no_decode_ffn_norm_double_count(monkeypatch):
    class _Pricing(KernelGapPricing):
        _is_event_measurement_type = staticmethod(SklearnExecutionTimePredictor._is_event_measurement_type)
        _kernel_gap_ms = {"eager": 0.002, "cuda_graph": 0.0005}
        _active_measurement_type = MeasurementType.KERNEL_ONLY
        _step_measurement_type = MeasurementType.KERNEL_ONLY
        _runtime_cache = defaultdict(lambda: defaultdict(dict))

    pricing = _Pricing()
    monkeypatch.setattr(global_vars, "get_sys_arch", lambda: "pd-af-disaggregation")
    monkeypatch.setattr(global_vars, "get_use_cuda_graph", lambda: False)
    assert pricing._kernel_gap_execution_mode() == "eager"
    monkeypatch.setattr(global_vars, "get_use_cuda_graph", lambda: True)
    assert pricing._kernel_gap_execution_mode() == "cuda_graph"

    batch = SimpleNamespace(id=1, requests=[], total_num_tokens=8)
    norm_calls: list[int] = []
    dense_pred = SimpleNamespace(
        _enable_dummy_mode=False, _model_config=SimpleNamespace(supports_share_expert=lambda: False),
        _supports_operation=lambda _op: True,
        _get_mlp_layer_up_proj_execution_time=lambda _b: 0.1,
        _get_mlp_layer_down_proj_execution_time=lambda _b: 0.2,
        _get_mlp_layer_act_execution_time=lambda _b: 0.05,
        _get_mlp_norm_layer_act_execution_time=lambda _b: norm_calls.append(1) or 0.99,
    )
    assert SklearnExecutionTimePredictor.predict_mlp_layer_time(dense_pred, batch, 0, ClusterType.DECODE_FFN).mlp_norm_time == 0.0
    assert norm_calls == []
    assert SklearnExecutionTimePredictor.predict_mlp_layer_time(dense_pred, batch, 0, ClusterType.PREFILL).mlp_norm_time == 0.99
    assert len(norm_calls) == 1

    moe_norm_calls: list[int] = []
    moe_pred = SimpleNamespace(
        _enable_dummy_mode=False, _model_config=SimpleNamespace(post_attn_norm=True, supports_share_expert=lambda: False),
        _router_topk=2, _moe_ep_size=1, _moe_tp_size=1, _supports_operation=lambda _op: True,
        _admit_routed_ep_aggregate=lambda *_a, **_k: None, _get_moe_tokens_input=lambda *_a, **_k: 8,
        _get_grouped_gemm_time=lambda *_a, **_k: 0.1, _get_gating_linear_time=lambda _b: 0.01,
        _get_gating_routing_topk_time=lambda _b: 0.01, _get_moe_shuffling_time=lambda *_a, **_k: 0.01,
        _get_mlp_norm_layer_act_execution_time=lambda _b: moe_norm_calls.append(1) or 0.99,
    )
    assert SklearnMoEExecutionTimePredictor.predict_moe_layer_time(moe_pred, batch, 0, ClusterType.DECODE_FFN).mlp_norm_time == 0.0
    assert moe_norm_calls == []

    zero_args = dict.fromkeys(
        ("attention_rope_execution_time", "attention_kv_cache_save_execution_time", "attention_decode_execution_time",
         "attention_prefill_execution_time", "attention_layer_pre_proj_execution_time", "attention_layer_post_proj_execution_time",
         "attn_norm_time", "mlp_norm_time", "add_time", "pipeline_parallel_communication_time", "expert_parallel_communication_time",
         "moe_gating_time", "moe_shuffling_time", "schedule_time", "sampler_e2e_time", "prepare_inputs_e2e_time",
         "process_model_outputs_time", "ray_comm_time"), 0.0,
    )
    layer = ExecutionTime(
        num_layers_per_pipeline_stage=1, tensor_parallel_communication_time=0.01, is_moe=False,
        mlp_layer_up_proj_execution_time=0.1, mlp_layer_down_proj_execution_time=0.1,
        mlp_layer_act_execution_time=0.05, moe_tensor_parallel_allreduce_time=0.01, **zero_args,
    )
    layer.add_kernel_gap(0.001, 0.0, {"mlp_up_proj": 1.0, "mlp_act": 1.0, "mlp_down_proj": 1.0})
    assert layer.kernel_gap_time == pytest.approx(0.004)
    stage = StageExecutionTime([layer.as_single_layer(global_layer_id=i, attention_family_id="dense_attention", attention_variant_id="full") for i in range(36)])
    assert stage.has_kernel_gap and stage.kernel_gap_time == pytest.approx(0.144)


def test_sol_timing_bound_target_resolution_cache_and_standalone_trainer():
    hpp2_df, h200_df = pd.read_csv(HPP2_CSV), pd.read_csv(H200_CSV)

    assert resolve_compute_target_column(hpp2_df, "mlp_up_proj", "default") == "time_stats.mlp_up_proj.median"
    assert resolve_compute_target_column(hpp2_df, "mlp_up_proj", "roofline") == "roofline.mlp_up_proj.rank_fp16_roofline_ms"
    assert resolve_compute_target_column(hpp2_df, "mlp_up_proj", "serial") == "roofline.mlp_up_proj.rank_fp16_serial_ms"
    assert resolve_compute_target_column(hpp2_df, "mlp_act", "serial") == "roofline.mlp_act.rank_dm_ms"
    assert kernel_count_column("roofline.mlp_up_proj.rank_fp16_serial_ms") == "time_stats.mlp_up_proj.kernel_count"

    # P2-3: pure-DM table works consistently for both roofline and serial.
    dm_df = pd.DataFrame({"num_tokens": [8], "time_stats.mlp_act.median": [1e-4], "roofline.mlp_act.rank_dm_ms": [1e-4]})
    assert resolve_compute_target_column(dm_df, "mlp_act", "roofline") == "roofline.mlp_act.rank_dm_ms"
    assert resolve_compute_target_column(dm_df, "mlp_act", "serial") == "roofline.mlp_act.rank_dm_ms"

    row8 = hpp2_df.query("num_tensor_parallel_workers == 16 and num_tokens == 8").iloc[0]
    roof = row8["roofline.mlp_up_proj.rank_fp16_roofline_ms"] + row8["roofline.mlp_down_proj.rank_fp16_roofline_ms"] + row8["roofline.mlp_act.rank_dm_ms"]
    serial = row8["roofline.mlp_up_proj.rank_fp16_serial_ms"] + row8["roofline.mlp_down_proj.rank_fp16_serial_ms"] + row8["roofline.mlp_act.rank_dm_ms"]
    assert serial / roof == pytest.approx(1.5103, rel=1e-3)

    for bound in ("serial", "roofline"):
        with pytest.raises(ValueError, match=f"sol_timing_bound={bound!r}"):
            resolve_compute_target_column(h200_df, "mlp_up_proj", bound, file_path=str(H200_CSV))

    reg = PredictionModelRegistry()
    hashes = {reg._get_model_hash("mlp_up_proj", hpp2_df.head(2), RandomForrestExecutionTimePredictorConfig(sol_timing_bound=b), "FP8", MeasurementType.KERNEL_ONLY) for b in ("default", "roofline", "serial")}
    assert len(hashes) == 3

    # P1-2: Standalone BaseTrainer fails fast on non-default sol_timing_bound to prevent cache poisoning.
    with pytest.raises(ValueError, match="Standalone BaseTrainer only supports sol_timing_bound='default'"):
        BaseTrainer._get_hash_relevant_config(SimpleNamespace(), RandomForrestExecutionTimePredictorConfig(sol_timing_bound="serial"))


def test_standalone_predictor_serial_bound_on_partial_hpp2_csv(tmp_path, monkeypatch):
    """P1-3: Standalone predictor (model_manager=None) with sol_timing_bound='serial' on HPP2 partial CSV."""
    monkeypatch.setattr(global_vars, "get_sys_arch", lambda: "pd-af-disaggregation")
    QuantizationManager.reset()
    try:
        replica_cfg = ReplicaConfig(
            model_name="Qwen3-4B", device="hpp2", network_device="hpp2_16rank", cluster_prefix="decode_ffn",
            num_pipeline_stages=1, attn_tensor_parallel_size=1, moe_tensor_parallel_size=16,
            moe_expert_parallel_size=1, total_expert_num=1, router_topk=1,
            streamed_ffn_layers=2, usable_memory_mb=170.0, planning_overhead_mb=10.0, memory_margin_fraction=0.0,
        )
        pred_cfg = RandomForrestExecutionTimePredictorConfig(
            sol_timing_bound="serial", kernel_gap_us=1.0, k_fold_cv_splits=2,
            num_estimators=[10], max_depth=[4], min_samples_split=[2], skip_cpu_overhead_modeling=True,
        )
        metrics_cfg = MetricsConfig(cache_dir=str(tmp_path / "cache"), output_dir=str(tmp_path / "out"), write_metrics=False)
        pred = RandomForrestExecutionTimePredictor(
            predictor_config=pred_cfg, replica_config=replica_cfg, replica_scheduler_config=SarathiSchedulerConfig(),
            metrics_config=metrics_cfg, cluster_type=ClusterType.DECODE_FFN, model_manager=None,
        )
        row8 = pd.read_csv(HPP2_CSV).query("num_tensor_parallel_workers == 16 and num_tokens == 8").iloc[0]
        assert set(pred._models_kernel_only) >= {"mlp_up_proj", "mlp_down_proj", "mlp_act"}
        assert pred._models_kernel_only["mlp_up_proj"]._frontier_exact_lookup[(8.0,)] == pytest.approx(row8["roofline.mlp_up_proj.rank_fp16_serial_ms"])
        assert pred._models_kernel_only["mlp_act"]._frontier_exact_lookup[(8.0,)] == pytest.approx(row8["roofline.mlp_act.rank_dm_ms"])
        assert pred._models_kernel_only["mlp_up_proj"]._frontier_kernel_count_model._frontier_exact_lookup[(8.0,)] == 1.0
        rows = {r["operation"]: r for r in QuantizationManager().get_operation_precision_metadata()}
        assert rows["mlp_up_proj"]["timing_source"] == "estimated_sol_serial" and rows["mlp_act"]["timing_source"] == "estimated_sol"
    finally:
        QuantizationManager.reset()


def test_cluster_role_overrides_and_model_manager_isolation_and_reset(tmp_path):
    cc = ClusterConfig(
        prefill_cluster_num_replicas=1, decode_attn_cluster_num_replicas=1, decode_ffn_cluster_num_replicas=1,
        decode_attn_af_pipeline_num_micro_batch=1, decode_ffn_af_pipeline_num_micro_batch=1,
        decode_attn_execution_time_predictor_config_kernel_gap_us=0.5,
        decode_ffn_execution_time_predictor_config_kernel_gap_us=2.0,
        decode_ffn_execution_time_predictor_config_sol_timing_bound="serial",
    )
    cfgs = cc.get_cluster_configs_for_disaggregation()
    assert cfgs[ClusterType.PREFILL].execution_time_predictor_config.kernel_gap_us is None
    assert cfgs[ClusterType.DECODE_ATTN].execution_time_predictor_config.kernel_gap_us == 0.5
    assert cfgs[ClusterType.DECODE_FFN].execution_time_predictor_config.kernel_gap_us == 2.0
    assert cfgs[ClusterType.DECODE_FFN].execution_time_predictor_config.sol_timing_bound == "serial"

    mgr = ExecutionTimePredictionModelManager.__new__(ExecutionTimePredictionModelManager)
    mgr._trained_models_kernel_only, mgr._trained_models_kernel_only_by_contract, mgr._cpu_overhead_models = {"add": SimpleNamespace(owner="ffn")}, {}, {}
    mgr._is_ffn_typed_model_for_cluster = lambda *_a: False
    mgr._resolve_cluster_model_contract = lambda *_a: None
    mgr._get_family_model = lambda _f, name, requested_identity=None: mgr._trained_models_kernel_only.get(name)
    attn_add, ffn_add = SimpleNamespace(owner="attn"), SimpleNamespace(owner="ffn-gap")
    mgr._cluster_scoped_models = {("kernel_only", ClusterType.DECODE_ATTN, "add"): attn_add, ("kernel_only", ClusterType.DECODE_FFN, "add"): ffn_add}
    assert mgr._models_view_for_family("kernel_only", ClusterType.DECODE_ATTN)["add"] is attn_add
    assert mgr._models_view_for_family("kernel_only", ClusterType.DECODE_FFN)["add"] is ffn_add

    # P1-4: Consecutive ExecutionTimePredictionModelManager runs in one process do not leak timing sources.
    QuantizationManager.reset()
    try:
        qm, model_cfg = QuantizationManager(), BaseModelConfig.create_from_name("Qwen3-4B")
        qm.configure_from_model_config(model_cfg)
        sig = model_cfg.get_quant_signature()
        dummy_cfg = SimpleNamespace(replica_config=_replica(device="h200"), execution_time_predictor_config=RandomForrestExecutionTimePredictorConfig(enable_dummy_mode=True))
        mcfg = MetricsConfig(cache_dir=str(tmp_path / "c1"), output_dir=str(tmp_path / "o1"), write_metrics=False)
        ExecutionTimePredictionModelManager({ClusterType.DECODE_FFN: dummy_cfg}, mcfg)
        qm.register_profiling_metadata(["mlp_up_proj"], PrecisionType.BF16, sig, sig, "hpp2.csv", timing_source_by_op={"mlp_up_proj": "estimated_sol_serial"}, cluster_type=ClusterType.DECODE_FFN)
        assert "DECODE_FFN" in qm.get_cluster_operation_timing_sources()
        ExecutionTimePredictionModelManager({ClusterType.MONOLITHIC: dummy_cfg}, mcfg)
        assert qm.get_cluster_operation_timing_sources() == {}
    finally:
        QuantizationManager.reset()


def test_timing_source_provenance_across_pdaf_clusters_and_dummy_mode():
    hpp2_df, h200_df = pd.read_csv(HPP2_CSV), pd.read_csv(H200_CSV)
    assert infer_timing_sources_by_op(h200_df, ["attn_pre_proj", "post_attention_layernorm"]) == {"attn_pre_proj": "measured", "post_attention_layernorm": "measured"}
    assert infer_timing_sources_by_op(hpp2_df, ["mlp_up_proj", "mlp_down_proj", "mlp_act"], sol_timing_bound="default") == {"mlp_up_proj": "estimated_sol", "mlp_down_proj": "estimated_sol", "mlp_act": "estimated_sol"}
    assert infer_timing_sources_by_op(hpp2_df, ["mlp_up_proj", "mlp_down_proj", "mlp_act"], sol_timing_bound="serial") == {"mlp_up_proj": "estimated_sol_serial", "mlp_down_proj": "estimated_sol_serial", "mlp_act": "estimated_sol"}
    assert filter_compute_ops_for_cluster_role(["attn_pre_proj", "post_attention_layernorm", "mlp_up_proj"], ClusterType.DECODE_FFN, sys_arch="pd-af-disaggregation") == ["mlp_up_proj"]
    assert filter_compute_ops_for_cluster_role(["attn_pre_proj", "post_attention_layernorm", "mlp_up_proj"], ClusterType.DECODE_ATTN, sys_arch="pd-af-disaggregation") == ["attn_pre_proj", "post_attention_layernorm"]

    QuantizationManager.reset()
    try:
        qm, model_cfg = QuantizationManager(), BaseModelConfig.create_from_name("Qwen3-4B")
        qm.configure_from_model_config(model_cfg)
        sig = model_cfg.get_quant_signature()
        qm.register_profiling_metadata(["attn_pre_proj", "post_attention_layernorm", "mlp_up_proj"], PrecisionType.BF16, sig, sig, "h200.csv", timing_source_by_op={"attn_pre_proj": "measured", "post_attention_layernorm": "measured", "mlp_up_proj": "measured"}, cluster_type=ClusterType.PREFILL)
        qm.ensure_configured_from_model_config(model_cfg)
        qm.register_profiling_metadata(["attn_pre_proj", "post_attention_layernorm"], PrecisionType.BF16, sig, sig, "h200_ko.csv", timing_source_by_op={"attn_pre_proj": "measured", "post_attention_layernorm": "measured"}, cluster_type=ClusterType.DECODE_ATTN)
        qm.register_profiling_metadata(["mlp_up_proj", "mlp_act"], PrecisionType.BF16, sig, sig, "hpp2_ko.csv", timing_source_by_op={"mlp_up_proj": "estimated_sol_serial", "mlp_act": "estimated_sol"}, cluster_type=ClusterType.DECODE_FFN)
        rows = {r["operation"]: r for r in qm.get_operation_precision_metadata()}
        assert rows["post_attention_layernorm"]["timing_source"] == "measured" and rows["post_attention_layernorm"]["timing_source_by_cluster"] == "DECODE_ATTN=measured;PREFILL=measured"
        assert rows["mlp_up_proj"]["timing_source"] == "estimated_sol_serial" and rows["mlp_up_proj"]["timing_source_by_cluster"] == "DECODE_FFN=estimated_sol_serial;PREFILL=measured"

        cluster_cfgs = {
            ClusterType.PREFILL: SimpleNamespace(replica_config=_replica(attn_tp=8, moe_tp=8, device="h200"), execution_time_predictor_config=RandomForrestExecutionTimePredictorConfig()),
            ClusterType.DECODE_FFN: SimpleNamespace(replica_config=_replica(attn_tp=8, moe_tp=16, device="hpp2"), execution_time_predictor_config=RandomForrestExecutionTimePredictorConfig(sol_timing_bound="serial", kernel_gap_us=1.0)),
        }
        prov = build_system_metrics_timing_provenance(cluster_cfgs, qm, sys_arch="pd-af-disaggregation")
        assert prov["timing_source_summary"]["contains_estimated_sol"] is True
        assert prov["timing_source_summary"]["by_cluster"]["DECODE_FFN"]["kernel_gap"]["enabled"] is True
        assert prov["operator_timing_sources"]["mlp_up_proj"]["timing_source"] == "estimated_sol_serial"

        qm.configure_from_model_config(model_cfg)
        qm.register_dummy_mode_timing_sources(["mlp_up_proj"], cluster_type=ClusterType.DECODE_FFN)
        assert {r["operation"]: r for r in qm.get_operation_precision_metadata()}["mlp_up_proj"]["timing_source"] == "dummy"
    finally:
        QuantizationManager.reset()


def test_qwen3_4b_pd_af_script_sol_bound_and_kernel_gap_flags(tmp_path):
    stub = tmp_path / "stub_python.sh"
    stub.write_text("#!/bin/sh\nprintf '%s\\n' \"$@\"\n", encoding="utf-8")
    stub.chmod(stub.stat().st_mode | stat.S_IEXEC)

    def _run(extra_env: dict[str, str]):
        return subprocess.run(["bash", str(SCRIPT_PATH)], capture_output=True, text=True, check=False, env={**os.environ, "PYTHON_BIN": str(stub), "OUT_DIR": str(tmp_path / "out"), **extra_env})

    res_default = _run({})
    assert res_default.returncode == 0, res_default.stderr
    assert "--cluster_config_decode_ffn_execution_time_predictor_config_sol_timing_bound" not in res_default.stdout
    assert "--cluster_config_decode_ffn_execution_time_predictor_config_kernel_gap_us" not in res_default.stdout

    res_override = _run({"HPP2_SOL_TIMING_BOUND": "serial", "HPP2_KERNEL_GAP_US": "1.5"})
    assert res_override.returncode == 0, res_override.stderr
    lines = res_override.stdout.splitlines()
    assert lines[lines.index("--cluster_config_decode_ffn_execution_time_predictor_config_sol_timing_bound") + 1] == "serial"
    assert lines[lines.index("--cluster_config_decode_ffn_execution_time_predictor_config_kernel_gap_us") + 1] == "1.5"
    assert _run({"HPP2_SOL_TIMING_BOUND": "bogus"}).returncode == 2
    assert _run({"HPP2_KERNEL_GAP_US": "-1"}).returncode == 2
