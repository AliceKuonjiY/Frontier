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
from frontier.entities.batch import AFDStageMetadata
from frontier.entities.execution_time import ExecutionTime
from frontier.entities.stage_execution_time import StageExecutionTime
from frontier.entities.time_components import CommunicationOperatorTimes
from frontier.execution_time_predictor import prediction_family_trainers as pft_mod
from frontier.execution_time_predictor.kernel_gap import (
    KernelGapPricing, describe_kernel_gap_config, kernel_count_column, load_kernel_gap_ms,
    resolve_pdaf_cuda_graph_capture_state,
)
from frontier.execution_time_predictor.moe_dataset_training import MoeDatasetTraining, _validate_moe_columns
from frontier.execution_time_predictor.prediction_family_trainers import PredictionFamilyTrainers
from frontier.execution_time_predictor.prediction_model_registry import PredictionModelRegistry
from frontier.execution_time_predictor.random_forrest_execution_time_predictor import RandomForrestExecutionTimePredictor
from frontier.execution_time_predictor.shared_prediction_model_manager import ExecutionTimePredictionModelManager
from frontier.execution_time_predictor.sklearn_execution_time_predictor import SklearnExecutionTimePredictor
from frontier.execution_time_predictor.sklearn_moe_execution_time_predictor import SklearnMoEExecutionTimePredictor
from frontier.execution_time_predictor.timing_source import (
    build_system_metrics_timing_provenance, extract_present_compute_ops, filter_compute_ops_for_cluster_role,
    infer_operator_timing_source, infer_timing_sources_by_op, resolve_compute_target_column,
)
from frontier.training.base_trainer import BaseTrainer
from frontier.types import ClusterType, MeasurementType

REPO_ROOT = Path(__file__).resolve().parents[2]
HPP2_CSV = REPO_ROOT / "data/profiling/compute/hpp2/Qwen3-4B/linear_op_kernel_only.csv"
H200_CSV = REPO_ROOT / "data/profiling/compute/h200/Qwen3-4B/linear_op_kernel_only.csv"
H200_ATTN_CSV = REPO_ROOT / "data/profiling/compute/h200/Qwen3-4B/attention.csv"
H200_ATTN_KO_CSV = REPO_ROOT / "data/profiling/compute/h200/Qwen3-4B/attention_kernel_only.csv"
MOE_TINY_KO_CSV = REPO_ROOT / "data/profiling/compute/h200/Qwen3-30B-A3B-tiny/moe_kernel_only.csv"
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


def _make_moe_execution_time(*, add_time: float = 0.05, add_ffn_residual_time: float = 0.0) -> ExecutionTime:
    zero_args = dict.fromkeys(
        ("attention_rope_execution_time", "attention_kv_cache_save_execution_time", "attention_decode_execution_time",
         "attention_prefill_execution_time", "attention_layer_pre_proj_execution_time", "attention_layer_post_proj_execution_time",
         "attn_norm_time", "mlp_norm_time", "tensor_parallel_communication_time", "pipeline_parallel_communication_time",
         "moe_shuffling_time", "schedule_time", "sampler_e2e_time", "prepare_inputs_e2e_time",
         "process_model_outputs_time", "ray_comm_time"), 0.0,
    )
    return ExecutionTime(
        num_layers_per_pipeline_stage=1,
        is_moe=True,
        add_time=add_time,
        add_ffn_residual_time=add_ffn_residual_time,
        expert_parallel_communication_time=0.5,
        communication_operator_times=CommunicationOperatorTimes(
            {"expert_parallel_alltoall_dispatch": 0.2, "expert_parallel_alltoall_combine": 0.3}
        ),
        moe_gating_time=0.1,
        moe_gating_linear_time=0.1,
        moe_grouped_gemm_time=0.5,
        **zero_args,
    )


def test_non_fused_moe_residual_add_remaps_kernel_gap_without_error(monkeypatch):
    """P0 fix: non-fused-residual MoE remaps 'add' onto concrete EP residual phase op(s)."""
    # Without remapping, a raw 'add' count crashes MoE add_kernel_gap().
    raw_layer = _make_moe_execution_time()
    with pytest.raises(ValueError, match=r"No EP phase of a MoE layer runs operators \['add'\]"):
        raw_layer.add_kernel_gap(0.002, 0.0, {"moe_gating_linear": 2.0, "moe_grouped_gemm": 3.0, "add": 1.0})

    class _Pricing(KernelGapPricing):
        _is_event_measurement_type = staticmethod(SklearnExecutionTimePredictor._is_event_measurement_type)
        _measurement_family_name = staticmethod(SklearnExecutionTimePredictor._measurement_family_name)
        _kernel_gap_ms = {"eager": 0.002, "cuda_graph": 0.0005}
        _active_measurement_type = MeasurementType.KERNEL_ONLY
        _step_measurement_type = MeasurementType.KERNEL_ONLY
        _runtime_cache = defaultdict(lambda: defaultdict(dict))

    monkeypatch.setattr(global_vars, "get_sys_arch", lambda: "pd-af-disaggregation")
    monkeypatch.setattr(global_vars, "get_use_cuda_graph", lambda: False)
    pricing = _Pricing()

    def _run_with_remap(
        target_ops: tuple[str, ...],
        *,
        scale: float = 1.0,
        cluster_type: ClusterType = ClusterType.DECODE_FFN,
    ) -> ExecutionTime:
        def _predict(_batch, _stage, _cluster):
            pricing._kernel_count_scopes[-1].operators["moe_gating_linear"] = 2.0
            pricing._kernel_count_scopes[-1].operators["moe_grouped_gemm"] = 3.0
            pricing._kernel_count_scopes[-1].operators["add"] = 1.0
            pricing._remap_recorded_kernel_count("add", target_ops, scale=scale)
            return _make_moe_execution_time()

        return pricing._predict_layer_with_kernel_gap(_predict, None, 0, cluster_type)

    # DECODE_FFN MoE: residual add runs once in post_combine (1 kernel).
    ffn_layer = _run_with_remap(("add_ffn_residual",))
    assert ffn_layer.moe_phase_kernel_gap_time("pre_dispatch") == pytest.approx(3.0 * 0.002)
    assert ffn_layer.moe_phase_kernel_gap_time("routed_compute") == pytest.approx(4.0 * 0.002)
    assert ffn_layer.moe_phase_kernel_gap_time("post_combine") == pytest.approx(1.0 * 0.002)
    assert ffn_layer.kernel_gap_time == pytest.approx(8.0 * 0.002)

    # Co-location/PDD MoE STANDARD: 0.5 each across pre_dispatch and post_combine (total 1.0 add kernel).
    coloc_layer = _run_with_remap(("add_attn_residual", "add_ffn_residual"), scale=0.5)
    assert coloc_layer.moe_phase_kernel_gap_time("pre_dispatch") == pytest.approx(3.5 * 0.002)
    assert coloc_layer.moe_phase_kernel_gap_time("post_combine") == pytest.approx(0.5 * 0.002)
    assert coloc_layer.kernel_gap_time == pytest.approx(8.0 * 0.002)

    # Disaggregated PREFILL / unified PDD DECODE MoE: two residual adds (1.0 each).
    for cluster_role in (ClusterType.DECODE, ClusterType.PREFILL):
        full_moe_layer = _run_with_remap(
            ("add_attn_residual", "add_ffn_residual"), scale=1.0, cluster_type=cluster_role
        )
        assert full_moe_layer.moe_phase_kernel_gap_time("pre_dispatch") == pytest.approx(4.0 * 0.002)
        assert full_moe_layer.moe_phase_kernel_gap_time("post_combine") == pytest.approx(1.0 * 0.002)
        assert full_moe_layer.kernel_gap_time == pytest.approx(9.0 * 0.002)

    # Guard against unmapped _get_add_layer_act_execution_time() on any MoE branch in disaggregation predictor.
    disagg_src = (REPO_ROOT / "frontier/execution_time_predictor/sklearn_disaggregation_execution_time_predictor.py").read_text(encoding="utf-8")
    assert disagg_src.count('_remap_recorded_kernel_count(\n                    "add", ("add_attn_residual", "add_ffn_residual")') == 2


def test_pdaf_kernel_gap_uses_eager_rate_on_cuda_graph_capture_miss(monkeypatch):
    """High fix: PD-AF batches exceeding max capture size fall back to eager gap rate."""
    class _Pricing(KernelGapPricing):
        _is_event_measurement_type = staticmethod(SklearnExecutionTimePredictor._is_event_measurement_type)
        _kernel_gap_ms = {"eager": 0.002, "cuda_graph": 0.0005}
        _active_measurement_type = MeasurementType.KERNEL_ONLY
        _step_measurement_type = MeasurementType.KERNEL_ONLY
        _runtime_cache = defaultdict(lambda: defaultdict(dict))

    monkeypatch.setattr(global_vars, "get_sys_arch", lambda: "pd-af-disaggregation")
    monkeypatch.setattr(global_vars, "get_use_cuda_graph", lambda: True)
    pricing = _Pricing()

    hit_meta = AFDStageMetadata.from_batch_params(
        num_reqs=8, num_tokens_per_req=[1] * 8, num_stages=1,
        use_cuda_graph=True, cudagraph_capture_sizes=[8, 16, 32],
        ffn_use_cuda_graph=True, ffn_cudagraph_capture_sizes=[8, 16, 32],
    )
    miss_meta = AFDStageMetadata.from_batch_params(
        num_reqs=64, num_tokens_per_req=[1] * 64, num_stages=1,
        use_cuda_graph=True, cudagraph_capture_sizes=[8, 16, 32],
        ffn_use_cuda_graph=True, ffn_cudagraph_capture_sizes=[8, 16, 32],
    )
    ffn_off_meta = AFDStageMetadata.from_batch_params(
        num_reqs=8, num_tokens_per_req=[1] * 8, num_stages=1,
        use_cuda_graph=True, cudagraph_capture_sizes=[8, 16, 32],
        ffn_use_cuda_graph=False, ffn_cudagraph_capture_sizes=[8, 16, 32],
    )
    hit_batch = SimpleNamespace(id=1, afd_stage_metadata=hit_meta, afd_stage_idx=0, afd_stage_represents_all_stages=False)
    miss_batch = SimpleNamespace(id=2, afd_stage_metadata=miss_meta, afd_stage_idx=0, afd_stage_represents_all_stages=False)
    ffn_off_batch = SimpleNamespace(id=3, afd_stage_metadata=ffn_off_meta, afd_stage_idx=0, afd_stage_represents_all_stages=False)

    assert resolve_pdaf_cuda_graph_capture_state(hit_batch, ClusterType.DECODE_ATTN)[:2] == (True, True)
    assert resolve_pdaf_cuda_graph_capture_state(miss_batch, ClusterType.DECODE_FFN)[:2] == (True, False)
    assert pricing._kernel_gap_execution_mode(hit_batch, ClusterType.DECODE_ATTN) == "cuda_graph"
    assert pricing._kernel_gap_execution_mode(hit_batch, ClusterType.DECODE_FFN) == "cuda_graph"
    assert pricing._kernel_gap_execution_mode(miss_batch, ClusterType.DECODE_ATTN) == "eager"
    assert pricing._kernel_gap_execution_mode(miss_batch, ClusterType.DECODE_FFN) == "eager"
    assert pricing._kernel_gap_execution_mode(ffn_off_batch, ClusterType.DECODE_ATTN) == "cuda_graph"
    assert pricing._kernel_gap_execution_mode(ffn_off_batch, ClusterType.DECODE_FFN) == "eager"

    zero_args = dict.fromkeys(
        ("attention_rope_execution_time", "attention_kv_cache_save_execution_time", "attention_decode_execution_time",
         "attention_prefill_execution_time", "attention_layer_pre_proj_execution_time", "attention_layer_post_proj_execution_time",
         "attn_norm_time", "mlp_norm_time", "add_time", "pipeline_parallel_communication_time", "expert_parallel_communication_time",
         "moe_gating_time", "moe_shuffling_time", "schedule_time", "sampler_e2e_time", "prepare_inputs_e2e_time",
         "process_model_outputs_time", "ray_comm_time"), 0.0,
    )

    def _predict_dense(_batch, _stage, _cluster):
        pricing._kernel_count_scopes[-1].operators.update({"mlp_up_proj": 1.0, "mlp_act": 1.0, "mlp_down_proj": 1.0})
        return ExecutionTime(
            num_layers_per_pipeline_stage=1, tensor_parallel_communication_time=0.01, is_moe=False,
            mlp_layer_up_proj_execution_time=0.1, mlp_layer_down_proj_execution_time=0.1,
            mlp_layer_act_execution_time=0.05, moe_tensor_parallel_allreduce_time=0.01, **zero_args,
        )

    hit_layer = pricing._predict_layer_with_kernel_gap(_predict_dense, hit_batch, 0, ClusterType.DECODE_FFN)
    miss_layer = pricing._predict_layer_with_kernel_gap(_predict_dense, miss_batch, 0, ClusterType.DECODE_FFN)
    assert hit_layer.kernel_gap_time == pytest.approx(4.0 * 0.0005)
    assert miss_layer.kernel_gap_time == pytest.approx(4.0 * 0.002)


def test_infer_operator_timing_source_ignores_declared_measured_under_sol_bounds():
    """High fix: explicit roofline/serial bounds always label analytical SOL, never 'measured'."""
    df = pd.DataFrame({
        "num_tokens": [8],
        "timing_source": ["measured"],
        "mlp_up_proj_median_source": ["measured"],
        "mlp_act_median_source": ["measured"],
        "time_stats.mlp_up_proj.median": [0.1],
        "time_stats.mlp_act.median": [0.01],
        "roofline.mlp_up_proj.rank_fp16_roofline_ms": [0.05],
        "roofline.mlp_up_proj.rank_fp16_serial_ms": [0.08],
        "roofline.mlp_act.rank_dm_ms": [0.005],
    })
    assert infer_operator_timing_source(df, "mlp_up_proj", sol_timing_bound="default") == "measured"
    assert infer_operator_timing_source(df, "mlp_up_proj", sol_timing_bound="roofline") == "estimated_sol"
    assert infer_operator_timing_source(df, "mlp_up_proj", sol_timing_bound="serial") == "estimated_sol_serial"
    assert infer_operator_timing_source(df, "mlp_act", sol_timing_bound="roofline") == "estimated_sol"
    assert infer_operator_timing_source(df, "mlp_act", sol_timing_bound="serial") == "estimated_sol"

    df_serial_declared = df.assign(mlp_up_proj_median_source="estimated_sol_serial")
    assert infer_operator_timing_source(df_serial_declared, "mlp_up_proj", sol_timing_bound="roofline") == "estimated_sol"


def test_quantization_manager_aggregates_and_shared_predictor_registers_all_enabled_families(tmp_path, monkeypatch):
    """High fix: aggregate per-cluster sources and register all enabled measurement families."""
    QuantizationManager.reset()
    try:
        qm, model_cfg = QuantizationManager(), BaseModelConfig.create_from_name("Qwen3-4B")
        qm.configure_from_model_config(model_cfg)
        sig = model_cfg.get_quant_signature()
        # Order-independent aggregation: measured must not overwrite estimated_sol.
        qm.register_profiling_metadata(
            ["mlp_up_proj"], PrecisionType.FP8, sig, sig, "ko.csv",
            timing_source_by_op={"mlp_up_proj": "estimated_sol"}, cluster_type=ClusterType.MONOLITHIC,
        )
        qm.register_profiling_metadata(
            ["mlp_up_proj"], PrecisionType.FP8, sig, sig, "eager.csv",
            timing_source_by_op={"mlp_up_proj": "measured"}, cluster_type=ClusterType.MONOLITHIC,
        )
        assert qm.get_cluster_operation_timing_sources()["MONOLITHIC"]["mlp_up_proj"] == "estimated_sol"

        # Shared model_manager predictor registers both CUDA_EVENT (measured) and KERNEL_ONLY (estimated_sol).
        QuantizationManager.reset()
        qm = QuantizationManager()
        qm.configure_from_model_config(model_cfg)
        base_df = pd.read_csv(H200_CSV)
        eager_csv = tmp_path / "linear_op_eager.csv"
        ko_csv = tmp_path / "linear_op_ko_sol.csv"
        base_df.assign(measurement_type="CUDA_EVENT").to_csv(eager_csv, index=False)
        base_df.assign(measurement_type="KERNEL_ONLY", timing_source="estimated_sol").to_csv(ko_csv, index=False)

        monkeypatch.setattr(global_vars, "get_sys_arch", lambda: "co-location")
        monkeypatch.setattr(global_vars, "get_decode_cuda_graph_mode", lambda: "full_decode_only")
        monkeypatch.setattr(global_vars, "get_use_cuda_graph", lambda: False)

        class _FakeModelManager:
            def get_gdn_predictor(self, _cluster_type):
                return None

            def get_models(self):
                return {"eager": {}, "device_event": {}, "kernel_only": {}}

            def get_models_for_cluster(self, _cluster_type):
                return {"eager": {}, "device_event": {}, "kernel_only": {}}

        replica_cfg = ReplicaConfig(
            model_name="Qwen3-4B", device="h200", network_device="h200_dgx",
            num_pipeline_stages=1, attn_tensor_parallel_size=8, moe_tensor_parallel_size=8,
            moe_expert_parallel_size=1, total_expert_num=1, router_topk=1,
        )
        pred_cfg = RandomForrestExecutionTimePredictorConfig(
            enable_dummy_mode=False,
            skip_cpu_overhead_modeling=True,
            linear_op_input_file=str(eager_csv),
            linear_op_kernel_only_input_file=str(ko_csv),
            atten_input_file=str(H200_ATTN_CSV),
            atten_kernel_only_input_file=str(H200_ATTN_KO_CSV),
            kernel_gap_input_file="",
        )
        metrics_cfg = MetricsConfig(cache_dir=str(tmp_path / "cache"), output_dir=str(tmp_path / "out"), write_metrics=False)
        pred = RandomForrestExecutionTimePredictor(
            predictor_config=pred_cfg, replica_config=replica_cfg,
            replica_scheduler_config=SarathiSchedulerConfig(), metrics_config=metrics_cfg,
            cluster_type=ClusterType.MONOLITHIC, model_manager=_FakeModelManager(),
        )
        assert pred._active_measurement_type == MeasurementType.CUDA_EVENT
        prov = build_system_metrics_timing_provenance(
            {ClusterType.MONOLITHIC: SimpleNamespace(replica_config=replica_cfg, execution_time_predictor_config=pred_cfg)},
            qm, sys_arch="co-location",
        )
        assert prov["timing_source_summary"]["contains_estimated_sol"] is True
        assert prov["timing_source_summary"]["by_cluster"]["MONOLITHIC"]["operators"]["mlp_up_proj"] == "estimated_sol"
    finally:
        QuantizationManager.reset()


def test_sol_timing_bound_roofline_only_csv_moe_and_attn_extra_ops(tmp_path, monkeypatch):
    """High fix: roofline-only compute CSVs, standalone/shared MoE SOL targets, and attn MTP/extra ops."""
    # 1. Roofline-only compute CSV (no time_stats.*.median columns) in standalone predictor.
    hpp2_df = pd.read_csv(HPP2_CSV)
    roofline_only_df = hpp2_df.drop(
        columns=[c for c in hpp2_df.columns if c.startswith("time_stats.") and c.endswith(".median")]
    )
    assert extract_present_compute_ops(roofline_only_df, "serial") >= {"mlp_up_proj", "mlp_down_proj", "mlp_act"}
    assert infer_timing_sources_by_op(
        roofline_only_df, ["mlp_up_proj", "mlp_down_proj", "mlp_act"], sol_timing_bound="serial"
    ) == {"mlp_up_proj": "estimated_sol_serial", "mlp_down_proj": "estimated_sol_serial", "mlp_act": "estimated_sol"}

    roofline_csv = tmp_path / "hpp2_roofline_only.csv"
    roofline_only_df.to_csv(roofline_csv, index=False)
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
            num_estimators=[10], max_depth=[4], min_samples_split=[2],
            skip_cpu_overhead_modeling=True, linear_op_kernel_only_input_file=str(roofline_csv),
        )
        metrics_cfg = MetricsConfig(cache_dir=str(tmp_path / "c_ro"), output_dir=str(tmp_path / "o_ro"), write_metrics=False)
        pred = RandomForrestExecutionTimePredictor(
            predictor_config=pred_cfg, replica_config=replica_cfg, replica_scheduler_config=SarathiSchedulerConfig(),
            metrics_config=metrics_cfg, cluster_type=ClusterType.DECODE_FFN, model_manager=None,
        )
        assert set(pred._models_kernel_only) >= {"mlp_up_proj", "mlp_down_proj", "mlp_act"}
        rows = {r["operation"]: r for r in QuantizationManager().get_operation_precision_metadata()}
        assert rows["mlp_up_proj"]["timing_source"] == "estimated_sol_serial"
        assert rows["mlp_act"]["timing_source"] == "estimated_sol"
    finally:
        QuantizationManager.reset()

    # 2. Standalone MoE training + _register_profiling_metadata_from_file on _moe_input_file with sol_timing_bound='serial'.
    moe_raw = pd.read_csv(MOE_TINY_KO_CSV)
    moe_slice = moe_raw[
        (moe_raw["num_tensor_parallel_workers"] == 1)
        & (moe_raw["expert_parallel_size"] == 1)
        & (moe_raw["gating_runtime_context"] == "standalone_legacy")
    ].head(4).copy()
    for op in ("moe_gating_linear", "moe_gating_routing_topk", "moe_shuffling", "moe_grouped_gemm"):
        moe_slice[f"roofline.{op}.rank_fp16_serial_ms"] = moe_slice[f"time_stats.{op}.median"] * 2.0
    moe_roofline_only = moe_slice.drop(
        columns=[c for c in moe_slice.columns if c.startswith("time_stats.") and c.endswith(".median")]
    )
    _validate_moe_columns(moe_roofline_only, sol_timing_bound="serial")
    with pytest.raises(ValueError, match="sol_timing_bound='serial'"):
        _validate_moe_columns(moe_raw.head(2), sol_timing_bound="serial")

    moe_csv = tmp_path / "moe_serial.csv"
    moe_roofline_only.to_csv(moe_csv, index=False)
    QuantizationManager.reset()
    try:
        moe_model_cfg = BaseModelConfig.create_from_name("Qwen3-30B-A3B-tiny")
        qm = QuantizationManager()
        qm.configure_from_model_config(moe_model_cfg)
        trained_targets: dict[str, str] = {}

        class _StandaloneMoeStub(MoeDatasetTraining, SklearnExecutionTimePredictor):
            def _get_estimator(self):
                return None

            def _get_grid_search_params(self):
                return {}

            def _train_model(self, model_name, df, feature_cols, target_col):
                trained_targets[model_name] = target_col
                return SimpleNamespace()

        stub = object.__new__(_StandaloneMoeStub)
        stub._moe_input_file = str(moe_csv)
        stub._compute_input_file = ""
        stub._model_config = moe_model_cfg
        stub._replica_config = SimpleNamespace(
            model_name="Qwen3-30B-A3B-tiny",
            moe_tensor_parallel_size=1,
            moe_expert_parallel_size=1,
            attn_tensor_parallel_size=1,
            moe_routing_distribution_type="balanced",
        )
        stub._config = SimpleNamespace(sol_timing_bound="serial")
        stub._cluster_type = ClusterType.DECODE_FFN
        stub._active_measurement_type = MeasurementType.KERNEL_ONLY
        stub._get_moe_op_tp_key = lambda *_a, **_k: 1
        stub._is_moe_op_ep_agnostic = lambda op: op in ("moe_gating_linear", "moe_gating_routing_topk")
        stub._get_requested_moe_gating_routing_runtime_path = lambda: "standard_fused_topk"

        stub._train_moe_models()
        assert trained_targets == {
            "moe_gating_linear": "roofline.moe_gating_linear.rank_fp16_serial_ms",
            "moe_gating_routing_topk": "roofline.moe_gating_routing_topk.rank_fp16_serial_ms",
            "moe_shuffling": "roofline.moe_shuffling.rank_fp16_serial_ms",
            "moe_grouped_gemm": "roofline.moe_grouped_gemm.rank_fp16_serial_ms",
        }
        assert qm.get_cluster_operation_timing_sources()["DECODE_FFN"]["moe_grouped_gemm"] == "estimated_sol_serial"

        # Shared-manager metadata registration path for _moe_input_file also applies sol_timing_bound.
        qm.clear_timing_sources()
        stub._register_profiling_metadata_from_file(
            str(moe_csv),
            ["moe_gating_linear", "moe_gating_linear__prefill_hot", "moe_grouped_gemm"],
        )
        cluster_sources = qm.get_cluster_operation_timing_sources()["DECODE_FFN"]
        assert cluster_sources["moe_gating_linear"] == "estimated_sol_serial"
        assert cluster_sources["moe_grouped_gemm"] == "estimated_sol_serial"
    finally:
        QuantizationManager.reset()

    # 3. Shared-manager _train_attn_models_for_cluster uses sol_timing_bound for MTP & predictor_attention_extra_ops.
    attn_lin_csv = tmp_path / "attn_serial_only.csv"
    attn_ops = ("input_layernorm", "attn_pre_proj", "attn_post_proj", "attn_rope", "mtp_fusion_proj", "lm_head_linear", "attn_inter_norm")
    attn_df = pd.DataFrame({
        "num_tokens": [8, 16],
        "num_tensor_parallel_workers": [1, 1],
        **{f"roofline.{op}.rank_fp16_serial_ms": [0.01, 0.02] for op in attn_ops},
    })
    attn_df.to_csv(attn_lin_csv, index=False)

    recorded_attn_targets: dict[str, str] = {}

    class _AttnTrainerStub(PredictionFamilyTrainers):
        _active_measurement_type = MeasurementType.KERNEL_ONLY

        @staticmethod
        def _measurement_family_name(_mt):
            return "kernel_only"

        def _get_linear_op_tp_key(self, *_a, **_k):
            return 1

        def _load_linear_op_df(self, path, _tp, **_k):
            return pd.read_csv(path)

        def _train_single_model(self, model_name, df, feature_cols, target_col, **_k):
            recorded_attn_targets[model_name] = target_col
            return SimpleNamespace()

    monkeypatch.setattr(pft_mod, "is_target_embedded_mtp_enabled", lambda _cfg: True)
    monkeypatch.setattr(
        pft_mod,
        "_resolve_model_architecture_profile",
        lambda _mc: SimpleNamespace(profile_id="test_profile", predictor_attention_extra_ops=("attn_inter_norm",)),
    )
    monkeypatch.setattr(pft_mod, "_resolve_model_architecture_profile_id", lambda _mc: "test_profile")
    trainer = _AttnTrainerStub()
    rep_cfg = SimpleNamespace(
        device="hpp2", model_name="Qwen3-4B", attn_tensor_parallel_size=1,
        model_config=SimpleNamespace(get_model_arch=lambda: "generic", use_qk_norm=False),
        speculative_decoding_config=SimpleNamespace(enabled=True),
    )
    with pytest.raises(FileNotFoundError, match="stop_before_attn.csv"):
        trainer._train_attn_models_for_cluster(
            ClusterType.DECODE_ATTN,
            rep_cfg,
            RandomForrestExecutionTimePredictorConfig(sol_timing_bound="serial"),
            SimpleNamespace(block_size=16),
            str(attn_lin_csv),
            str(tmp_path / "stop_before_attn.csv"),
            trained_model_signatures=set(),
        )
    for op in attn_ops:
        assert recorded_attn_targets[op] == f"roofline.{op}.rank_fp16_serial_ms"


def test_shared_ffn_trainer_skips_post_attention_layernorm_for_decode_ffn(tmp_path):
    """High fix: DECODE_FFN does not load/train DECODE_ATTN-owned post_attention_layernorm."""
    hpp2_df = pd.read_csv(HPP2_CSV)
    ffn_only_df = hpp2_df.drop(columns=[c for c in hpp2_df.columns if "post_attention_layernorm" in c])
    ffn_only_csv = tmp_path / "hpp2_ffn_only.csv"
    ffn_only_df.to_csv(ffn_only_csv, index=False)

    trained: list[tuple[ClusterType, str, str]] = []

    class _FfnTrainerStub(PredictionFamilyTrainers):
        _active_measurement_type = MeasurementType.KERNEL_ONLY

        @staticmethod
        def _measurement_family_name(_mt):
            return "kernel_only"

        def _get_ffn_tp_key(self, *_a, **_k):
            return 16

        def _get_linear_op_tp_key(self, *_a, **_k):
            return 16

        def _resolve_typed_layer_contract(self, *_a, **_k):
            return None

        def _get_ffn_contract_signature(self, *_a, **_k):
            return "none"

        def _load_linear_op_df(self, path, _tp, **_k):
            return pd.read_csv(path)

        def _train_single_model(self, model_name, df, feature_cols, target_col, training_context=None, **_k):
            trained.append((training_context["cluster_type"], model_name, target_col))
            return SimpleNamespace()

    trainer = _FfnTrainerStub()
    rep_cfg = SimpleNamespace(
        device="hpp2", model_name="Qwen3-4B", attn_tensor_parallel_size=8, moe_tensor_parallel_size=16,
        model_config=SimpleNamespace(
            get_model_arch=lambda: "generic", is_moe=False, post_attn_norm=True,
            use_qk_norm=True, supports_share_expert=lambda: False,
        ),
    )
    pred_cfg = RandomForrestExecutionTimePredictorConfig(sol_timing_bound="serial", kernel_gap_us=1.0)
    sigs: set[str] = set()

    ffn_models = trainer._train_ffn_models_for_cluster(
        ClusterType.DECODE_FFN, rep_cfg, pred_cfg, str(ffn_only_csv), "",
        is_moe_model=False, trained_model_signatures=sigs,
    )
    assert set(ffn_models) == {"mlp_up_proj", "mlp_down_proj", "mlp_act"}
    assert "post_attention_layernorm" not in ffn_models

    # PREFILL still trains post_attention_layernorm and uses a distinct signature from DECODE_FFN.
    prefill_models = trainer._train_ffn_models_for_cluster(
        ClusterType.PREFILL, rep_cfg, pred_cfg, str(HPP2_CSV), "",
        is_moe_model=False, trained_model_signatures=sigs,
    )
    assert "post_attention_layernorm" in prefill_models
    assert any(op == "post_attention_layernorm" for _c, op, _t in trained)
