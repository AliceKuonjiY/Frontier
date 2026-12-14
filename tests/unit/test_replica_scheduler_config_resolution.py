"""Tests for cluster-local replica scheduler resolution, startup logging, and metrics."""

from __future__ import annotations

import json
import logging
import re
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from frontier.cc_backend.cc_backend_config import AnalyticalCCBackendConfig
from frontier.config.config import (
    ClusterConfig,
    FixedRequestLengthGeneratorConfig,
    MetricsConfig,
    OrcaSchedulerConfig,
    RandomForrestExecutionTimePredictorConfig,
    ReplicaConfig,
    SarathiSchedulerConfig,
    SimulationConfig,
    StaticRequestIntervalGeneratorConfig,
    SyntheticRequestGeneratorConfig,
    VllmV1SchedulerConfig,
)
from frontier.metrics.metrics_store import MetricsStore
from frontier.scheduler.cluster_scheduler.round_robin_cluster_scheduler import (
    RoundRobinClusterScheduler,
)
from frontier.scheduler.utils.replica_config import resolve_replica_scheduler_config
from frontier.simulator import Simulator
from frontier.types import ClusterType


def _make_pdaf_cluster_config(**overrides) -> ClusterConfig:
    kwargs = dict(
        num_replicas=None,
        replica_config=ReplicaConfig(model_name="llama2_7b_dense_example", router_topk=1),
        replica_scheduler_config=SarathiSchedulerConfig(),
        execution_time_predictor_config=RandomForrestExecutionTimePredictorConfig(
            enable_dummy_mode=True, dummy_execution_time_ms=1.0
        ),
        cc_backend_config=AnalyticalCCBackendConfig(),
        prefill_cluster_num_replicas=1,
        decode_attn_cluster_num_replicas=1,
        decode_ffn_cluster_num_replicas=1,
        decode_attn_af_pipeline_num_micro_batch=1,
        decode_ffn_af_pipeline_num_micro_batch=1,
        decode_attn_micro_batch_size=8,
        prefill_replica_scheduler_config_type="vllm_v1",
        prefill_replica_scheduler_config_max_tokens_in_batch=8192,
        prefill_replica_scheduler_config_enable_chunked_prefill=True,
        prefill_replica_scheduler_config_long_prefill_token_threshold=0,
        prefill_replica_scheduler_config_block_size=16,
        prefill_replica_scheduler_config_num_blocks=4096,
        decode_attn_replica_scheduler_config_type="vllm_v1",
        decode_attn_replica_scheduler_config_max_tokens_in_batch=4096,
        decode_attn_replica_scheduler_config_block_size=16,
        decode_attn_replica_scheduler_config_num_blocks=2048,
        decode_ffn_replica_scheduler_config_type="orca",
    )
    kwargs.update(overrides)
    return ClusterConfig(**kwargs)


def test_top_level_vllm_v1_flags_do_not_override_roles_when_base_is_sarathi(tmp_path: Path) -> None:
    argv = [
        "frontier.main", "--simulation_mode", "offline", "--sys_arch", "pd-af-disaggregation",
        "--no-enable_parallel_clusters",
        "--cluster_config_prefill_cluster_num_replicas", "1",
        "--cluster_config_decode_attn_cluster_num_replicas", "1",
        "--cluster_config_decode_ffn_cluster_num_replicas", "1",
        "--cluster_config_decode_attn_af_pipeline_num_micro_batch", "1",
        "--cluster_config_decode_ffn_af_pipeline_num_micro_batch", "1",
        "--cluster_config_decode_attn_micro_batch_size", "8",
        "--replica_config_model_name", "llama2_7b_dense_example",
        "--cluster_config_prefill_replica_config_router_topk", "1",
        "--cluster_config_decode_ffn_replica_config_router_topk", "1",
        "--cluster_config_prefill_replica_scheduler_config_type", "vllm_v1",
        "--cluster_config_decode_attn_replica_scheduler_config_type", "vllm_v1",
        "--cluster_config_decode_ffn_replica_scheduler_config_type", "orca",
        "--cc_backend_config_type", "analytical",
        "--m2n_transfer_config_type", "analytical",
        "--kv_cache_transfer_config_type", "analytical",
        "--vllm_v1_scheduler_config_max_tokens_in_batch", "8192",
        "--vllm_v1_scheduler_config_long_prefill_token_threshold", "64",
        "--vllm_v1_scheduler_config_num_blocks", "4096",
        "--vllm_v1_scheduler_config_enable_chunked_prefill",
        "--metrics_config_output_dir", str(tmp_path), "--metrics_config_run_id", "precedence",
    ]
    with patch.object(sys, "argv", argv):
        sim_config = SimulationConfig.create_from_cli_args()

    assert isinstance(sim_config.cluster_config.replica_scheduler_config, SarathiSchedulerConfig)
    clusters = sim_config.get_clusters()
    prefill = resolve_replica_scheduler_config(clusters[ClusterType.PREFILL], ClusterType.PREFILL)
    decode_attn = resolve_replica_scheduler_config(clusters[ClusterType.DECODE_ATTN], ClusterType.DECODE_ATTN)
    assert isinstance(prefill, VllmV1SchedulerConfig)
    assert (prefill.max_tokens_in_batch, prefill.enable_chunked_prefill, prefill.long_prefill_token_threshold, prefill.num_blocks) == (16384, False, 0, 106596)
    assert isinstance(decode_attn, VllmV1SchedulerConfig)
    assert (decode_attn.max_tokens_in_batch, decode_attn.batch_size_cap, decode_attn.num_blocks) == (16384, 8, 106596)


def test_role_overrides_apply_to_resolution_startup_log_and_metrics(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    sim_config = SimulationConfig(
        simulation_mode="offline", sys_arch="pd-af-disaggregation", enable_parallel_clusters=False,
        cluster_config=_make_pdaf_cluster_config(prefill_cluster_num_replicas=2),
        metrics_config=MetricsConfig(output_dir=str(tmp_path), run_id="role_overrides", write_metrics=True, store_plots=False),
    )
    clusters = sim_config.get_clusters()
    prefill = resolve_replica_scheduler_config(clusters[ClusterType.PREFILL], ClusterType.PREFILL)
    decode_attn = resolve_replica_scheduler_config(clusters[ClusterType.DECODE_ATTN], ClusterType.DECODE_ATTN)
    assert (prefill.max_tokens_in_batch, prefill.enable_chunked_prefill, prefill.long_prefill_token_threshold, prefill.num_blocks) == (8192, True, 0, 4096)
    assert (decode_attn.max_tokens_in_batch, decode_attn.batch_size_cap, decode_attn.num_blocks) == (4096, 8, 2048)
    assert isinstance(resolve_replica_scheduler_config(clusters[ClusterType.DECODE_FFN], ClusterType.DECODE_FFN), OrcaSchedulerConfig)

    frontier_logger = logging.getLogger("frontier")
    frontier_logger.addHandler(caplog.handler)
    try:
        with caplog.at_level(logging.INFO, logger="frontier"), patch(
            "frontier.scheduler.utils.replica_state.ReplicaSchedulerRegistry.get",
            return_value=SimpleNamespace(_replica_is_moe=False),
        ):
            for ct, reps in ((ClusterType.PREFILL, {0: object(), 1: object()}), (ClusterType.DECODE_ATTN, {2: object()}), (ClusterType.DECODE_FFN, {3: object()})):
                RoundRobinClusterScheduler(config=clusters[ct], cluster=SimpleNamespace(cluster_type=ct, replicas=reps), request_generator_config=SyntheticRequestGeneratorConfig())
    finally:
        frontier_logger.removeHandler(caplog.handler)

    recs = [r for r in caplog.records if "[EFFECTIVE_REPLICA_SCHEDULER_CONFIG]" in r.getMessage()]
    assert len(recs) == 3 and all(not hasattr(r, "cluster_type") for r in recs)
    joined = "\n".join(r.getMessage() for r in recs)
    assert "cluster_type=PREFILL, type=vllm_v1, max_tokens_in_batch=8192" in joined
    assert "cluster_type=DECODE_ATTN, type=vllm_v1, max_tokens_in_batch=4096, batch_size_cap=8" in joined
    assert "cluster_type=DECODE_FFN, type=orca" in joined

    MetricsStore(simulation_config=sim_config, cluster_configs=clusters)._write_system_metrics()
    eff = json.loads((Path(sim_config.metrics_config.output_dir) / "system_metrics.json").read_text())["system_architecture_info"]["effective_replica_scheduler_configs"]
    assert (eff["PREFILL"]["max_tokens_in_batch"], eff["PREFILL"]["enable_chunked_prefill"], eff["PREFILL"]["num_blocks"]) == (8192, True, 4096)
    assert (eff["DECODE_ATTN"]["max_tokens_in_batch"], eff["DECODE_ATTN"]["batch_size_cap"], eff["DECODE_ATTN"]["num_blocks"]) == (4096, 8, 2048)
    assert eff["DECODE_FFN"]["type"] == "orca"


def test_simulator_num_blocks_zero_matches_between_startup_log_and_system_metrics(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    sim_config = SimulationConfig(
        simulation_mode="offline", sys_arch="pd-af-disaggregation", enable_parallel_clusters=False,
        cluster_config=_make_pdaf_cluster_config(prefill_replica_scheduler_config_num_blocks=0, decode_attn_replica_scheduler_config_num_blocks=0),
        request_generator_config=SyntheticRequestGeneratorConfig(
            num_requests=1,
            length_generator_config=FixedRequestLengthGeneratorConfig(prefill_tokens=16, decode_tokens=4),
            interval_generator_config=StaticRequestIntervalGeneratorConfig(),
        ),
        metrics_config=MetricsConfig(output_dir=str(tmp_path), run_id="num_blocks_auto", write_metrics=True, store_plots=False),
    )
    frontier_logger = logging.getLogger("frontier")
    frontier_logger.addHandler(caplog.handler)
    try:
        with caplog.at_level(logging.INFO, logger="frontier"):
            Simulator(sim_config).run()
    finally:
        frontier_logger.removeHandler(caplog.handler)

    logged = {
        m.group(1): int(m.group(2))
        for r in caplog.records
        if "[EFFECTIVE_REPLICA_SCHEDULER_CONFIG]" in r.getMessage()
        and (m := re.search(r"cluster_type=(\w+),.*num_blocks=(\d+)", r.getMessage()))
    }
    eff = json.loads((Path(sim_config.metrics_config.output_dir) / "system_metrics.json").read_text())["system_architecture_info"]["effective_replica_scheduler_configs"]
    for role in ("PREFILL", "DECODE_ATTN"):
        assert logged[role] > 0 and eff[role]["num_blocks"] == logged[role]


@pytest.mark.parametrize(
    ("sys_arch", "cluster_config", "expected"),
    [
        (
            "co-location",
            ClusterConfig(num_replicas=1, replica_config=ReplicaConfig(model_name="llama2_7b_dense_example", router_topk=1), replica_scheduler_config=VllmV1SchedulerConfig(max_tokens_in_batch=6144, num_blocks=1024), cc_backend_config=AnalyticalCCBackendConfig()),
            {"MONOLITHIC": (6144, 1024)},
        ),
        (
            "pd-disaggregation",
            ClusterConfig(num_replicas=None, replica_config=ReplicaConfig(model_name="llama2_7b_dense_example", router_topk=1), replica_scheduler_config=SarathiSchedulerConfig(), cc_backend_config=AnalyticalCCBackendConfig(), prefill_cluster_num_replicas=1, decode_cluster_num_replicas=1, prefill_replica_scheduler_config_type="vllm_v1", prefill_replica_scheduler_config_max_tokens_in_batch=8192, prefill_replica_scheduler_config_num_blocks=4096, decode_replica_scheduler_config_type="vllm_v1", decode_replica_scheduler_config_max_tokens_in_batch=2048, decode_replica_scheduler_config_num_blocks=2048),
            {"PREFILL": (8192, 4096), "DECODE": (2048, 2048)},
        ),
    ],
)
def test_colocation_and_pdd_record_effective_replica_scheduler_configs(
    tmp_path: Path, sys_arch: str, cluster_config: ClusterConfig, expected: dict[str, tuple[int, int]]
) -> None:
    sim_config = SimulationConfig(
        simulation_mode="offline", sys_arch=sys_arch, enable_parallel_clusters=False,
        cluster_config=cluster_config,
        metrics_config=MetricsConfig(output_dir=str(tmp_path), run_id=sys_arch.replace("-", "_"), write_metrics=True, store_plots=False),
    )
    MetricsStore(simulation_config=sim_config, cluster_configs=sim_config.get_clusters())._write_system_metrics()
    eff = json.loads((Path(sim_config.metrics_config.output_dir) / "system_metrics.json").read_text())["system_architecture_info"]["effective_replica_scheduler_configs"]
    assert {r: (eff[r]["max_tokens_in_batch"], eff[r]["num_blocks"]) for r in eff} == expected
