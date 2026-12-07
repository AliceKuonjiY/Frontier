"""Runtime smoke test for event-DAG recording and duration-only replay."""

from __future__ import annotations

import sys

import pytest

from frontier.analysis.event_dag import DurationOverrides, record_simulation, replay_event_dag
from frontier.config import SimulationConfig


def _config(tmp_path, *, dummy_ms: float) -> SimulationConfig:
    out_dir = tmp_path / f"run_{dummy_ms}"
    argv = [
        "frontier.main",
        "--simulation_mode", "offline",
        "--sys_arch", "co-location",
        "--cc_backend_config_type", "analytical",
        "--cluster_config_num_replicas", "1",
        "--replica_config_device", "a800",
        "--replica_config_model_name", "meta-llama/Llama-2-7b-hf",
        "--replica_config_attn_tensor_parallel_size", "1",
        "--replica_config_num_pipeline_stages", "1",
        "--replica_scheduler_config_type", "vllm_v1",
        "--no-vllm_v1_scheduler_config_enable_chunked_prefill",
        "--vllm_v1_scheduler_config_max_tokens_in_batch", "1024",
        "--vllm_v1_scheduler_config_long_prefill_token_threshold", "0",
        "--vllm_v1_scheduler_config_block_size", "16",
        "--vllm_v1_scheduler_config_num_blocks", "128",
        "--request_generator_config_type", "synthetic",
        "--synthetic_request_generator_config_num_requests", "2",
        "--length_generator_config_type", "fixed",
        "--fixed_request_length_generator_config_prefill_tokens", "16",
        "--fixed_request_length_generator_config_decode_tokens", "2",
        "--interval_generator_config_type", "poisson",
        "--poisson_request_interval_generator_config_qps", "1.0",
        "--random_forrest_execution_time_predictor_config_enable_dummy_mode",
        "--random_forrest_execution_time_predictor_config_dummy_execution_time_ms",
        str(dummy_ms),
        "--metrics_config_output_dir", str(out_dir),
        "--metrics_config_run_id", f"dag_{dummy_ms}",
        "--no-metrics_config_write_metrics",
        "--no-metrics_config_store_request_metrics",
        "--no-metrics_config_store_plots",
        "--no-metrics_config_enable_chrome_trace",
        "--no-metrics_config_write_json_trace",
        "--no-metrics_config_store_utilization_metrics",
        "--no-enable_cluster_event_logging",
        "--log_level", "ERROR",
    ]
    old_argv = sys.argv
    sys.argv = argv
    try:
        return SimulationConfig.create_from_cli_args()
    finally:
        sys.argv = old_argv


def test_duration_only_replay_matches_full_dummy_run(tmp_path) -> None:
    baseline_dag = record_simulation(_config(tmp_path, dummy_ms=1.0))
    scaled_dag = record_simulation(_config(tmp_path, dummy_ms=10.0))

    replay = replay_event_dag(
        baseline_dag,
        DurationOverrides(scale_all=10.0),
    )

    assert replay.baseline_valid is True
    assert replay.order_changed is False
    assert any(edge.kind == "resource" for edge in baseline_dag.edges)
    assert all(edge.delay == 0.0 for edge in baseline_dag.edges if edge.kind == "resource")
    assert replay.simulation_end_time == pytest.approx(
        scaled_dag.metadata["simulation_time"]
    )
    baseline_ids = sorted(baseline_dag.request_completions)
    scaled_ids = sorted(scaled_dag.request_completions)
    for baseline_id, scaled_id in zip(baseline_ids, scaled_ids):
        assert replay.request_completions[baseline_id] == pytest.approx(
            scaled_dag.request_completions[scaled_id]
        )
