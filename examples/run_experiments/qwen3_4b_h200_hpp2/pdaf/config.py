"""Build the two recorded experiments from Frontier's upstream PD-AF example."""

import importlib.util
import sys


PROFILE_PREFIX = "--random_forrest_execution_time_predictor_config_"


def load_upstream_driver(repo):
    path = repo / "examples" / "run_experiments" / "run_pdaf_experiments.py"
    spec = importlib.util.spec_from_file_location("upstream_pdaf_driver", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def set_value(command, flag, value):
    value = str(value)
    if flag in command:
        command[command.index(flag) + 1] = value
    else:
        command.extend((flag, value))


def remove_value(command, flag):
    if flag in command:
        index = command.index(flag)
        del command[index : index + 2]


def command_for(driver, repo, root, arm, run_id, count, trace_path, output, threads, bandwidth_gbps):
    hpp2 = arm == "hpp2_tp16_ws2"
    experiment = driver.Experiment(
        name=f"{arm}-{run_id}", stage="pair", p_rep=2, p_tp=2, d_rep=2, d_tp=2,
        f_rep=1 if hpp2 else 2, f_tp=16 if hpp2 else 4,
        max_tokens_in_batch=4096, d_batch=32, num_req=count,
        arrival_pattern="poisson", weight_stream_layers=2 if hpp2 else 0,
        m2n_bw_gbps=bandwidth_gbps, m2n_latency_ms=0, m2n_protocol="host_bounce" if hpp2 else "rdma",
        cc_intra_node_bandwidth_gbps=2128 if hpp2 else 2984,
        cc_network_bandwidth_gbps=144 if hpp2 else 292.8,
    )
    command = driver.build_command(experiment, output, threads, root / "predictor_cache")
    command.insert(1, "-B")
    for key, value in {
        "--simulation_mode": "online",
        "--seed": 42,
        "--request_generator_config_type": "trace_replay",
        "--trace_request_generator_config_trace_file": trace_path,
        "--vllm_v1_scheduler_config_long_prefill_token_threshold": 0,
        "--vllm_v1_scheduler_config_batch_size_cap": 256,
        "--vllm_v1_scheduler_config_num_blocks_mode": "explicit",
        "--cluster_config_decode_ffn_replica_config_device": "hpp2" if hpp2 else "h200",
        "--cluster_config_decode_ffn_replica_config_network_device": "hpp2_16rank" if hpp2 else "h200_dgx",
        "--cluster_config_decode_ffn_replica_config_memory_margin_fraction": 0 if hpp2 else 0.2,
        "--analytical_kv_cache_transfer_config_lut_path": repo / "data" / "profiling" / "network" / "h200_prefill_to_decode_attn" / "kv_cache_transfer_lut.csv",
        "--analytical_kv_cache_transfer_config_pd_placement": "same_node",
        "--analytical_kv_cache_transfer_config_lut_pricing_mode": "piecewise_linear",
        PROFILE_PREFIX + "linear_op_kernel_only_input_file": root / "profiles" / "{DEVICE}" / "{MODEL}" / "linear_op_kernel_only.csv",
        PROFILE_PREFIX + "cpu_overhead_kernel_only_input_file": (
            "./data/profiling/cpu_overhead/{NETWORK_DEVICE}/{MODEL}/cpu_overheads_kernel_only_stream2.csv"
            if hpp2 else ""
        ),
    }.items():
        set_value(command, key, value)
    for key in (
        "--synthetic_request_generator_config_num_requests",
        "--synthetic_request_generator_config_seed",
        "--length_generator_config_type",
        "--fixed_request_length_generator_config_prefill_tokens",
        "--fixed_request_length_generator_config_decode_tokens",
        "--fixed_request_length_generator_config_seed",
        "--interval_generator_config_type",
        "--poisson_request_interval_generator_config_qps",
        "--poisson_request_interval_generator_config_seed",
        "--analytical_kv_cache_transfer_config_network_bandwidth_gbps",
        "--analytical_kv_cache_transfer_config_network_latency_ms",
        "--analytical_kv_cache_transfer_config_transfer_protocol",
    ):
        remove_value(command, key)
    command.remove("--offline_use_generated_request_arrivals")
    command.append("--metrics_config_enable_metrics_ground_truth_trace")
    command.append("--metrics_config_store_frontier_stage_batch_ledger_summary")
    if run_id != "PD-B32-R01":
        command.append("--no-metrics_config_store_frontier_stage_batch_ledger")
    # The built-in transfer ledger is retained. The per-batch ledger is not needed here.
    command.remove("--metrics_config_store_batch_metrics")
    command.append("--no-metrics_config_store_batch_metrics")
    set_value(command, "--log_level", "warning")
    return command
