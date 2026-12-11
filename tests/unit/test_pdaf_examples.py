"""Contract and smoke checks for the public pd-af-disaggregation examples."""

from __future__ import annotations

import csv
import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
EXAMPLES_ROOT = REPO_ROOT / "examples" / "architecture" / "pd-af-disagg"

OFFLINE_CASES = (
    "offline/dense_model_basic.sh",
    "offline/moe_model_basic.sh",
    "offline/moe_model_ep.sh",
    "offline/dense_cuda_graph.sh",
    "offline/moe_cuda_graph.sh",
)
ONLINE_CASES = (
    "online/dense_model_basic_online.sh",
    "online/moe_model_basic_online.sh",
    "online/moe_model_ep_online.sh",
    "online/dense_cuda_graph_online.sh",
    "online/moe_cuda_graph_online.sh",
)
ALL_CASES = OFFLINE_CASES + ONLINE_CASES
PROFILED_CASES = ("offline/qwen3_4b_pd_af.sh",)
MOE_CASES = (
    "offline/moe_model_basic.sh",
    "offline/moe_model_ep.sh",
    "online/moe_model_basic_online.sh",
    "online/moe_model_ep_online.sh",
)


def test_pdaf_example_surface_contains_offline_and_online_cases() -> None:
    expected = {*ALL_CASES, *PROFILED_CASES, "run_all.sh"}
    actual = {
        path.relative_to(EXAMPLES_ROOT).as_posix()
        for path in EXAMPLES_ROOT.rglob("*.sh")
    }
    assert actual == expected


def _capture_cli(
    tmp_path: Path,
    relative: str,
    *,
    env_overrides: dict[str, str] | None = None,
    stdout_out: list[str] | None = None,
) -> list[str]:
    capture_path = tmp_path / (relative.replace("/", "_") + ".argv")
    fake_python = tmp_path / "capture_python.sh"
    fake_python.write_bytes(
        b"#!/bin/bash\n"
        b"set -euo pipefail\n"
        b"printf '%s\\n' \"$@\" > \"$CAPTURE_PATH\"\n"
    )
    fake_python.chmod(0o755)

    env = os.environ.copy()
    env.update(
        {
            "CAPTURE_PATH": capture_path.as_posix(),
            "PYTHON_BIN": fake_python.as_posix(),
            "NUM_REQUESTS": "1",
            "PREFILL_TOKENS": "16",
            "DECODE_TOKENS": "4",
            "METRICS_OUTPUT_DIR": (tmp_path / "metrics").as_posix(),
        }
    )
    if env_overrides is not None:
        env.update(env_overrides)
    result = subprocess.run(
        ["bash", str(EXAMPLES_ROOT / relative)],
        cwd=REPO_ROOT,
        env=env,
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    if stdout_out is not None:
        stdout_out.append(result.stdout)
    return capture_path.read_text(encoding="utf-8").splitlines()


def _option_value(argv: list[str], option: str) -> str:
    index = argv.index(option)
    return argv[index + 1]


def _load_pdaf_runner():
    path = REPO_ROOT / "examples" / "run_experiments" / "run_pdaf_experiments.py"
    spec = importlib.util.spec_from_file_location("run_pdaf_experiments_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("relative", ALL_CASES)
def test_pdaf_example_scripts_emit_the_release_cli_contract(
    tmp_path: Path, relative: str
) -> None:
    argv = _capture_cli(tmp_path, relative)
    expected_mode = "online" if relative.startswith("online/") else "offline"

    assert argv[:2] == ["-m", "frontier.main"]
    assert _option_value(argv, "--simulation_mode") == expected_mode
    assert _option_value(argv, "--sys_arch") == "pd-af-disaggregation"
    assert "--no-enable_parallel_clusters" in argv
    assert _option_value(argv, "--cc_backend_config_type") == "analytical"
    assert _option_value(argv, "--m2n_transfer_config_type") == "analytical"
    assert "--metrics_config_write_metrics" in argv
    assert "--metrics_config_store_request_metrics" in argv

    forbidden_options = {
        "--enable_thinking_mode",
        "--replica_scheduler_config_enable_prefix_caching",
        "--speculative_decoding_config_enabled",
        "--cluster_config_prefill_replica_config_attn_data_parallel_size",
        "--cluster_config_decode_attn_replica_config_attn_data_parallel_size",
        "--cluster_config_decode_replica_config_attn_data_parallel_size",
        "--replica_config_attn_data_parallel_size",
    }
    assert forbidden_options.isdisjoint(argv)


@pytest.mark.parametrize("relative", ALL_CASES + PROFILED_CASES)
def test_pdaf_example_scripts_are_executable_and_shell_valid(relative: str) -> None:
    script = EXAMPLES_ROOT / relative
    assert os.access(script, os.X_OK), relative
    result = subprocess.run(
        ["bash", "-n", str(script)],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    "relative",
    (
        "offline/dense_model_basic.sh",
        "offline/dense_cuda_graph.sh",
        "online/dense_model_basic_online.sh",
        "online/dense_cuda_graph_online.sh",
    ),
)
def test_pdaf_dense_recipes_use_dense_safe_defaults(
    tmp_path: Path, relative: str
) -> None:
    argv = _capture_cli(tmp_path, relative)
    assert _option_value(argv, "--replica_config_model_name") == (
        "llama2_7b_dense_example"
    )
    assert _option_value(
        argv, "--cluster_config_prefill_replica_config_router_topk"
    ) == "1"
    assert _option_value(
        argv, "--cluster_config_decode_ffn_replica_config_moe_expert_parallel_size"
    ) == "1"


@pytest.mark.parametrize(
    "relative",
    ("offline/moe_model_ep.sh", "online/moe_model_ep_online.sh"),
)
def test_pdaf_ep_recipes_exercise_ep_greater_than_one_by_default(
    tmp_path: Path, relative: str
) -> None:
    argv = _capture_cli(tmp_path, relative)
    assert _option_value(
        argv, "--cluster_config_prefill_replica_config_attn_tensor_parallel_size"
    ) == "2"
    assert _option_value(
        argv, "--cluster_config_prefill_replica_config_moe_tensor_parallel_size"
    ) == "1"
    assert _option_value(
        argv, "--cluster_config_prefill_replica_config_moe_expert_parallel_size"
    ) == "2"
    assert _option_value(
        argv,
        "--cluster_config_decode_attn_replica_config_attn_tensor_parallel_size",
    ) == "2"
    assert _option_value(
        argv, "--cluster_config_decode_ffn_replica_config_moe_tensor_parallel_size"
    ) == "1"
    assert _option_value(
        argv, "--cluster_config_decode_ffn_replica_config_moe_expert_parallel_size"
    ) == "2"
    assert _option_value(
        argv, "--cluster_config_decode_attn_micro_batch_size"
    ) == "1"


@pytest.mark.parametrize(
    ("relative", "enabled", "expected_flag"),
    [
        (
            "offline/moe_model_ep.sh",
            "true",
            "--cluster_config_prefill_replica_scheduler_config_enable_chunked_prefill",
        ),
        (
            "online/moe_model_ep_online.sh",
            "false",
            "--no-cluster_config_prefill_replica_scheduler_config_enable_chunked_prefill",
        ),
    ],
)
def test_pdaf_ep_recipes_apply_chunked_prefill_controls_to_prefill_role(
    tmp_path: Path,
    relative: str,
    enabled: str,
    expected_flag: str,
) -> None:
    argv = _capture_cli(
        tmp_path,
        relative,
        env_overrides={
            "MAX_TOKENS_IN_BATCH": "8",
            "LONG_PREFILL_TOKEN_THRESHOLD": "4" if enabled == "true" else "0",
            "ENABLE_CHUNKED_PREFILL": enabled,
        },
    )

    assert _option_value(
        argv,
        "--cluster_config_prefill_replica_scheduler_config_max_tokens_in_batch",
    ) == "8"
    assert _option_value(
        argv,
        "--cluster_config_prefill_replica_scheduler_config_long_prefill_token_threshold",
    ) == ("4" if enabled == "true" else "0")
    assert expected_flag in argv
    assert "--vllm_v1_scheduler_config_max_tokens_in_batch" not in argv
    assert "--vllm_v1_scheduler_config_long_prefill_token_threshold" not in argv
    assert "--vllm_v1_scheduler_config_enable_chunked_prefill" not in argv
    assert "--no-vllm_v1_scheduler_config_enable_chunked_prefill" not in argv


@pytest.mark.parametrize("relative", MOE_CASES)
def test_pdaf_moe_recipe_total_experts_match_model_config(
    tmp_path: Path, relative: str
) -> None:
    argv = _capture_cli(tmp_path, relative)
    model_name = _option_value(argv, "--replica_config_model_name")
    model_config = json.loads(
        (REPO_ROOT / "data" / "config" / "models" / f"{model_name}.json").read_text(
            encoding="utf-8"
        )
    )
    expected_total_experts = int(model_config["num_experts"])

    for option in (
        "--cluster_config_prefill_replica_config_total_expert_num",
        "--cluster_config_decode_ffn_replica_config_total_expert_num",
    ):
        actual_total_experts = int(_option_value(argv, option))
        assert actual_total_experts == expected_total_experts, (
            f"{relative}: {option} must match {model_name}; "
            f"expected={expected_total_experts}, actual={actual_total_experts}, "
            f"delta={actual_total_experts - expected_total_experts}"
        )


@pytest.mark.parametrize(
    "relative",
    (
        "offline/dense_cuda_graph.sh",
        "offline/moe_cuda_graph.sh",
        "online/dense_cuda_graph_online.sh",
        "online/moe_cuda_graph_online.sh",
    ),
)
def test_pdaf_cuda_graph_recipes_enable_the_global_pdaf_mode(
    tmp_path: Path, relative: str
) -> None:
    argv = _capture_cli(tmp_path, relative)
    assert "--use_cuda_graph" in argv
    capture_index = argv.index("--cudagraph_capture_sizes")
    assert argv[capture_index + 1 : capture_index + 5] == ["8", "16", "32", "64"]
    assert "--decode_cuda_graph_mode" not in argv


def test_pdaf_run_all_contains_each_case_exactly_once() -> None:
    text = (EXAMPLES_ROOT / "run_all.sh").read_text(encoding="utf-8")
    match = re.search(r"CASES=\(\n(?P<body>.*?)\n\)", text, flags=re.DOTALL)
    assert match is not None
    cases = tuple(re.findall(r'^\s*"([^"]+\.sh)"\s*$', match.group("body"), re.MULTILINE))
    assert cases == ALL_CASES


@pytest.mark.parametrize(
    "relative",
    (
        "offline/moe_model_basic.sh",
        "online/dense_model_basic_online.sh",
        "offline/moe_cuda_graph.sh",
    ),
)
def test_pdaf_representative_examples_write_complete_metrics(
    tmp_path: Path, relative: str
) -> None:
    output_dir = tmp_path / "metrics"
    env = os.environ.copy()
    env.update(
        {
            "NUM_REQUESTS": "1",
            "PREFILL_TOKENS": "16",
            "DECODE_TOKENS": "4",
            "QPS": "1",
            "METRICS_OUTPUT_DIR": str(output_dir),
            "RUN_ID": "unit_smoke",
        }
    )
    script = EXAMPLES_ROOT / relative
    result = subprocess.run(
        ["bash", str(script)],
        cwd=REPO_ROOT,
        env=env,
        check=False,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-4000:]

    metric_dirs = list(output_dir.rglob("request_metrics.csv"))
    assert len(metric_dirs) == 1
    request_metrics = metric_dirs[0]
    system_metrics = request_metrics.with_name("system_metrics.json")
    assert system_metrics.is_file()
    with request_metrics.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1
    assert rows[0]["Request Id"] == "0"
    payload = json.loads(system_metrics.read_text())
    assert payload["simulation_metadata"]["total_requests"] == 1
    assert payload["simulation_metadata"]["completed_requests"] == 1
    assert payload["kv_cache_transfer_statistics"]["total_transfers"] > 0
    assert payload["m2n_transfer_statistics"]["total_transfers"] > 0


def test_qwen3_4b_pdaf_script_uses_network_device_template_for_weight_streaming(
    tmp_path: Path,
) -> None:
    argv = _capture_cli(
        tmp_path,
        "offline/qwen3_4b_pd_af.sh",
        env_overrides={
            "OUT_DIR": (tmp_path / "out").as_posix(),
            "WEIGHT_STREAM_LAYERS": "3",
        },
    )

    assert argv[:2] == ["-m", "frontier.main"]
    assert _option_value(argv, "--sys_arch") == "pd-af-disaggregation"
    assert "--no-enable_parallel_clusters" in argv
    assert _option_value(argv, "--replica_config_model_name") == "Qwen3-4B"
    stream_template = _option_value(
        argv,
        "--random_forrest_execution_time_predictor_config_cpu_overhead_kernel_only_input_file",
    )
    assert "{NETWORK_DEVICE}" in stream_template
    assert "{MODEL}" in stream_template
    assert stream_template.endswith("cpu_overheads_kernel_only_stream3.csv")
    assert _option_value(argv, "--cluster_config_decode_ffn_replica_config_streamed_ffn_layers") == "3"


def test_qwen3_4b_pdaf_script_opts_out_of_canonical_guard_tables(
    tmp_path: Path,
) -> None:
    argv = _capture_cli(
        tmp_path,
        "offline/qwen3_4b_pd_af.sh",
        env_overrides={"OUT_DIR": (tmp_path / "out").as_posix()},
    )
    assert _option_value(
        argv,
        "--random_forrest_execution_time_predictor_config_kernel_gap_input_file",
    ) == ""
    assert _option_value(
        argv,
        "--random_forrest_execution_time_predictor_config_cpu_overhead_input_file",
    ) == ""


def test_run_pdaf_build_command_keeps_guard_opt_outs_and_stream0() -> None:
    runner = _load_pdaf_runner()
    exp = runner.Experiment(
        name="unit", stage="core", p_rep=1, p_tp=8, d_rep=1, d_tp=8
    )
    argv = runner.build_command(exp)
    assert _option_value(
        argv,
        "--random_forrest_execution_time_predictor_config_kernel_gap_input_file",
    ) == ""
    assert _option_value(
        argv,
        "--random_forrest_execution_time_predictor_config_cpu_overhead_input_file",
    ) == ""

    stream0 = runner.Experiment(
        name="unit-stream0",
        stage="core",
        p_rep=1,
        p_tp=8,
        d_rep=1,
        d_tp=8,
        weight_stream_layers=0,
    )
    argv0 = runner.build_command(stream0)
    assert _option_value(
        argv0,
        "--random_forrest_execution_time_predictor_config_cpu_overhead_kernel_only_input_file",
    ).endswith("cpu_overheads_kernel_only_stream0.csv")


def test_qwen3_4b_pdaf_allows_attention_replica_overrides(tmp_path: Path) -> None:
    argv = _capture_cli(
        tmp_path,
        "offline/qwen3_4b_pd_af.sh",
        env_overrides={
            "OUT_DIR": (tmp_path / "out").as_posix(),
            "PREFILL_REPLICAS": "2",
            "PREFILL_TP": "2",
            "DECODE_ATTN_REPLICAS": "4",
            "DECODE_ATTN_TP": "1",
        },
    )

    assert _option_value(argv, "--cluster_config_prefill_cluster_num_replicas") == "2"
    assert _option_value(argv, "--cluster_config_prefill_replica_config_attn_tensor_parallel_size") == "2"
    assert _option_value(argv, "--cluster_config_decode_attn_cluster_num_replicas") == "4"
    assert _option_value(argv, "--cluster_config_decode_attn_replica_config_attn_tensor_parallel_size") == "1"


def test_qwen3_4b_pdaf_normalizes_leading_zero_topology_overrides(
    tmp_path: Path,
) -> None:
    argv = _capture_cli(
        tmp_path,
        "offline/qwen3_4b_pd_af.sh",
        env_overrides={
            "OUT_DIR": (tmp_path / "out").as_posix(),
            "PREFILL_TP": "08",
            "DECODE_ATTN_TP": "012",
        },
    )
    assert _option_value(argv, "--cluster_config_prefill_replica_config_attn_tensor_parallel_size") == "8"
    assert _option_value(argv, "--cluster_config_decode_attn_replica_config_attn_tensor_parallel_size") == "12"


def test_qwen3_4b_pdaf_rejects_non_decimal_topology_override(
    tmp_path: Path,
) -> None:
    env = os.environ.copy()
    env.update(
        {
            "PYTHON_BIN": "/bin/true",
            "OUT_DIR": (tmp_path / "out").as_posix(),
            "PREFILL_TP": "08x",
        }
    )
    result = subprocess.run(
        ["bash", str(EXAMPLES_ROOT / "offline/qwen3_4b_pd_af.sh")],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode != 0
    assert "PREFILL_TP must be a positive decimal integer" in result.stderr


def test_qwen3_4b_pdaf_uses_host_bounce_m2n_segment(tmp_path: Path) -> None:
    argv = _capture_cli(
        tmp_path,
        "offline/qwen3_4b_pd_af.sh",
        env_overrides={"OUT_DIR": (tmp_path / "out").as_posix()},
    )

    assert _option_value(
        argv, "--analytical_m2_n_transfer_config_p2p_protocol"
    ) == "host_bounce"
    assert _option_value(
        argv, "--analytical_m2_n_transfer_config_memory_bandwidth_gbps"
    ) == "144.0"


def test_qwen3_4b_pdaf_hpp2_allreduce_link_switch(tmp_path: Path) -> None:
    default_argv = _capture_cli(
        tmp_path,
        "offline/qwen3_4b_pd_af.sh",
        env_overrides={"OUT_DIR": (tmp_path / "out").as_posix()},
    )
    assert _option_value(
        default_argv,
        "--cluster_config_decode_ffn_cc_backend_config_intra_node_bandwidth_gbps",
    ) == "2128.0"
    assert _option_value(
        default_argv,
        "--cluster_config_decode_ffn_cc_backend_config_network_bandwidth_gbps",
    ) == "144.0"

    superlink_argv = _capture_cli(
        tmp_path,
        "offline/qwen3_4b_pd_af.sh",
        env_overrides={
            "OUT_DIR": (tmp_path / "out").as_posix(),
            "HPP2_ALLREDUCE_LINK": "superlink",
        },
    )
    assert _option_value(
        superlink_argv,
        "--cluster_config_decode_ffn_cc_backend_config_intra_node_bandwidth_gbps",
    ) == "144.0"
    assert _option_value(
        superlink_argv,
        "--cluster_config_decode_ffn_cc_backend_config_network_bandwidth_gbps",
    ) == "144.0"


def test_qwen3_4b_default_uses_burst_arrivals(tmp_path: Path) -> None:
    argv = _capture_cli(
        tmp_path,
        "offline/qwen3_4b_pd_af.sh",
        env_overrides={"OUT_DIR": (tmp_path / "out").as_posix(), "QPS": "5"},
    )
    assert _option_value(argv, "--interval_generator_config_type") == "static"
    assert "--poisson_request_interval_generator_config_qps" not in argv
    assert "--offline_use_generated_request_arrivals" not in argv


def test_qwen3_4b_accepts_poisson_arrivals(tmp_path: Path) -> None:
    argv = _capture_cli(
        tmp_path,
        "offline/qwen3_4b_pd_af.sh",
        env_overrides={
            "OUT_DIR": (tmp_path / "out").as_posix(),
            "ARRIVAL_PATTERN": "poisson",
            "QPS": "5",
        },
    )
    assert _option_value(argv, "--interval_generator_config_type") == "poisson"
    assert _option_value(argv, "--poisson_request_interval_generator_config_qps") == "5"
    assert "--offline_use_generated_request_arrivals" in argv


def test_qwen3_4b_af_microbatch_defaults_and_overrides(tmp_path: Path) -> None:
    default_argv = _capture_cli(
        tmp_path,
        "offline/qwen3_4b_pd_af.sh",
        env_overrides={"OUT_DIR": (tmp_path / "out_default").as_posix()},
    )
    assert _option_value(
        default_argv, "--cluster_config_decode_attn_af_pipeline_num_micro_batch"
    ) == "1"
    assert _option_value(
        default_argv, "--cluster_config_decode_ffn_af_pipeline_num_micro_batch"
    ) == "1"
    assert _option_value(
        default_argv, "--cluster_config_decode_attn_micro_batch_size"
    ) == "8"

    af2_argv = _capture_cli(
        tmp_path,
        "offline/qwen3_4b_pd_af.sh",
        env_overrides={
            "OUT_DIR": (tmp_path / "out_af2").as_posix(),
            "AF_MICRO_BATCH": "2",
            "DECODE_ATTN_MICRO_BATCH_SIZE": "32",
        },
    )
    assert _option_value(
        af2_argv, "--cluster_config_decode_attn_af_pipeline_num_micro_batch"
    ) == "2"
    assert _option_value(
        af2_argv, "--cluster_config_decode_ffn_af_pipeline_num_micro_batch"
    ) == "2"
    assert _option_value(
        af2_argv, "--cluster_config_decode_attn_micro_batch_size"
    ) == "32"


def test_qwen3_4b_defaults_to_stream2_with_binary_170_mib_and_10_mib_overhead(
    tmp_path: Path,
) -> None:
    argv = _capture_cli(
        tmp_path,
        "offline/qwen3_4b_pd_af.sh",
        env_overrides={"OUT_DIR": (tmp_path / "out").as_posix()},
    )
    assert _option_value(argv, "--cluster_config_decode_ffn_replica_config_streamed_ffn_layers") == "2"
    assert _option_value(argv, "--cluster_config_decode_ffn_replica_config_usable_memory_mb") == "170"
    assert _option_value(argv, "--cluster_config_decode_ffn_replica_config_planning_overhead_mb") == "10"


@pytest.mark.parametrize(
    ("stream_layers", "extra_env"),
    [
        ("0", {}),
        ("1", {}),
        ("0", {"HPP2_USABLE_MEMORY_MB": "170.0", "HPP2_PLANNING_OVERHEAD_MB": "10.0"}),
        ("0", {"HPP2_USABLE_MEMORY_MB": "169", "HPP2_PLANNING_OVERHEAD_MB": "10"}),
        ("0", {"HPP2_USABLE_MEMORY_MB": "180", "HPP2_PLANNING_OVERHEAD_MB": "20"}),
    ],
)
def test_qwen3_4b_rejects_infeasible_stream_layers_by_default(
    tmp_path: Path, stream_layers: str, extra_env: dict[str, str]
) -> None:
    env = os.environ.copy()
    env.update(
        {
            "OUT_DIR": (tmp_path / "out").as_posix(),
            "WEIGHT_STREAM_LAYERS": stream_layers,
            **extra_env,
        }
    )
    result = subprocess.run(
        ["bash", str(EXAMPLES_ROOT / "offline/qwen3_4b_pd_af.sh")],
        cwd=REPO_ROOT, env=env, check=False, capture_output=True, text=True, timeout=30,
    )
    assert result.returncode != 0
    assert "ERROR:" in result.stderr
    assert "WARNING:" not in result.stderr
    assert "WEIGHT_STREAM_LAYERS=2" in result.stderr


def test_qwen3_4b_allows_diagnostic_override_for_stream0_with_warning(
    tmp_path: Path,
) -> None:
    capture_path = tmp_path / "diag.argv"
    fake_python = tmp_path / "capture_python.sh"
    fake_python.write_bytes(b"#!/bin/bash\nprintf '%s\\n' \"$@\" > \"$CAPTURE_PATH\"\n")
    fake_python.chmod(0o755)
    env = os.environ.copy()
    env.update(
        {
            "CAPTURE_PATH": capture_path.as_posix(),
            "PYTHON_BIN": fake_python.as_posix(),
            "OUT_DIR": (tmp_path / "out").as_posix(),
            "WEIGHT_STREAM_LAYERS": "0",
            "HPP2_USABLE_MEMORY_MB": "192",
            "HPP2_PLANNING_OVERHEAD_MB": "0",
        }
    )
    result = subprocess.run(
        ["bash", str(EXAMPLES_ROOT / "offline/qwen3_4b_pd_af.sh")],
        cwd=REPO_ROOT, env=env, check=False, capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "WARNING:" in result.stderr
    argv = capture_path.read_text(encoding="utf-8").splitlines()
    assert _option_value(argv, "--cluster_config_decode_ffn_replica_config_usable_memory_mb") == "192"
    assert _option_value(argv, "--cluster_config_decode_ffn_replica_config_planning_overhead_mb") == "0"
    assert _option_value(
        argv,
        "--random_forrest_execution_time_predictor_config_cpu_overhead_kernel_only_input_file",
    ).endswith("cpu_overheads_kernel_only_stream0.csv")


@pytest.mark.parametrize(
    "extra_env",
    [
        {"HPP2_USABLE_MEMORY_MB": "200"},
        {"HPP2_USABLE_MEMORY_MB": "abc"},
        {"HPP2_PLANNING_OVERHEAD_MB": "170"},
    ],
)
def test_qwen3_4b_reports_clear_error_for_invalid_sram_budget_env(
    tmp_path: Path, extra_env: dict[str, str]
) -> None:
    env = {
        **os.environ,
        "OUT_DIR": (tmp_path / "out").as_posix(),
        "WEIGHT_STREAM_LAYERS": "0",
        **extra_env,
    }
    result = subprocess.run(
        ["bash", str(EXAMPLES_ROOT / "offline/qwen3_4b_pd_af.sh")],
        cwd=REPO_ROOT, env=env, check=False, capture_output=True, text=True, timeout=30,
    )
    assert result.returncode != 0
    assert "Invalid HPP2 SRAM budget" in result.stderr
    assert "requires 160.31 MiB" not in result.stderr


def test_qwen3_4b_handles_trailing_cli_decode_ffn_overrides(tmp_path: Path) -> None:
    # Trailing streamed_ffn_layers override is rejected to avoid CPU-overhead table mismatch.
    env = {**os.environ, "OUT_DIR": (tmp_path / "out").as_posix()}
    bad = subprocess.run(
        [
            "bash",
            str(EXAMPLES_ROOT / "offline/qwen3_4b_pd_af.sh"),
            "--cluster_config_decode_ffn_replica_config_streamed_ffn_layers",
            "3",
        ],
        cwd=REPO_ROOT, env=env, check=False, capture_output=True, text=True, timeout=30,
    )
    assert bad.returncode != 0
    assert "WEIGHT_STREAM_LAYERS" in bad.stderr

    # Trailing decode-FFN usable budget override defers validation to MemoryPlanner.
    capture_path = tmp_path / "cli_override.argv"
    fake_python = tmp_path / "capture_python.sh"
    fake_python.write_bytes(b"#!/bin/bash\nprintf '%s\\n' \"$@\" > \"$CAPTURE_PATH\"\n")
    fake_python.chmod(0o755)
    override_env = {
        **env,
        "CAPTURE_PATH": capture_path.as_posix(),
        "PYTHON_BIN": fake_python.as_posix(),
        "WEIGHT_STREAM_LAYERS": "0",
    }
    ok = subprocess.run(
        [
            "bash",
            str(EXAMPLES_ROOT / "offline/qwen3_4b_pd_af.sh"),
            "--cluster_config_decode_ffn_replica_config_usable_memory_mb",
            "180",
        ],
        cwd=REPO_ROOT, env=override_env, check=False, capture_output=True, text=True, timeout=30,
    )
    assert ok.returncode == 0, ok.stdout + ok.stderr
    assert "Deferring" in ok.stderr
    argv = capture_path.read_text(encoding="utf-8").splitlines()
    assert argv[-2:] == [
        "--cluster_config_decode_ffn_replica_config_usable_memory_mb",
        "180",
    ]


def test_qwen3_4b_uses_kv_lut_and_placement_guards(tmp_path: Path) -> None:
    argv = _capture_cli(tmp_path, "offline/qwen3_4b_pd_af.sh", env_overrides={"OUT_DIR": (tmp_path / "out").as_posix()})
    assert _option_value(argv, "--analytical_kv_cache_transfer_config_pd_placement") == "auto"
    assert _option_value(argv, "--analytical_kv_cache_transfer_config_lut_path").endswith("kv_cache_transfer_lut.csv")
    assert "--analytical_kv_cache_transfer_config_network_bandwidth_gbps" not in argv
    assert "--analytical_kv_cache_transfer_config_network_latency_ms" not in argv

    # 16-card same_node fails fast without override
    env = {**os.environ, "OUT_DIR": (tmp_path / "fail").as_posix(), "KV_PD_PLACEMENT": "same_node"}
    res = subprocess.run(
        ["bash", str(EXAMPLES_ROOT / "offline/qwen3_4b_pd_af.sh")],
        cwd=REPO_ROOT, env=env, check=False, capture_output=True, text=True, timeout=30,
    )
    assert res.returncode != 0 and "KV_ALLOW_INFEASIBLE_PLACEMENT=1" in res.stderr

    # Explicit override passes sensitivity flag; 8-card topology accepts same_node cleanly
    argv_sens = _capture_cli(
        tmp_path, "offline/qwen3_4b_pd_af.sh",
        env_overrides={
            "OUT_DIR": (tmp_path / "sens").as_posix(),
            "KV_PD_PLACEMENT": "same_node",
            "KV_ALLOW_INFEASIBLE_PLACEMENT": "1",
            "KV_EXTRA_LATENCY_MS": "0.02",
        },
    )
    assert "--analytical_kv_cache_transfer_config_allow_infeasible_placement_override" in argv_sens
    assert _option_value(argv_sens, "--analytical_kv_cache_transfer_config_extra_latency_ms") == "0.02"

    argv_8g = _capture_cli(
        tmp_path, "offline/qwen3_4b_pd_af.sh",
        env_overrides={
            "OUT_DIR": (tmp_path / "g8").as_posix(),
            "PREFILL_REPLICAS": "2", "PREFILL_TP": "2",
            "DECODE_ATTN_REPLICAS": "2", "DECODE_ATTN_TP": "2",
            "KV_PD_PLACEMENT": "same_node",
        },
    )
    assert _option_value(argv_8g, "--cluster_config_prefill_cluster_num_replicas") == "2"
    assert "--analytical_kv_cache_transfer_config_allow_infeasible_placement_override" not in argv_8g

    # Clearing KV_LUT_PATH omits --lut_path and does not require default LUT in REQUIRED
    argv_manual = _capture_cli(
        tmp_path, "offline/qwen3_4b_pd_af.sh",
        env_overrides={"OUT_DIR": (tmp_path / "manual").as_posix(), "KV_LUT_PATH": ""},
    )
    assert "--analytical_kv_cache_transfer_config_lut_path" not in argv_manual


def test_qwen3_4b_uses_role_specific_scheduler_flags_and_no_dead_top_level_vllm_v1_flags(
    tmp_path: Path,
) -> None:
    banner_out: list[str] = []
    argv = _capture_cli(
        tmp_path,
        "offline/qwen3_4b_pd_af.sh",
        env_overrides={"OUT_DIR": (tmp_path / "out_default").as_posix()},
        stdout_out=banner_out,
    )
    assert "PREFILL=vllm_v1 (max_tokens=8192," in banner_out[0]
    assert "DECODE_ATTN=vllm_v1 (max_tokens=8192," in banner_out[0]

    assert _option_value(argv, "--cluster_config_prefill_replica_scheduler_config_max_tokens_in_batch") == "8192"
    assert _option_value(argv, "--cluster_config_decode_attn_replica_scheduler_config_max_tokens_in_batch") == "8192"
    assert _option_value(argv, "--cluster_config_prefill_replica_scheduler_config_long_prefill_token_threshold") == "0"
    assert "--cluster_config_prefill_replica_scheduler_config_enable_chunked_prefill" in argv
    assert _option_value(argv, "--cluster_config_prefill_replica_scheduler_config_block_size") == "16"
    assert _option_value(argv, "--cluster_config_prefill_replica_scheduler_config_num_blocks") == "4096"
    assert _option_value(argv, "--cluster_config_decode_attn_replica_scheduler_config_block_size") == "16"
    assert _option_value(argv, "--cluster_config_decode_attn_replica_scheduler_config_num_blocks") == "4096"
    assert [a for a in argv if a.startswith(("--vllm_v1_scheduler_config_", "--no-vllm_v1_scheduler_config_"))] == []

    argv_override = _capture_cli(
        tmp_path,
        "offline/qwen3_4b_pd_af.sh",
        env_overrides={
            "OUT_DIR": (tmp_path / "out_override").as_posix(),
            "MAX_TOKENS_IN_BATCH": "16384",
            "PREFILL_MAX_TOKENS_IN_BATCH": "4096",
            "PREFILL_ENABLE_CHUNKED_PREFILL": "false",
            "NUM_BLOCKS": "0",
        },
    )
    assert _option_value(argv_override, "--cluster_config_prefill_replica_scheduler_config_max_tokens_in_batch") == "4096"
    assert _option_value(argv_override, "--cluster_config_decode_attn_replica_scheduler_config_max_tokens_in_batch") == "16384"
    assert "--no-cluster_config_prefill_replica_scheduler_config_enable_chunked_prefill" in argv_override
    assert _option_value(argv_override, "--cluster_config_prefill_replica_scheduler_config_num_blocks") == "0"
    assert _option_value(argv_override, "--cluster_config_decode_attn_replica_scheduler_config_num_blocks") == "0"

    bad = subprocess.run(
        ["bash", str(EXAMPLES_ROOT / "offline/qwen3_4b_pd_af.sh")],
        cwd=REPO_ROOT,
        env={
            **os.environ,
            "OUT_DIR": (tmp_path / "out_bad").as_posix(),
            "PREFILL_ENABLE_CHUNKED_PREFILL": "false",
            "PREFILL_LONG_PREFILL_TOKEN_THRESHOLD": "64",
        },
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert bad.returncode != 0 and "requires PREFILL_ENABLE_CHUNKED_PREFILL=true" in bad.stderr
