"""Vary HPP2 host/card PCIe costs while keeping the DA/DF network fixed."""

from collections import Counter
import math
import shutil

from metrics import json_lines, read_rows, write_rows


PCIE_RATES_GB_S = (9, 18, 24, 36)
BASE_PCIE_GB_S = 18
NETWORK_GB_S = 18
STREAM_PROFILE = "cpu_overheads_kernel_only_stream2.csv"


def make_pcie_profile(repo, folder, rate):
    """Scale only the TP16 input activation + two streamed weights and output activation."""
    source = repo / "data/profiling/cpu_overhead"
    suffix = "hpp2_16rank/Qwen3-4B"
    rows = read_rows(source / suffix / STREAM_PROFILE)
    single_token_ms = None
    for row in rows:
        if row["tensor_parallel_degree"] != "16":
            continue
        if (row["prepare_inputs_e2e_source"] != "estimated_hostbounce_pcie_plus_weight_stream_2_layers_per_step_div_36"
                or row["process_model_outputs_source"] != "estimated_hostbounce_pcie"):
            raise ValueError("The TP16 profile must price only PCIe activation and weight copies in prepare/process.")
        for op in ("prepare_inputs_e2e", "process_model_outputs"):
            for stat in ("mean", "median"):
                key = f"{op}_{stat}"
                row[key] = format(float(row[key]) * BASE_PCIE_GB_S / rate, ".13g")
            row[f"{op}_source"] += f"_scenario_{rate}GBps"
        if row["batch_size"] == "1" and row["num_decode_tokens"] == "1":
            single_token_ms = (float(row["prepare_inputs_e2e_median"]), float(row["process_model_outputs_median"]))
    if single_token_ms is None:
        raise ValueError("Missing TP16 single-token row in the HPP2 CPU overhead profile")

    profiles = folder / "profiles"
    dest = profiles / suffix / STREAM_PROFILE
    dest.parent.mkdir(parents=True)
    write_rows(dest, rows)
    # Any H200 stream2 profile used by Prefill/DA must still resolve unchanged.
    h200 = source / "h200_dgx/Qwen3-4B" / STREAM_PROFILE
    if h200.is_file():
        h200_copy = profiles / h200.relative_to(source)
        h200_copy.parent.mkdir(parents=True)
        shutil.copyfile(h200, h200_copy)
    return profiles / "{NETWORK_DEVICE}/{MODEL}" / STREAM_PROFILE, single_token_ms


def audit_pcie(folder, summary, rate, single_token_ms):
    transfer_path, = folder.rglob("frontier_transfer_ledger.jsonl")
    volume = Counter()
    for row in json_lines(transfer_path):
        if row["transfer_kind"] == "m2n":
            volume[row["pipeline_stage"]] += row["bytes"]
    stage_path, = folder.rglob("frontier_stage_batch_ledger.jsonl")
    work = batches = checks = 0
    for row in json_lines(stage_path):
        if row["cluster_type"] != "DECODE_FFN":
            continue
        width = sum(row["request_num_tokens"])
        work += width
        batches += 1
        if width == 1:
            costs = row["execution_time"]["component_ledger_ms"]
            for key, expected in zip(("prepare_inputs_e2e_time", "process_model_outputs_time"), single_token_ms):
                if not math.isclose(costs[key], expected, abs_tol=1e-8):
                    raise ValueError(f"{folder}: {key} = {costs[key]} ms, expected {expected} ms")
            checks += 1
    # First token at Prefill; each remaining token visits 36 FFN layers.
    expected_work = (summary["output_tokens"] - summary["batch_requests"]) * 36
    if not checks or work != expected_work or volume["attn_to_ffn"] != volume["ffn_to_attn"]:
        raise ValueError(f"Inconsistent FFN workload or DA/DF bytes in {folder}")
    summary.update(
        hpp2_pcie_GB_s=rate if rate is not None else "", da_df_network_GB_s=NETWORK_GB_S,
        engine_elapsed_ms=1000 * summary["output_tokens"] / summary["output_tps"],
        attn_to_ffn_bytes=volume["attn_to_ffn"], ffn_to_attn_bytes=volume["ffn_to_attn"],
        ffn_token_layers=work, ffn_stage_events=batches, one_token_batches_verified=checks,
    )
    write_rows(folder / "round_summary.csv", [summary])


def summarize_pcie(output, control, scenarios):
    rows = []
    for point in scenarios:
        if point["attn_to_ffn_bytes"] != control["attn_to_ffn_bytes"]:
            raise ValueError("DA/DF byte volume differs between the PCIe scenario and control")
        rows.append({
            "run_id": point["run_id"], "hpp2_pcie_GB_s": point["hpp2_pcie_GB_s"],
            "da_df_network_GB_s": NETWORK_GB_S, "h200_output_tps": control["output_tps"],
            "hpp2_output_tps": point["output_tps"],
            "gain_vs_h200_pct": 100 * (point["output_tps"] / control["output_tps"] - 1),
            "h200_elapsed_ms": control["engine_elapsed_ms"], "hpp2_elapsed_ms": point["engine_elapsed_ms"],
            "attn_to_ffn_bytes": point["attn_to_ffn_bytes"], "ffn_to_attn_bytes": point["ffn_to_attn_bytes"],
        })
    write_rows(output / "pcie_sweep.csv", rows)
    write_rows(output / "pcie_rounds.csv", [control, *scenarios])
