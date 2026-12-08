"""HPP2/SOL profiling-time attainment scaling.

The HPP2 compute, all-reduce and weight-stream tables are SOL estimates.  An
experiment can lower the practical attainment (SOL time / measured time) by
scaling those tables before predictor training.  H200 and KV tables are
measured and are deliberately not touched; M2N is priced by its analytical
bandwidth in the experiment.  Host CPU-overhead is not an SOL time, so it is
held fixed unless the caller explicitly opts in.
"""

from __future__ import annotations

import math

import pandas as pd


def is_hpp2_sol_table(file_path: str) -> bool:
    normalized = str(file_path).replace("\\", "/").lower()
    if "a2f_h200_to_hpp2" in normalized:
        return False
    return "/hpp2" in normalized or normalized.startswith("hpp2")


def validate_sol_attainment(value: float) -> float:
    attainment = float(value)
    if not math.isfinite(attainment) or attainment <= 0.0:
        raise ValueError(
            f"sol_attainment must be finite and > 0, got {attainment!r}"
        )
    return attainment


def apply_hpp2_sol_attainment(
    df: pd.DataFrame,
    file_path: str,
    attainment: float,
    include_cpu_overhead: bool = False,
) -> pd.DataFrame:
    """Multiply HPP2 SOL time columns by ``1 / attainment``.

    Host CPU-overhead columns are not SOL times and stay fixed by default.
    Set ``include_cpu_overhead=True`` for a full-stack sensitivity run.
    """
    attainment = validate_sol_attainment(attainment)
    if not is_hpp2_sol_table(file_path) or attainment == 1.0:
        return df
    time_scale = 1.0 / attainment
    for column in df.columns:
        lower = str(column).lower()
        stat = lower.rsplit(".", 1)[-1] if "." in lower else ""
        is_time_stat = lower.startswith("time_stats.") and stat in {
            "min",
            "max",
            "mean",
            "median",
            "std",
        }
        is_cpu_time = include_cpu_overhead and lower.startswith(
            (
                "schedule_",
                "prepare_inputs_",
                "process_model_outputs_",
                "sampler_",
                "ray_comm_",
            )
        ) and lower.endswith(("_mean", "_median"))
        if not (is_time_stat or is_cpu_time):
            continue
        numeric = pd.to_numeric(df[column], errors="coerce")
        df[column] = numeric * time_scale
    return df