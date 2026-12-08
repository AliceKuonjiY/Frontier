"""Tests for HPP2 SOL-attainment table scaling."""

from __future__ import annotations

import pandas as pd
import pytest

from frontier.execution_time_predictor.profiling_dataframe_loaders import (
    ProfilingDataFrameLoaders,
)
from frontier.execution_time_predictor.sol_attainment import (
    apply_hpp2_sol_attainment,
    is_hpp2_sol_table,
    validate_sol_attainment,
)


@pytest.fixture()
def frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "time_stats.mlp_up_proj.median": [10.0],
            "time_stats.mlp_up_proj.mean": [10.0],
            "time_stats.mlp_up_proj.std": [1.0],
            "prepare_inputs_e2e_median": [2.0],
            "schedule_median": [0.0],
            "tensor_parallel_degree": [16],
        }
    )


def test_hpp2_path_detection() -> None:
    assert is_hpp2_sol_table("data/profiling/compute/hpp2/Qwen3-4B/linear_op.csv")
    assert is_hpp2_sol_table("data/profiling/cpu_overhead/hpp2_16rank/M/cpu.csv")
    assert not is_hpp2_sol_table("data/profiling/compute/h200/Qwen3-4B/linear_op.csv")
    assert not is_hpp2_sol_table(
        "data/profiling/network/a2f_h200_to_hpp2/m2n_transfer_lut.csv"
    )


def test_scale_doubles_hpp2_time_columns(frame: pd.DataFrame) -> None:
    scaled = apply_hpp2_sol_attainment(
        frame.copy(),
        "data/profiling/compute/hpp2/Qwen3-4B/linear_op_kernel_only.csv",
        0.5,
    )
    assert scaled["time_stats.mlp_up_proj.median"].iloc[0] == pytest.approx(20.0)
    assert scaled["time_stats.mlp_up_proj.mean"].iloc[0] == pytest.approx(20.0)
    assert scaled["time_stats.mlp_up_proj.std"].iloc[0] == pytest.approx(2.0)
    # Host CPU overhead is not an SOL time and stays fixed by default.
    assert scaled["prepare_inputs_e2e_median"].iloc[0] == pytest.approx(2.0)
    assert scaled["schedule_median"].iloc[0] == 0.0
    assert scaled["tensor_parallel_degree"].iloc[0] == 16


def test_cpu_overhead_scaling_is_opt_in(frame: pd.DataFrame) -> None:
    scaled = apply_hpp2_sol_attainment(
        frame.copy(),
        "data/profiling/cpu_overhead/hpp2_16rank/Qwen3-4B/cpu_overheads_kernel_only.csv",
        0.5,
        include_cpu_overhead=True,
    )
    assert scaled["prepare_inputs_e2e_median"].iloc[0] == pytest.approx(4.0)


def test_h200_and_m2n_tables_are_unchanged(frame: pd.DataFrame) -> None:
    for path in (
        "data/profiling/compute/h200/Qwen3-4B/linear_op.csv",
        "data/profiling/network/a2f_h200_to_hpp2/m2n_transfer_lut.csv",
    ):
        unchanged = apply_hpp2_sol_attainment(frame.copy(), path, 0.5)
        pd.testing.assert_frame_equal(unchanged, frame)


def test_attainment_validation() -> None:
    assert validate_sol_attainment(1.0) == 1.0
    with pytest.raises(ValueError):
        validate_sol_attainment(0.0)
    with pytest.raises(ValueError):
        validate_sol_attainment(float("nan"))

def test_manager_loader_applies_attainment(tmp_path) -> None:
    hpp2_dir = tmp_path / "hpp2"
    hpp2_dir.mkdir()
    csv_path = hpp2_dir / "linear_op_kernel_only.csv"
    pd.DataFrame({"time_stats.mlp_up_proj.median": [10.0]}).to_csv(
        csv_path, index=False
    )

    loader = ProfilingDataFrameLoaders()
    loader._sol_attainment = 0.5
    scaled = loader._read_profile_csv(str(csv_path))
    assert scaled["time_stats.mlp_up_proj.median"].iloc[0] == pytest.approx(20.0)
