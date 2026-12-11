"""Canonical/archive profile selection for the Qwen3-4B PD replay."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
RUN_PD = REPO_ROOT / "examples" / "run_experiments" / "qwen3_4b_h200_hpp2" / "pd" / "run_pd.py"
DATA = REPO_ROOT / "examples" / "run_experiments" / "qwen3_4b_h200_hpp2" / "inputs"
INPUT_FLAGS = (
    "random_forrest_execution_time_predictor_config_kernel_gap_input_file",
    "random_forrest_execution_time_predictor_config_linear_op_kernel_only_input_file",
    "random_forrest_execution_time_predictor_config_cpu_overhead_input_file",
    "random_forrest_execution_time_predictor_config_cpu_overhead_kernel_only_input_file",
)


def _prepare(tmp_path: Path, source: str) -> dict[str, object]:
    output = tmp_path / source
    subprocess.run(
        [
            sys.executable,
            str(RUN_PD),
            "--data",
            str(DATA),
            "--output",
            str(output),
            "--run-id",
            "PD-B16-R01",
            "--profile-source",
            source,
            "--prepare-only",
        ],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads((output / "PD-B16-R01" / "command.json").read_text(encoding="utf-8"))


def _flag_value(command: dict[str, object], name: str) -> str:
    flags = command["frontier_flags"]
    assert isinstance(flags, list)
    return flags[flags.index(f"--{name}") + 1]


@pytest.mark.parametrize(
    ("source", "expected_fragment"),
    (("canonical", "data/profiling/"), ("archive", "inputs/profiles/")),
)
def test_pd_profile_source_selects_the_expected_inputs(
    tmp_path: Path, source: str, expected_fragment: str
) -> None:
    command = _prepare(tmp_path, source)
    assert command["profile_source"] == source
    for name in INPUT_FLAGS:
        value = _flag_value(command, name)
        normalized = value.replace("\\", "/")
        assert expected_fragment in normalized, (name, value)
