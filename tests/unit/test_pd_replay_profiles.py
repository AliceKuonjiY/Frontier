"""Regression tests for the Qwen3-4B PD replay profile-source switch."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
RUNNER_PATH = (
    REPO_ROOT
    / "examples"
    / "run_experiments"
    / "qwen3_4b_h200_hpp2"
    / "pd"
    / "run_pd.py"
)
_SPEC = importlib.util.spec_from_file_location("qwen3_4b_pd_replay", RUNNER_PATH)
assert _SPEC and _SPEC.loader
runner = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(runner)


def _flag_value(flags: list[str], name: str) -> str:
    return flags[flags.index(name) + 1]


def test_prepare_selects_canonical_and_archive_tables(tmp_path: Path) -> None:
    data = tmp_path / "data"
    profiles = data / "profiles"
    profiles.mkdir(parents=True)
    for name in (
        "kernel_gap.csv",
        "linear_op_kernel_only.csv",
        "cpu_overheads.csv",
        "cpu_overheads_kernel_only.csv",
    ):
        (profiles / name).write_text("header\n", encoding="utf-8")

    row = {
        "arrival_offset_ms": "0",
        "prompt_tokens": "512",
        "output_tokens": "64",
        "request_seq": "1",
        "prefill_replica": "P-0",
        "decode_replica": "D-0",
    }

    for source in ("canonical", "archive"):
        folder = tmp_path / source / "PD-B16-R01"
        runner.prepare(folder, [row], data, 1, REPO_ROOT, source)
        manifest = json.loads(
            (folder / "command.json").read_text(encoding="utf-8")
        )
        assert manifest["profile_source"] == source
        flags = manifest["frontier_flags"]
        linear = Path(
            _flag_value(
                flags,
                "--random_forrest_execution_time_predictor_config_linear_op_kernel_only_input_file",
            )
        ).as_posix()
        cpu = Path(
            _flag_value(
                flags,
                "--random_forrest_execution_time_predictor_config_cpu_overhead_kernel_only_input_file",
            )
        ).as_posix()
        if source == "canonical":
            assert "/data/profiling/" in linear
            assert "/inputs/profiles/" not in linear
            assert "/data/profiling/" in cpu
        else:
            assert str(profiles.resolve()).replace("\\", "/") in linear
            assert str(profiles.resolve()).replace("\\", "/") in cpu
