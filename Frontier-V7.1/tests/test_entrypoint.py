"""Public CLI contract from a working directory outside of the source tree."""
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

RUN = Path(__file__).resolve().parents[1] / "run.py"


def invoke(cwd, *args, status=0):
    env = dict(os.environ, PYTHONPATH="")
    proc = subprocess.run(
        [sys.executable, "-B", "-S", "-X", "utf8", str(RUN), *args],
        cwd=cwd, env=env, capture_output=True, encoding="utf8", timeout=60,
    )
    assert proc.returncode == status, (proc.stdout, proc.stderr)
    return proc.stdout


def test_version(tmp_path):
    assert invoke(tmp_path, "--version").strip() == "Frontier V7.1"


@pytest.mark.parametrize("device,split,expected", [
    ("h200", ("4", "8", "4"), 14359.712610165918),
    ("hpp2", ("4", "4", "8"), 12672.867459310952),
])
def test_case_from_unrelated_directory(tmp_path, device, split, expected):
    output = invoke(tmp_path, "case", "--af16", *split, "--ffn-device", device, "--batch", "128")
    assert json.loads(output)["metrics"]["tps"] == pytest.approx(expected, abs=1e-7)


def test_case_preserves_prior_output(tmp_path):
    original = tmp_path / "saved.json"
    original.write_bytes(b"{}")
    invoke(tmp_path, "case", "--af16", "4", "4", "8", "--ffn-device", "hpp2",
           "--batch", "1", "--output", original.name, status=2)
    assert original.read_bytes() == b"{}"


def test_paired_burst_export(tmp_path):
    args = ["concurrency", "--split", "4", "4", "8", "--counts", "1", "8", "--output", "run"]
    invoke(tmp_path, *args)
    dest = tmp_path / "run"
    spec = json.loads((dest / "scenario.json").read_bytes())
    assert spec["splits"] == {"h200": [[4, 4, 8]], "hpp2": [[4, 4, 8]]}
    assert spec["concurrency"] == [1, 8]
    saved = (dest / "points.csv").read_bytes()
    rows = csv.DictReader(saved.decode("utf-8-sig").splitlines())
    assert sorted((r["group"], int(r["c"])) for r in rows) == [
        ("h200", 1), ("h200", 8), ("hpp2", 1), ("hpp2", 8)
    ]
    invoke(tmp_path, *args, status=2)
    assert (dest / "points.csv").read_bytes() == saved
