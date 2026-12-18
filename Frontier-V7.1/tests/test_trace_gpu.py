"""Regression tests for the Qwen3-4B 512/64 H200 GPU service model."""
import json
import math
from pathlib import Path

import pytest

from frontier.performance.gpu import gpu_ms


@pytest.fixture(scope="module")
def profile():
    path = Path(__file__).resolve().parents[1] / "data/profiles/gpu_profile.json"
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("tp", (1, 2, 4, 8))
@pytest.mark.parametrize(
    "prefill,decode",
    [(0, n) for n in (1, 2, 4, 8, 9, 16, 32, 63, 64, 128)]
    + [(512, 0), (2048, 0), (4096, 0), (512, 1), (3584, 8), (4095, 1)],
)
def test_matrix(profile, tp, prefill, decode):
    gpu = gpu_ms(profile, tp, prefill, decode)
    assert math.isfinite(gpu) and gpu > 0
    assert gpu_ms(profile, tp, prefill, decode) == gpu


@pytest.mark.parametrize("tp", (1, 2, 4, 8))
def test_mode_and_padding(profile, tp):
    assert gpu_ms(profile, tp, 0, 0) == 0
    assert gpu_ms(profile, tp, 0, 7) == gpu_ms(profile, tp, 0, 8)
    assert gpu_ms(profile, tp, 0, 9) == gpu_ms(profile, tp, 0, 16)
    assert gpu_ms(profile, tp, 0, 1) < gpu_ms(profile, tp, 512, 0)
    assert gpu_ms(profile, tp, 4095, 1) > gpu_ms(profile, tp, 4096, 0)
    assert gpu_ms(profile, tp, 1536, 0) == pytest.approx(
        (gpu_ms(profile, tp, 1024, 0) + gpu_ms(profile, tp, 2048, 0)) / 2
    )


def test_light_anchors_remain_exact(profile):
    anchors = profile["calibration"]["tp2_anchor_ms"]
    for n, value in anchors["graph"].items():
        assert gpu_ms(profile, 2, 0, int(n)) == pytest.approx(value)
    for n, value in anchors["eager"].items():
        assert gpu_ms(profile, 2, int(n), 0) == pytest.approx(value)


@pytest.mark.parametrize(
    "tp,p,d",
    [
        (0, 0, 0),
        (3, 0, 1),
        (16, 0, 2),
        (True, 0, 1),
        (2, 512, -1),
        (2, -1, 8),
        (4, 4096, 1),
        (1, 0, 129),
        (8, 1, 129),
        (1, 0.5, 1),
    ],
)
def test_reject_unsupported(profile, tp, p, d):
    with pytest.raises(ValueError):
        gpu_ms(profile, tp, p, d)
