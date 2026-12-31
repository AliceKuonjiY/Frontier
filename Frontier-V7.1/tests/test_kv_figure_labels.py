"""Poisson plots disclose KV assumptions without exporting the calibration records."""
import json

import matplotlib as mpl
import pytest

from experiments.pareto import online_chart, online_explorer
from frontier.performance.kv_policy import KVPolicy, Service, scenario_label


def sample():
    service = Service("cross", 2, 2, "private-env</script>", 3, 1, 1)
    kv = KVPolicy("profile", "cross", .12345678, "serial", (service,), "private-fingerprint")
    meta = dict(qps=[200], seeds=[42], warmup_s=5, window_s=30, guard_s=2, prompt=512,
                output=64, bandwidth_GBps=18, hop_us=0, kv_policy=kv.metadata())
    rows = [dict(group=g, p=4, a=4, f=8, qps=200, c_mean=70., tps=12800-i, tps_user=200+i,
                 actual_qps=200, ttft_ms=40, tpot_ms=5, e2e_ms=355, ttft_p95_ms=52,
                 tpot_p95_ms=6, growth=0, output_ratio=1., passed_seeds=1, eligible=True,
                 group_frontier=True, joint_frontier=True) for i, g in enumerate(("h200", "hpp2"))]
    return rows, meta


def test_explorer_discloses_only_scenario_label(tmp_path):
    rows, meta = sample()
    path = tmp_path / "explorer.html"
    online_explorer.write(path, {k: rows for k in online_chart.TITLES}, meta)
    html = path.read_text(encoding="utf-8")
    data, _ = json.JSONDecoder().raw_decode(html.split("const data=", 1)[1])
    assert data["meta"]["kv_scenario"] == scenario_label(meta)
    assert "private-" not in html and "innerHTML" not in html


@pytest.mark.parametrize("override", [True, False])
def test_scenario_visible_only_on_custom_figures(override):
    rows, meta = sample()
    if not override:
        meta.pop("kv_policy")
    try:
        font = online_chart._font()
    except RuntimeError as exc:
        pytest.skip(str(exc))
    with mpl.rc_context({"font.family": font}):
        page = online_chart.layout_page(online_chart.layout_pairs(rows)[0], 1, 1, meta)
        for fig in (page, online_chart.figure(rows, meta, "")):
            labels = [t for t in fig.texts if "情景假设" in t.get_text()]
            assert len(labels) == int(override)
            if override:
                label, = labels
                assert scenario_label(meta) in label.get_text()
                box = label.get_window_extent()
                assert all(fig.bbox.contains(*corner) for corner in box.get_points())
                assert not any(box.overlaps(t.get_window_extent()) for t in fig.texts if t != label)
