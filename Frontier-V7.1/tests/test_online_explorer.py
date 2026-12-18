"""The offline report must keep all observed points and per-view masks."""
import json

import pytest

from experiments.pareto.online_explorer import write


def sample():
    meta = dict(seeds=[42], warmup_s=5, window_s=30, guard_s=2,
                prompt=512, output=64, bandwidth_GBps=18, hop_us=0)
    row = dict(group="h200", p=4, a=4, f=8, qps=200, tps=12800, tps_user=200,
               actual_qps=200, ttft_ms=40, tpot_ms=5, e2e_ms=355,
               ttft_p95_ms=52, tpot_p95_ms=6, growth=0, output_ratio=1.0,
               passed_seeds=1, eligible=True, group_frontier=True, joint_frontier=False)
    rejected = dict(row, qps=400, eligible=False, group_frontier=False, passed_seeds=0)
    views = {k: [dict(row, group_frontier=k != ""), dict(row, group="hpp2"), rejected]
             for k in ("", "paired_f8", "fixed_p4a4f8")}
    return views, meta


def test_embeds_each_view_verbatim_without_network(tmp_path):
    dest = tmp_path / "explorer.html"
    views, meta = sample()
    write(dest, views, meta)
    html = dest.read_text(encoding="utf-8")
    data, _ = json.JSONDecoder().raw_decode(html.split("const data=", 1)[1])
    assert data == dict(views, meta=meta)
    assert "<script src" not in html and "fetch(" not in html


def test_rejects_an_ineligible_frontier_marker(tmp_path):
    views, meta = sample()
    views["fixed_p4a4f8"][-1]["group_frontier"] = True
    with pytest.raises(ValueError, match="screened"):
        write(tmp_path / "explorer.html", views, meta)


def test_each_point_preserves_measured_concurrency_even_at_equal_rates(tmp_path):
    dest = tmp_path / "explorer.html"
    views, meta = sample()
    for rows in views.values():
        for i, row in enumerate(rows):
            row["c_mean"] = 70.314 + i
    views[""].append(dict(views[""][0], p=2, a=6, c_mean=70.411))
    write(dest, views, meta)
    data, _ = json.JSONDecoder().raw_decode(dest.read_text(encoding="utf-8").split("const data=", 1)[1])
    assert data == dict(views, meta=meta)
    assert [r["c_mean"] for r in data[""] if r["group"] == "h200" and r["qps"] == 200] == [70.314, 70.411]


@pytest.mark.parametrize("missing", [None, -1.0, float("nan"), float("inf")])
def test_rejects_partial_or_invalid_mean_concurrency(tmp_path, missing):
    views, meta = sample()
    for rows in views.values():
        for row in rows:
            row["c_mean"] = 71.0
    views[""][-1]["c_mean"] = missing
    with pytest.raises(ValueError, match="concurrency"):
        write(tmp_path / "explorer.html", views, meta)
