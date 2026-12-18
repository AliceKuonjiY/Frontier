"""Concurrency belongs to the observed point, not its order on the line."""
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from experiments.heterogeneous import study
from experiments.pareto import chart


def test_same_coordinate_combines_only_frontier_concurrencies():
    rows = [dict(tps_user=20, tps=30, c=c, group_frontier=flag)
            for c, flag in [(20, True), (2, True), (2, True), (3, False)]]
    assert chart._concurrencies(rows) == {(20, 30): "2/20"}


@pytest.mark.parametrize("view,count", [("", 54), ("paired_f8", 46), ("fixed_p4a4f8", 31)])
@pytest.mark.parametrize("joint", [False, True])
def test_labels_match_saved_sweep_and_do_not_overlap(view, count, joint):
    folder = Path(__file__).resolve().parents[1] / "results/af16" / view
    rows = study.read_points(folder / "points.csv")
    groups = {g: [q for q in rows if q["group"] == g] for g in chart.STYLES}
    fronts = {g: chart._frontier(data, "group_frontier") for g, data in groups.items()}
    expected = defaultdict(set)
    for row in rows:
        if row["group_frontier"]:
            expected[row["group"], (row["tps_user"], row["tps"])].add(row["c"])
    # Isolate the numeric annotation layer so the test runs without CJK fonts.
    fig = Figure(figsize=(14.6, 9), dpi=120)
    FigureCanvasAgg(fig)
    ax = fig.add_axes([chart.LEFT, .225, chart.RIGHT - chart.LEFT, .555])
    ax.set_xlim(*chart._limits([r["tps_user"] for r in rows]))
    ax.set_ylim(*chart._limits([r["tps"] for r in rows]))
    chart._annotate_c(ax, groups, fronts, chart._frontier(rows, "joint_frontier"), joint)
    fig.canvas.draw()
    texts = [t for t in ax.texts if t.get_gid()]
    assert len(texts) == count == len(expected)
    colors = {v[1]: k for k, v in chart.STYLES.items()}
    assert {(colors[t.get_color()], t.xy): set(map(int, t.get_text().split("/")))
            for t in texts} == expected
    boxes = [t.get_window_extent(fig.canvas.get_renderer()) for t in texts]
    assert all(ax.bbox.contains(*corner) for box in boxes for corner in box.get_points())
    assert not any(a.overlaps(b) for a, b in combinations(boxes, 2))
