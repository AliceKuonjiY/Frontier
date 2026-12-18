"""Plot the paired H200 / ideal HPP2 series from an existing V7.1 QPS run."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

from experiments.accuracy.plots import BLUE, ORANGE, INK, MUTED, base, header, save
from matplotlib.lines import Line2D
from matplotlib.ticker import StrMethodFormatter


def draw_qps(folder):
    meta = json.loads((folder / "manifest.json").read_bytes())
    path = folder / "summary.csv"
    if (meta["model_revision"] != "V7.1" or meta["outputs"][path.name] != sha256(path.read_bytes()).hexdigest()
            or meta["scenarios"]["hpp2_ideal"] != dict(compute_efficiency=1, memory_efficiency=1, overlap=1)):
        raise ValueError("Expected matching V7.1 QPS summary and assumptions")
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    fig = header("泊松到达下的解码吞吐与单用户速度",
                 f"Qwen3-4B    /    固定 P4、A4、F8    /    每轮 {meta['requests']} 个请求，输入 512、输出 64 token"
                 f"    /    {len(meta['qps'])} 档 QPS，每档 {len(meta['seeds'])} 个种子",
                 "16 卡", folder, hybrid=False, revision=meta["model_revision"])
    left, right = (fig.add_axes([x, .225, .38, .48]) for x in (.095, .58))
    keys = []
    for scenario, label, colour, marker in (("h200", "全 H200", BLUE, "o"),
                                            ("hpp2_ideal", "H200 + HPP2", ORANGE, "D")):
        data = sorted((r for r in rows if r["scenario"] == scenario), key=lambda r: int(r["qps"]))
        if [int(r["qps"]) for r in data] != meta["qps"]:
            raise ValueError("Incomplete baseline series")
        keys.append(Line2D([], [], color=colour, lw=2, marker=marker, label=label))
        qps = [int(r["qps"]) for r in data]
        left.fill_between(qps, [float(r["tps_min"]) for r in data],
                          [float(r["tps_max"]) for r in data], color=colour, alpha=.1)
        left.plot(qps, [float(r["tps"]) for r in data], color=colour, lw=2, marker=marker, ms=4)
        front = sorted((r for r in data if r["group_frontier"] == "True"), key=lambda r: float(r["tps_user"]))
        right.scatter([float(r["tps_user"]) for r in data], [float(r["tps_card"]) for r in data],
                      color=colour, s=27, alpha=.25, marker=marker)
        right.plot([float(r["tps_user"]) for r in front], [float(r["tps_card"]) for r in front],
                   lw=2, color=colour, marker=marker, ms=4)
        if scenario == "hpp2_ideal" and {200, 250} <= set(qps):
            for r in data:
                rate = int(r["qps"])
                if rate not in (200, 250):
                    continue
                for axis, x, y, text, dx, dy in (
                    (left, rate, float(r["tps"]), f"{float(r['tps']):,.0f}", -10, 16),
                    (right, float(r["tps_user"]), float(r["tps_card"]), f"QPS {rate}", 14, 10)
                ):
                    axis.scatter([x], [y], marker=marker, color=colour, edgecolor="white", s=95, zorder=5)
                    axis.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points",
                                  ha="right" if dx < 0 else "left", color=colour, weight="bold")
    for ax, title, xlab, ylab in (
        (left, "整机吞吐随负载的变化", "目标到达率（QPS）", "整机输出吞吐（TPS）"),
        (right, "各组的帕累托前沿", "单用户解码速度（TPS/user）", "每张物理卡的输出吞吐（TPS/card）")
    ):
        base(ax)
        ax.margins(x=.07, y=.14)
        ax.set_title(title, loc="left", color=INK, weight="bold", pad=16)
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.set_xlabel(xlab, labelpad=9)
        ax.set_ylabel(ylab, labelpad=9)
    fig.legend(handles=keys, loc="center right", bbox_to_anchor=(.962,.782), frameon=False,
               ncol=2, labelcolor=MUTED, fontsize=12)
    save(fig, folder / "qps_pareto.png",
         "左图显示跨种子中位数及最小至最大值范围。右图按各指标的中位数筛选组内非支配点，浅色为全部配置，每卡按整机吞吐除以 16。",
         "每个 A 副本每方向 18 GB/s，A–F 仅计 Direct M2N。HPP2 按全驻留、100% 算力与 SRAM 带宽、完全重叠估算。有限请求仿真，未经异构实机验证。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    draw_qps(parser.parse_args().folder)
