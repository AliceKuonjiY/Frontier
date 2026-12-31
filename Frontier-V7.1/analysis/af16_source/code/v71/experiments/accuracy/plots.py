"""Render V7 accuracy, Pareto and hop-latency figures from the scored CSVs."""
import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from frontier.performance.sol_options import sol_caption

import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter, StrMethodFormatter
import numpy as np

INK = "#142E45"
MUTED = "#4C6579"
TEAL = "#007E76"
BLUE = "#2357A3"
ORANGE = "#C14B19"
RULE = "#CFDCE4"
GRID = "#E4EBF0"
BATCHES = (16, 32, 64)
RATES = {9: (BLUE, "^"), 18: (TEAL, "s"), 36: (ORANGE, "D")}
LAGS = (0, 2, 5, 10, 15, 20)
FONTS = {f.name for f in font_manager.fontManager.ttflist}
plt.rcParams.update(
    {
        "font.family": next(
            (
                name
                for name in (
                    "Microsoft YaHei",
                    "Noto Sans CJK SC",
                    "Noto Sans SC",
                    "PingFang SC",
                    "SimHei",
                )
                if name in FONTS
            ),
            "DejaVu Sans",
        ),
        "axes.unicode_minus": False,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "font.size": 11,
    }
)


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def header(title, subtitle, tag, folder, *, hybrid=True, revision="V7.1"):
    config = folder / "sol_assumptions.json"
    meta = json.loads(config.read_bytes()) if config.is_file() else {}
    version = meta.get("model_revision", revision)
    if hybrid and "sol" in meta:
        subtitle += "    /    SOL 假设 " + sol_caption(meta)
    fig = plt.figure(figsize=(16, 10), dpi=100)
    fig.text(0.043, 0.929, title, fontsize=23, weight="bold", va="center")
    fig.text(
        0.957,
        0.929,
        f"Frontier  {version}    /    {tag}",
        fontsize=13,
        color=TEAL,
        weight="bold",
        va="center",
        ha="right",
    )
    fig.text(0.044, 0.87, subtitle, fontsize=12, color=MUTED, va="center")
    for y in (0.83, 0.117):
        fig.add_artist(Line2D([0.043, 0.957], [y, y], transform=fig.transFigure, lw=1, color=RULE))
    return fig


def save(fig, path, text, note):
    fig.text(0.044, 0.078, text, fontsize=11.3, va="center")
    fig.text(0.044, 0.039, note, fontsize=10.8, va="center", color=MUTED)
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


def base(ax):
    for spine in ax.spines.values():
        spine.set_color(RULE)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=6)
    ax.set_xlabel("每用户解码速度（token/s）", labelpad=9, fontsize=12)
    ax.set_ylabel("每张 H200 的输出吞吐（token/s）", labelpad=9, fontsize=12)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=7))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=7))
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.margins(x=0.115, y=0.11)


def xy(rows):
    return ([float(q["tps_user"]) for q in rows], [float(q["tps_h200"]) for q in rows])


def frontier(rows, field):
    return sorted([q for q in rows if q[field] == "True"], key=lambda q: float(q["tps_user"]))


def legend(ax, items, columns):
    ax.legend(
        handles=items,
        loc="lower left",
        bbox_to_anchor=(0, 1.015, 1, 0.1),
        mode="expand" if columns > 3 else None,
        handlelength=1.7,
        handletextpad=0.4,
        borderaxespad=0,
        borderpad=0,
        ncol=columns,
        frameon=False,
        fontsize=10.8,
    )


def draw(folder):
    gpu = read(folder / "gpu_frontier.csv")
    af = read(folder / "projection.csv")
    expected = {(rate, batch) for rate in (0, *RATES) for batch in BATCHES}
    cells = {(float(q["rate_GBps"]), int(q["batch"])) for q in af}
    if (
        cells != expected
        or len(af) != len(expected)
        or any(float(q.get("hop_us") or 0) for q in af)
    ):
        raise ValueError("Expected 3 pure PD and 9 zero-latency Direct M2N points")
    real = {q["case"] for q in gpu if q["source"] == "real"}
    sim = {q["case"] for q in gpu if q["source"] == "sim"}
    if len(gpu) != 78 or len(real) != 39 or real != sim:
        raise ValueError("Expected paired measured and simulated results for 39 historical cases")
    fig = header(
        "单用户解码速度与吞吐的帕累托前沿",
        "Qwen3-4B    /    输入 512、输出 64 token    /    单波 B16、B32、B64    /    每点取 5 轮中位数    /    两轴数值越高越好",
        "8 H200 与异构推演", folder,
    )
    left = fig.add_axes([0.092, 0.228, 0.389, 0.47])
    right = fig.add_axes([0.568, 0.228, 0.389, 0.47])
    for ax in (left, right):
        base(ax)
    fig.text(0.056, 0.773, "历史 39 组  ·  纯 GPU 实测与回放", fontsize=15, weight="bold")
    fig.text(0.53, 0.773, "固定 P4TP2 + D4TP2  ·  异构仿真推演", fontsize=15, weight="bold")
    handles = []
    sets = []
    for source, color, mark, label, style in (
        ("real", TEAL, "o", "AI Lab 实测", "-"),
        ("sim", BLUE, "D", "V7.1 回放", "--"),
    ):
        points = [q for q in gpu if q["source"] == source]
        active = frontier(points, "frontier")
        sets.append({q["case"] for q in active})
        left.scatter(*xy(points), s=43, color=color, marker=mark, alpha=0.48, linewidths=0)
        (line,) = left.plot(
            *xy(active),
            ls=style,
            color=color,
            lw=2.2,
            marker=mark,
            markersize=8,
            markeredgecolor="white",
            label=f"{label}  ·  {len(active)} 个前沿点",
        )
        handles.append(line)
    legend(left, handles, 2)
    left.text(
        0.036,
        0.94,
        f"相同前沿配置  {len(sets[0] & sets[1])} 组",
        color=MUTED,
        transform=left.transAxes,
        va="top",
    )
    joint = frontier(af, "joint_frontier")
    (line,) = right.plot(*xy(joint), color=INK, lw=1.9, label="联合前沿", zorder=2)
    handles = []
    for rate, (col, mark) in {0: (INK, "o"), **RATES}.items():
        sub = [q for q in af if float(q["rate_GBps"]) == rate]
        # A hollow circle keeps both symbols visible near the break-even point.
        handles.append(
            right.scatter(
                *xy(sub),
                marker=mark,
                facecolor=col if rate else "none",
                s=85 if rate else 165,
                edgecolor="white" if rate else col,
                linewidth=1 if rate else 1.8,
                zorder=3 if rate else 4,
                label=f"{rate} GB/s" if rate else "纯 PD",
            )
        )
        if rate in (0, 36):
            for q in sub:
                point = float(q["tps_user"]), float(q["tps_h200"])
                right.annotate(
                    "B" + q["batch"],
                    point,
                    xytext=(0, 11 if rate else -12),
                    textcoords="offset points",
                    va="bottom" if rate else "top",
                    ha="center",
                    color=col,
                    fontsize=10.5,
                    weight="bold",
                )
    legend(right, handles + [line], 5)
    save(
        fig,
        folder / "pareto.png",
        "右图比较纯 PD 与增配 8 张 HPP2 的 Direct M2N 仿真结果，两者用同一批到达记录。假设权重全驻 SRAM、单跳 0 μs，带宽为单向有效值。",
        "两图用不同批次的请求。每用户速度为 1000 ÷ 平均 TPOT（ms），整机吞吐按 8 张 H200 归一。异构未做实机验证，未折算 HPP2 成本与功耗。",
    )


def matrix(folder):
    rows = read(folder / "cases.csv")
    if not any(q["version"] == "V7" for q in rows):
        rows += read(folder / "v7.csv")
    rows = [q for q in rows if q["suite"] == "history8" and q["version"] in ("V0", "V7")]
    names = sorted({q["layout"] for q in rows})
    if len(rows) != 78 or len(names) != 13:
        raise ValueError("Expected 39 cases per version across 13 layouts")
    fig = header(
        "整机吞吐预测偏差",
        "Qwen3-4B    /    8 × H200    /    13 种拓扑 × 3 个请求批量    /    每组 5 轮    /    蓝色低估，橙色高估，白底达标",
        "历史 39 组", folder, hybrid=False,
    )
    for start, version, label in [(0.197, "V0", "V0  原版"), (0.596, "V7", "V7.1  单波回放")]:
        series = {
            (q["layout"], int(q["batch"])): float(q["tps_error_pct"])
            for q in rows
            if q["version"] == version
        }
        vals = np.array([[series[name, b] for b in BATCHES] for name in names])
        mag = abs(vals)
        hits = (mag < 5).sum()
        ax = fig.add_axes([start, 0.155, 0.36, 0.538])
        fig.text(start, 0.768, label, fontsize=15, weight="bold")
        fig.text(
            start + 0.36,
            0.768,
            f"MAPE  {mag.mean():.2f}%     达标  {hits}/{vals.size}",
            fontsize=12.5,
            weight="bold",
            ha="right",
            color=TEAL,
        )
        shade = np.where(mag < 5, 0, np.minimum(1.0, 0.15 + mag / 35))
        rgb = np.where(vals[:, :, None] < 0, to_rgb(BLUE), to_rgb(ORANGE))
        ax.imshow(1 - (1 - rgb) * shade[:, :, None], aspect="auto", interpolation="nearest")
        ax.set_xticks(range(len(BATCHES)), [f"B{b}" for b in BATCHES])
        ax.xaxis.tick_top()
        ax.tick_params(length=0, pad=7, labelsize=11.5)
        ax.set_yticks(range(len(names)), names if version == "V0" else [])
        for (i, j), x in np.ndenumerate(vals):
            ax.text(
                j,
                i,
                f"{x:+.2f}%",
                ha="center",
                va="center",
                fontsize=11.5,
                color="white" if shade[i, j] > 0.70 else INK,
                weight="bold" if abs(x) >= 5 else "normal",
            )
        for spine in ax.spines.values():
            spine.set_color(RULE)
        for y in range(1, len(names)):
            ax.axhline(y - 0.5, color="#A8BAC8" if y == 4 else GRID, lw=1.4 if y == 4 else 0.8)
        for x in (0.5, 1.5):
            ax.axvline(x, color=GRID, lw=0.8)
    save(
        fig,
        folder / "accuracy.png",
        "偏差 =（预测吞吐中位数 ÷ AI Lab 实测吞吐中位数 − 1）× 100%。每组等权计算平均绝对百分比误差（MAPE）。",
        "达标要求未舍入的偏差绝对值小于 5%。本图只评估纯 GPU 单机回放，未验证 HPP2 的预测精度。",
    )


def sensitivity(folder):
    data = {}
    for row in read(folder / "sensitivity.csv"):
        key = (int(row["batch"]), float(row["rate_GBps"]), float(row["hop_us"]))
        value = float(row["speedup_pct"])
        if key in data or not np.isfinite(value):
            raise ValueError(f"Invalid or duplicate sensitivity result at {key}")
        data[key] = value
    expected = {(b, r, h) for b in BATCHES for r in RATES for h in LAGS}
    if data.keys() != expected:
        raise ValueError(f"Unexpected sensitivity grid: {expected ^ data.keys()}")
    fig = header(
        "M2N 单跳延迟对整机吞吐的影响",
        "Qwen3-4B    /    8 × H200 + 8 × HPP2    /    Direct M2N    /    对照组为同批纯 H200 PD",
        "异构仿真推演", folder,
    )
    bottom = min(0, min(data.values()))
    top = max(0, max(data.values()))
    span = max(top - bottom, 1)
    for j, batch in enumerate(BATCHES):
        start = 0.074 + j * 0.307
        size = 0.267
        fig.text(start, 0.768, f"B{batch}", fontsize=15, weight="bold")
        ax = fig.add_axes([start, 0.41, size, 0.315])
        ax.set(xlim=(-0.9, 21), ylim=(bottom - span * 0.11, top + span * 0.11))
        ax.set_xticks(LAGS)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
        ax.set_xlabel("单跳固定延迟（μs）", labelpad=6)
        if j == 0:
            ax.set_ylabel("整机吞吐变化", labelpad=8)
        else:
            ax.tick_params(labelleft=False)
        ax.grid(axis="y", color=GRID, lw=0.75)
        ax.axhline(0, color=MUTED, lw=1.1, ls="--")
        ax.tick_params(length=0, pad=6)
        for spine in ax.spines.values():
            spine.set_color(RULE)
        # The aligned table makes all 54 sampled changes readable without point labels.
        table = fig.add_axes([start - 0.018, 0.154, size + 0.036, 0.154])
        table.set(xlim=(-1, len(LAGS)), ylim=(0, 4))
        table.axis("off")
        for col, title in enumerate(["GB/s", *[f"{lag} μs" for lag in LAGS]], -1):
            table.text(col + 0.5, 3.5, title, ha="center", va="center", color=MUTED, fontsize=10)
        table.axhline(3, lw=1, color=RULE)
        for i, (rate, (color, mark)) in enumerate(RATES.items()):
            values = [data[batch, rate, lag] for lag in LAGS]
            ax.plot(
                LAGS,
                values,
                color=color,
                marker=mark,
                lw=2.1,
                markersize=7.5,
                markeredgecolor="white",
                label=f"{rate} GB/s",
            )
            table.text(
                -0.5,
                2.5 - i,
                str(rate),
                ha="center",
                va="center",
                color=color,
                weight="bold",
                fontsize=11,
            )
            for k, value in enumerate(values):
                table.text(
                    k + 0.5,
                    2.5 - i,
                    f"{value:+.1f}%" if abs(value) >= 0.05 else f"{value:+.2f}%",
                    ha="center",
                    va="center",
                    color=INK,
                    fontsize=10,
                )
            table.axhline(2 - i, lw=0.75, color=GRID)
    fig.legend(
        *ax.get_legend_handles_labels(),
        loc="center right",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.96, 0.87),
        fontsize=11,
        borderaxespad=0,
    )
    save(
        fig,
        folder / "sensitivity.png",
        "每组取 5 轮吞吐中位数。虚线代表与纯 PD 持平，连线仅连接扫描点。每步 36 层往返 72 跳，单跳每增加 1 μs，串行通信时间增加 0.072 ms。",
        "固定 P4TP2 + D4TP2，权重全驻 SRAM，不计 PCIe 端点搬运。带宽为单向有效值，结果未经 HPP2 实机验证。",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    # Check the new dataset before rendering so a V6 archive cannot be relabeled as V7.
    sensitivity(folder)
    matrix(folder)
    draw(folder)
