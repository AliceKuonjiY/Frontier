"""Static 16-card AF plots. Both figures use the flags computed for the experiment."""

import math
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib as mpl
from matplotlib import font_manager
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.path import Path as PlotPath
from matplotlib.ticker import MaxNLocator, StrMethodFormatter
from matplotlib.transforms import Bbox
from frontier.performance.sol_options import sol_caption

INK = "#142B3B"
SLATE = "#475E6E"
RULE = "#D5E0E7"
STYLES = {
    "h200": ("全 H200", "#2456A9", "o"),
    "hpp2": ("H200 + HPP2", "#B44C0C", "D"),
}
LEFT, RIGHT, ASIDE = 0.097, 0.693, 0.741


def _font():
    available = {font.name for font in font_manager.fontManager.ttflist}
    for face in ("Microsoft YaHei", "Noto Sans CJK SC", "Noto Sans SC", "PingFang SC", "SimHei"):
        if face in available:
            return face
    raise RuntimeError("Install Microsoft YaHei or Noto Sans CJK SC to render the Chinese charts.")


def _label(fig, x, y, text, size=11, color=SLATE, bold=False, align="left"):
    fig.text(x, y, text, va="center", ha=align, fontsize=size, color=color,
             weight="bold" if bold else "normal")


def _rule(fig, left, right, y):
    fig.add_artist(Line2D([left, right], [y, y], transform=fig.transFigure,
                          color=RULE, lw=0.8))


def _frontier(rows, flag):
    # Multiple hardware settings may have identical metrics. Keep the full rows
    # in the exported table and draw their shared coordinate only once.
    return sorted({(float(q["tps_user"]), float(q["tps"])) for q in rows
                   if str(q[flag]).lower() in ("true", "1")})


def _concurrencies(rows, key="c"):
    """Keep each offered rate paired with its own mean concurrency, even at a tie."""
    values = defaultdict(set)
    for row in rows:
        if str(row["group_frontier"]).lower() in ("true", "1"):
            xy = float(row["tps_user"]), float(row["tps"])
            if key == "qps_c":
                values[xy].add((int(row["qps"]), float(row["c_mean"])))
            else:
                values[xy].add(int(row[key]))
    if key == "qps_c":
        return {xy: "\n".join(f"{q} / {c:.1f}" for q, c in sorted(pairs))
                for xy, pairs in values.items()}
    return {xy: "/".join(map(str, sorted(cs))) for xy, cs in values.items()}


def _annotate_c(ax, groups, fronts, combined, joint, key="c"):
    """Lay out labels in typographic points, leaving simulation coordinates unchanged."""
    scale = 72 / ax.figure.dpi
    paths = [PlotPath(ax.transData.transform(points) * scale) for points in fronts.values()]
    if joint:
        paths.append(PlotPath(ax.transData.transform(combined) * scale))
    bounds = ax.bbox.extents * scale
    points = [(g, xy, *ax.transData.transform(xy) * scale, i == 0)
              for g, coords in fronts.items() for i, xy in enumerate(coords)]
    labels = {g: _concurrencies(rows, key) for g, rows in groups.items()}
    occupied = []
    for _, _, x, y, peak in points:
        r = 6.8 if peak else 4.65
        occupied.append(Bbox.from_extents(x-r, y-r, x+r, y+r))

    for g, xy, x, y, peak in points:
        text = labels[g][xy]
        size = 8.2 if key in ("qps", "qps_c") else 8.6
        lines = text.splitlines()
        half = size * 0.36 * len(text)
        if key == "qps_c":
            # Widths in em for bold DejaVu Sans digits, decimal mark and separator.
            half = max(sum(.698 if c.isdigit() else .378 for c in line)
                       for line in lines) * size / 2 + .55
        height = size * (1 + 1.25 * (len(lines)-1))
        side = -1 if g == "h200" else 1
        gap = 8.6 if peak else 6.4
        # Prefer adjacent horizontal labels, then stagger on slopes and dense runs.
        shifts = [(0, dy) for dy in (0, 2.7, 5, -3, 7.5, 10, -6, -9)]
        shifts += [(extra, dy) for extra in (4, 10, 17, 25)
                   for dy in (0, 5, -5, 10, -10, 15, -15, 20, -20)]
        for extra, dy in shifts:
            for sign in (side, -side):
                dx, oy = sign * (gap + half + extra), sign * dy
                box = Bbox.from_bounds(x+dx-half, y+oy-height/2, 2*half, height)
                if (box.x0 < bounds[0]+1 or box.y0 < bounds[1]+1 or
                        box.x1 > bounds[2]-1 or box.y1 > bounds[3]-1):
                    continue
                if (any(box.overlaps(b) for b in occupied) or
                        any(p.intersects_bbox(box.padded(1.5), filled=False) for p in paths)):
                    continue
                break
            else:
                continue
            break
        else:
            raise ValueError(f"No free space for {g} {key}={text} at {xy}")
        occupied.append(box.padded(1.75))
        color = STYLES[g][1]
        if abs(oy) > 5 or extra:
            ax.annotate("", xy, xytext=(dx-sign*half, oy), textcoords="offset points",
                        arrowprops=dict(arrowstyle="-", color=color, lw=0.6, alpha=0.7,
                                        shrinkA=0, shrinkB=3.7), zorder=3.5)
        artist = ax.annotate(text, xy, xytext=(dx, oy), textcoords="offset points",
                             ha="center", va="center", color=color, fontsize=size,
                             family="DejaVu Sans", weight="bold", zorder=5,
                             bbox=dict(facecolor="white", edgecolor="none", alpha=0.9, pad=0.2))
        tag = text.replace(' ', '').replace('/', '_').replace('\n', '-')
        artist.set_gid(f"{key}-{g}-{len(occupied)}-{tag}")


def _peak(rows):
    # Keep the same tie-breaking order as study.optimum for peaks.csv.
    return max(rows, key=lambda q: (float(q["tps"]), float(q["tps_user"]),
                                    -int(q["c"]), -int(q["p"]), -int(q["a"])))


def _sidebar(fig, group, peak, y, ideal=False):
    label, color, _ = STYLES[group]
    p, a, f, c = (int(peak[k]) for k in ("p", "a", "f", "c"))
    _label(fig, ASIDE, y, label + "  ·  吞吐峰值", 12.6, color, True)
    _label(fig, ASIDE, y - 0.058, f"{float(peak['tps']):,.0f} TPS", 21.5, color, True)
    _label(fig, ASIDE, y - 0.113,
           f"{float(peak['tps_user']):,.1f} TPS/user     C = {c}", 11.3, INK)
    _label(fig, ASIDE, y - 0.17, f"P{p} / A{a} / F{f}", 14.8, INK, True)
    _label(fig, ASIDE, y - 0.216, f"P:D = {p}:{a + f}      A:F = {a}:{f}", 11.1)
    if group == "hpp2" and ideal:
        used = float(peak["hpp2_sram_mib_per_die"])
        free = float(peak["hpp2_free_mib_per_die"])
        _label(fig, ASIDE, y - 0.256, f"每 die 已用 {used:.2f} MiB，余量 {free:.2f} MiB",
               10.7, color, True)
        _label(fig, ASIDE, y - 0.288, "保守峰值含全部 A 副本的在途缓冲", 9.7)
    elif group == "hpp2" and "hpp2_sram_mib_per_die" in peak:
        size = peak["hpp2_sram_mib_per_die"]
        _label(fig, ASIDE, y - 0.263, f"需 {size:.1f} MiB/die" +
               ("（超出 192）" if size > 192 else "（≤ 192）"), 10.7, color, True)


def _decorate(fig, groups, meta, joint):
    ideal = meta.get("ideal", False)
    suffix = "联合帕累托前沿" if joint else "帕累托前沿"
    if ideal:
        if meta.get("fixed"):
            suffix += "（P4/A4/F8）"
        elif meta.get("strict"):
            suffix += "（F=8 配对）"
        else:
            suffix += "（混合组 F=8）"
    elif meta.get("strict", False):
        suffix += "（F=8）"
    elif meta.get("capacity"):
        suffix += "（192 MiB）"
    _label(fig, 0.048, 0.936, "16 卡 AF 分离的 Decode " + suffix, 22, INK, True)
    scenario = "理想全驻留仿真" if ideal else "扩展仿真"
    _label(fig, 0.954, 0.935, f"{meta.get('model', 'Qwen3-4B')}    /    Frontier {meta.get('model_revision','V7')} {scenario}",
           11.8, align="right")
    _label(fig, 0.048, 0.878,
           "前沿点旁的数字表示同时到达的请求数 C。P、A、F 分别为 Prefill、Decode Attention 和 Decode FFN 的物理卡数，D = A + F。", 11.3)
    for i, (name, color, mark) in enumerate(STYLES.values()):
        x = LEFT + 0.121 * i
        fig.add_artist(Line2D([x, x + 0.014, x + 0.028], [0.823] * 3,
                              color=color, lw=2.1, marker=mark, ms=7, markevery=[1],
                              mec="white", mew=0.8, transform=fig.transFigure))
        _label(fig, x + 0.035, 0.823, name, 11.2, INK)
    if joint:
        x = LEFT + 0.277
        fig.add_artist(Line2D([x, x + 0.028], [0.823] * 2, transform=fig.transFigure,
                              color="#151A20", lw=1.7, ls=(0, (3, 2))))
        _label(fig, x + 0.035, 0.823, "联合前沿", 11.2, INK)
    _label(fig, RIGHT, 0.823, "浅色为全部仿真点，实线为组内前沿", 10.2, align="right")
    _sidebar(fig, "h200", _peak(groups["h200"]), 0.751)
    _rule(fig, ASIDE, 0.947, 0.491)
    _sidebar(fig, "hpp2", _peak(groups["hpp2"]), 0.452, ideal)
    _rule(fig, 0.048, 0.954, 0.144)
    counts = [len({(r["p"], r["a"], r["f"]) for r in groups[g]}) for g in STYLES]
    card_note = (f"每组 {counts[0]} 种配比" if counts[0] == counts[1]
                 else f"全 H200、混合组各有 {counts[0]}、{counts[1]} 种配比")
    c_note = "同一 C 可对应不同卡数配比"
    if ideal:
        card_note = f"全 H200 组 {counts[0]} 种配比，混合组 {counts[1]} 种配比"
        levels = len({r["c"] for group in groups.values() for r in group})
        c_note = f"共 {levels} 档并发，实际批大小由调度决定"
    _label(fig, 0.048, 0.112,
           f"{card_note}    ·    {c_note}"
           f"    ·    输入 {meta.get('prompt', 512)}、输出 {meta.get('output', 64)} token"
           f"    ·    A-F 每个 A 副本每方向 {float(meta['bandwidth_GBps']):g} GB/s"
           f"    ·    单跳 {float(meta['hop_us']):g} μs", 10.6)
    sol = sol_caption(meta)
    detail = f"（{sol}）" if sol else ""
    if ideal:
        _label(fig, 0.048, 0.076,
               "混合组 P、A 使用 H200，F 固定为 8 张 HPP2。36 层 FP8 FFN 权重常驻，BF16 激活保留在片上。"
               "每 die 可分配 170 MiB，额外预留 0 MiB。", 10.6)
        _label(fig, 0.048, 0.040,
               "A-F 仅计 Direct M2N，无权重流式加载或 PCIe 激活搬运。H200 经实测校准，"
               f"HPP2 按 SOL 估算{detail}。异构结果未经实机验证。", 10.0)
        return
    note = ("F=8 配对比较，HPP2 按 192 MiB/die 诊断假设" if meta.get("strict", False)
            else "HPP2 权重全驻留上界，部分配置需超过 192 MiB/die")
    if meta.get("capacity"):
        note = "HPP2 按 192 MiB/die 筛选，仅 F=8 通过。全 H200 保留全部配比"
    _label(fig, 0.048, 0.076,
           f"{note}。A-F 采用 Direct M2N，不计权重流式加载和 PCIe 端点的激活搬运。", 10.6)
    _label(fig, 0.048, 0.040,
           "混合组 P、A 使用 H200，F 使用 HPP2。H200 经实测校准，"
           f"HPP2 按 SOL 估算{detail}。异构结果未经实机验证。", 10.0)


def _limits(values):
    low, high = min(values), max(values)
    pad = max(high - low, high * 0.18) * 0.068
    # Preserve the origin for broad sweeps. Zoom only for a narrow cluster.
    return (0 if low < 0.4 * high else low - pad), high + pad


def _figure(rows, groups, meta, joint, *, decorate=_decorate, key="c"):
    fig = Figure(figsize=(14.6, 9), dpi=120, facecolor="white")
    FigureCanvasAgg(fig)
    decorate(fig, groups, meta, joint)
    ax = fig.add_axes([LEFT, 0.225, RIGHT - LEFT, 0.555])
    ax.set_xlim(*_limits([float(r["tps_user"]) for r in rows]))
    ax.set_ylim(*_limits([float(r["tps"]) for r in rows]))
    if key == "qps_c":
        # Reserve enough room at both ends for the longer paired annotations.
        xs = [float(r["tps_user"]) for r in rows]
        low, high = ax.get_xlim()
        pad = .127 * max(max(xs) - min(xs), high * .2)
        ax.set_xlim(max(0, min(xs)-pad), max(xs)+pad)
    for k, axis in enumerate((ax.xaxis, ax.yaxis)):
        axis.set_major_locator(MaxNLocator(nbins=7 if k == 0 else 6, integer=True))
        axis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.set_axisbelow(True)
    ax.tick_params(colors=SLATE, length=0, labelsize=10.8, pad=7)
    ax.grid(lw=0.75, color="#DFE6ED")
    for name, spine in ax.spines.items():
        spine.set_visible(name in ("left", "bottom"))
        spine.set_color("#B9C9D6")
    ax.set_xlabel("每用户解码速度（TPS/user）", color=INK, labelpad=10, weight="bold", fontsize=12)
    ax.set_ylabel("整机输出吞吐（TPS）", color=INK, labelpad=12, weight="bold", fontsize=12)

    fronts = {g: _frontier(items, "group_frontier") for g, items in groups.items()}
    combined = _frontier(rows, "joint_frontier")
    if not all(fronts.values()) or not combined:
        raise ValueError("Group and joint frontiers must be computed before drawing")
    # Enlarge overlapping markers to show both colors without shifting data.
    orange = ax.transData.transform(fronts["hpp2"])
    overlaps = {i for i, pt in enumerate(ax.transData.transform(fronts["h200"]))
                if any(math.dist(pt, other) < 3.5 * fig.dpi / 72 for other in orange)}
    for g, (_, color, marker) in STYLES.items():
        items = groups[g]
        # Repeated background runs (notably C=1) must not look like a solid
        # frontier marker. Blend to the same opacity at each display pixel.
        coords = [(float(q["tps_user"]), float(q["tps"])) for q in items]
        pixels = [tuple(map(round, p)) for p in ax.transData.transform(coords)]
        counts = Counter(pixels)
        opacity = [1 - 0.82 ** (1 / counts[p]) for p in pixels]
        ax.scatter(*zip(*coords), c=color, marker=marker, s=16, alpha=opacity, lw=0, zorder=1)
        width = 3.0 if joint else 2.15
        if g == "h200" and len(overlaps) > 1:
            width += 1.65
        ax.plot(*zip(*fronts[g]), color=color, lw=width, zorder=2)
    if joint:
        # Narrow dark dashes leave both colored group traces visible underneath.
        ax.plot(*zip(*combined), color="#151A20", lw=1.45, ls=(0, (3, 2)), zorder=3)
        if len(combined) == 1:
            ax.scatter(*zip(*combined), s=215, facecolors="none", edgecolors=INK, lw=1.1, zorder=3)
    for g, (_, color, marker) in STYLES.items():
        sizes = [30 if g == "h200" else 20] * len(fronts[g])
        sizes[0] = 86 if g == "h200" else 54
        if g == "h200":
            for i in overlaps:
                sizes[i] = 235 if i == 0 else 119
        # Draw the throughput peak last so nearby points cannot obscure it.
        ax.scatter(*zip(*reversed(fronts[g])), c=color, marker=marker, s=sizes[::-1],
                   ec="white", lw=0.85, zorder=4)
    _annotate_c(ax, groups, fronts, combined, joint, key)
    return fig


def draw(rows, folder, meta):
    """Write group and joint upper-right frontiers from the scored V7 AF sweep."""
    rows = list(rows)
    groups = {g: [row for row in rows if row["group"] == g] for g in STYLES}
    if not all(groups.values()) or sum(map(len, groups.values())) != len(rows):
        raise ValueError("Expected both h200 and hpp2 groups")
    if any(sum(int(q[k]) for k in ("p", "a", "f")) != 16 or
           not all(0 < float(q[k]) < math.inf for k in ("c", "tps", "tps_user")) for q in rows):
        raise ValueError("Expected 16 physical cards and positive, finite rates")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    with mpl.rc_context({"font.family": _font(), "axes.unicode_minus": False,
                         "pdf.fonttype": 42, "svg.fonttype": "path",
                         "svg.hashsalt": "Frontier-V7-AF16", "path.simplify": False}):
        group_figure = _figure(rows, groups, meta, False)
        group_figure.savefig(folder / "pareto_af16.png", dpi=240)
        group_figure.savefig(folder / "pareto_af16.svg", metadata={"Date": None})
        group_figure.savefig(folder / "pareto_af16.pdf", metadata={"CreationDate": None})
        joint_figure = _figure(rows, groups, meta, True)
        joint_figure.savefig(folder / "pareto_af16_joint.png", dpi=240)
