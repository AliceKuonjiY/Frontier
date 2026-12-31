"""Static charts for paired Poisson arrivals. Share axes, markers and labels with AF16."""
from collections import defaultdict

import matplotlib as mpl
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, StrMethodFormatter

from experiments.qps.online import peak
from frontier.performance.hpp2_tile import tile_caption
from frontier.performance.kv_policy import scenario_label
from .chart import ASIDE, INK, LEFT, RIGHT, SLATE, STYLES, _annotate_c, _figure, _font, _label, _rule


TITLES = {
    "": "全 H200 扫描 21 种配比，混合组扫描 3 种配比（F = 8）",
    "paired_f8": "两组均固定 F = 8，分别扫描 3 种 P、A 配比",
    "fixed_p4a4f8": "两组均固定 P4 / A4 / F8，仅替换 Decode FFN 的硬件",
}


def _scenario(fig, meta, x, y):
    label = scenario_label(meta)
    if label:
        _label(fig, x, y, "情景假设 · " + label, 10, INK, True, align="right")


def sidebar(fig, r, y):
    name, color, _ = STYLES[r["group"]]
    _label(fig, ASIDE, y, name + "  ·  筛选后吞吐峰值", 12.1, color, True)
    _label(fig, ASIDE, y-.055, f"{r['tps']:,.0f} TPS", 21.5, color, True)
    concurrency = f"     C = {r['c_mean']:.1f}" if "c_mean" in r else ""
    _label(fig, ASIDE, y-.104, f"{r['qps']} QPS{concurrency}", 12.3, color, True)
    _label(fig, ASIDE, y-.150, f"P{r['p']} / A{r['a']} / F{r['f']}", 13.5, INK, True)
    _label(fig, ASIDE, y-.190, f"{r['tps_user']:.1f} TPS/user", 11.6, INK, True)
    _label(fig, ASIDE, y-.227, f"平均 TTFT    {r['ttft_ms']:,.1f} ms", 10.6)
    _label(fig, ASIDE, y-.258, f"平均 TPOT   {r['tpot_ms']:.2f} ms", 10.6)


def decorate(fig, groups, meta, joint):
    _label(fig, .048, .936, "16 卡 AF 分离的 Decode 帕累托前沿（泊松到达）", 21.8, INK, True)
    tile = tile_caption(meta)
    title = tile or "理想全驻留仿真"
    _label(fig, .954, .935, f"Qwen3-4B    /    Frontier V7.1 {title}", 11.5, align="right")
    if meta["paired_labels"]:
        _label(fig, .048, .878,
               "点旁标注为  QPS / C。QPS 为目标到达率，C 为统计窗口内的平均在途请求数（含排队）。", 11.5, INK)
        _label(fig, .954, .878, TITLES[meta["view"]], 10.6, align="right")
    else:
        _label(fig, .048, .878, "前沿点旁的数字表示目标 QPS（每秒到达的请求数）。"
               + TITLES[meta["view"]] + "。", 11.5)
    for i, (name, color, mark) in enumerate(STYLES.values()):
        x = LEFT + .121 * i
        fig.add_artist(Line2D([x, x+.014, x+.028], [.823]*3, transform=fig.transFigure,
                              color=color, lw=2.1, marker=mark, ms=7, markevery=[1],
                              mec="white", mew=.8))
        _label(fig, x+.035, .823, name, 11.2, INK)
    legend_right = .60 if meta.get("kv_policy") else RIGHT
    _label(fig, legend_right, .823, "浅色为通过筛查的点，实线连接组内前沿", 10, align="right")
    _scenario(fig, meta, .954, .823)
    sidebar(fig, peak(groups["h200"]), .754)
    _rule(fig, ASIDE, .947, .466)
    sidebar(fig, peak(groups["hpp2"]), .433)
    _rule(fig, .048, .954, .144)
    rates, seeds = meta["qps"], meta["seeds"]
    _label(fig, .048, .112,
           f"目标 {min(rates)}–{max(rates)} QPS，共 {len(rates)} 档。输入 {meta['prompt']}、输出 {meta['output']} token。"
           f"每轮预热 {meta['warmup_s']} 秒，统计 {meta['window_s']} 秒内发出的 token，"
           f"各指标取 {len(seeds)} 个随机种子的中位数。", 10.6)
    _label(fig, .048, .076,
           "每用户速度 = 1000 / 平均 TPOT（ms）。仅保留未超过理论上限且至少 80% 的轮次通过积压筛查的配置。"
           "P、A、F 分别表示预填充、解码注意力和 FFN 卡数。", 10.2)
    estimate = "HPP2 按 FP16 GEMM 周期估算，未经实机验证。" if tile else "HPP2 为 SOL 估算。"
    _label(fig, .048, .040,
           "混合组使用 8 张 HPP2 执行 FFN，FP8 权重与 BF16 激活驻留片上。A–F 仅计 Direct M2N，每个 A 副本每方向 18 GB/s。"
           f"H200 经实测校准，{estimate}", 10.1)


def figure(rows, meta, name):
    selected = [r for r in rows if r["eligible"]]
    groups = {g: [r for r in selected if r["group"] == g] for g in STYLES}
    if not all(groups.values()):
        raise ValueError("Both groups need at least one eligible point")
    frontier = [r for r in selected if r["group_frontier"]]
    paired = all("c_mean" in r for r in frontier)
    if not paired and any("c_mean" in r for r in frontier):
        raise ValueError("Incomplete concurrency measurements")
    return _figure(selected, groups, dict(meta, view=name, paired_labels=paired), False,
                   decorate=decorate, key="qps_c" if paired else "qps")


def draw(rows, folder, meta, name):
    with mpl.rc_context({"font.family": _font(), "axes.unicode_minus": False,
                         "pdf.fonttype": 42, "svg.fonttype": "path",
                         "svg.hashsalt": "Frontier-V7.1-Poisson", "path.simplify": False}):
        fig = figure(rows, meta, name)
        fig.savefig(folder / "pareto_poisson.png", dpi=240)
        fig.savefig(folder / "pareto_poisson.svg", metadata={"Date": None})
        fig.savefig(folder / "pareto_poisson.pdf", metadata={"CreationDate": None})


def layout_pairs(rows):
    """Pair identical P/A/F layouts first, then H200 layouts of similar decode width."""
    layouts = defaultdict(list)
    for r in rows:
        if r["eligible"]:
            layouts[(r["group"], r["p"], r["a"], r["f"])].append(r)
    common = [key[1:] for key in layouts if key[0] == "hpp2" and ("h200", *key[1:]) in layouts]
    pairs = [(layouts.pop(("h200", *s)), layouts.pop(("hpp2", *s)))
             for s in sorted(common, key=lambda s: (abs(s[0]-4), s))]
    remaining = [layouts[k] for k in sorted(layouts, key=lambda k: (-k[2], k[1], k[3]))]
    return pairs + [remaining[i:i+2] for i in range(0, len(remaining), 2)]


def layout_page(pair, page, count, meta):
    """Expose even the dominated background points without printing over other layouts."""
    fig = Figure(figsize=(15.6, 9.4), dpi=120, facecolor="white")
    FigureCanvasAgg(fig)
    _label(fig, .045, .938, "各卡数配比下的解码性能", 21, INK, True)
    _label(fig, .958, .936, f"Frontier V7.1    /    Qwen3-4B    /    {page:02d}   ·   {count:02d}",
           11, align="right")
    _label(fig, .045, .882, "每个点标注目标 QPS / 平均并发数 C。C 包含排队和执行中的请求，按在途时间计算。"
           "两图使用相同的坐标范围。", 11, SLATE)
    _scenario(fig, meta, .958, .882)
    _rule(fig, .045, .958, .845)
    xs = [r["tps_user"] for panel in pair for r in panel]
    ymax = max(r["tps"] for panel in pair for r in panel)
    pad = max(max(xs)-min(xs), max(xs)*.25) * .21
    for i, panel in enumerate(pair):
        g = panel[0]["group"]
        label, color, marker = STYLES[g]
        p, a, f = (panel[0][k] for k in ("p", "a", "f"))
        left = .084 + i * .479
        _label(fig, left, .797, f"{label}    ·    P{p} / A{a} / F{f}", 14.4, color, True)
        _label(fig, left+.389, .797, f"{len(panel)} 个点", 10.5, align="right")
        ax = fig.add_axes([left, .205, .389, .543])
        ax.set_xlim(max(0, min(xs)-pad), max(xs)+pad)
        ax.set_ylim(0, ymax*1.065)
        ax.set_axisbelow(True)
        ax.grid(color="#DFE6ED", lw=.65)
        for edge, spine in ax.spines.items():
            spine.set_visible(edge in ("left", "bottom"))
            spine.set_color("#B9C9D6")
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(MaxNLocator(nbins=6, integer=True))
            axis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.tick_params(colors=SLATE, length=0, labelsize=10, pad=6)
        ax.set_xlabel("每用户解码速度（TPS/user）", color=INK, fontsize=11, weight="bold", labelpad=9)
        ax.set_ylabel("整机输出吞吐（TPS）", color=INK, fontsize=11, weight="bold", labelpad=9)
        ordered = sorted(panel, key=lambda r: -r["qps"])
        coords = [(r["tps_user"], r["tps"]) for r in ordered]
        ax.plot(*zip(*coords), color=color, lw=1.35, alpha=.66, zorder=2)
        ax.scatter(*zip(*coords), marker=marker, color=color, s=27, edgecolors="white", lw=.75, zorder=4)
        # Reuse the annotation layout only. Never change the exported dominance flags.
        labels = [dict(r, group_frontier=True) for r in ordered]
        _annotate_c(ax, {g: labels}, {g: coords}, [], False, "qps_c")
    _rule(fig, .045, .958, .108)
    _label(fig, .045, .077, "各配比保留所有通过积压筛查的点，包括总图中的浅色散点。连线按目标 QPS 排列，仅用于显示负载变化。", 10.5)
    tile = tile_caption(meta)
    model = f"{tile}（FP16 GEMM 周期代理）" if tile else "理想全驻留 SOL"
    _label(fig, .045, .042, f"泊松到达，预热 {meta['warmup_s']} 秒，统计 {meta['window_s']} 秒。"
           f"各指标取 {len(meta['seeds'])} 个种子的中位数。混合组按{model}估算，A–F 仅计 Direct M2N。", 10.5)
    return fig


def draw_layouts(rows, path, meta):
    pairs = layout_pairs(rows)
    if not pairs:
        return
    with mpl.rc_context({"font.family": _font(), "pdf.fonttype": 42, "path.simplify": False}), \
            PdfPages(path, metadata={"Title": "Frontier V7.1 · 按配比标注 QPS 与 C", "CreationDate": None}) as pdf:
        for i, pair in enumerate(pairs, 1):
            pdf.savefig(layout_page(pair, i, len(pairs), meta))
