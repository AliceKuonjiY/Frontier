"""Write an offline, interactive two-objective AF chart from scored V7 runs.

Adapted from AI Lab HPP2sim 08fe5d19501d9319f2481888c54e76742117dc49,
scripts/report/build_pareto.py and frontend/pareto_explorer.html.
Keep the SVG viewer, selection, grouping and skyline scan. Maximize BOTH axes,
group by hardware, never inject a preview series, and keep all configurations
at coincident coordinates. No model fitting or simulation happens in the page.
"""
import json
import math
from pathlib import Path
from frontier.performance.sol_options import sol_caption


# Only the applicable labels are embedded in each offline report. In particular,
# the residency experiment has no post hoc capacity filter.
LEGACY_VIEWS = {
    "all": ("全部配比", "HPP2 权重全驻留上界。在本次扫描中，混合组只有 F=8 的配置满足 192 MiB/die 的诊断假设。"),
    "capacity": ("HPP2 限 192 MiB/die", "HPP2 按 192 MiB/die 筛选，仅 F=8 通过。全 H200 保留全部配比。"),
    "paired": ("两组均固定 F=8", "F=8 配对比较，HPP2 按 192 MiB/die 诊断假设。"),
}
IDEAL_VIEWS = {
    "all": ("各组可选配比", "全 H200 扫描全部配比，混合组固定 F=8。"),
    "paired": ("两组均固定 F=8", "两组均固定 F=8，扫描相同的 P、A 配比。"),
    "fixed": ("两组均为 P4/A4/F8", "两组均固定 P4/A4/F8，仅改变并发 C。"),
}
LEGACY_NOTE = ("HPP2 采用 SOL 估算，假设权重全驻 SRAM。A–F 采用 Direct M2N，"
               "不计权重流式加载与 PCIe 端点的激活搬运。")
IDEAL_NOTE = ("HPP2 采用 SOL 估算。A–F 仅计 Direct M2N 通信，无权重流式加载和 PCIe 激活搬运。"
              "片上 SRAM 可分配 170 MiB/die，额外规划预留为 0。保守峰值包含所有 A 副本的在途批次缓冲。")


def render(rows, dest, meta):
    """Embed only per-configuration data in a standalone HTML file."""
    ideal = bool(meta.get("ideal"))
    strict = bool(meta.get("strict"))
    capacity = bool(meta.get("capacity")) and not ideal
    fixed = ideal and bool(meta.get("fixed"))
    default = "fixed" if fixed else "paired" if strict else "capacity" if capacity else "all"
    views = IDEAL_VIEWS if ideal else LEGACY_VIEWS
    if ideal and default != "all":
        views = {default: views[default]}
    items = []
    for r in rows:
        observed = {k: float(r[k]) for k in ("tps", "tps_user", "ttft_ms", "tpot_ms", "e2e_ms")}
        counts = {k: int(r[k]) for k in ("p", "a", "f", "c")}
        if (r["group"] not in ("h200", "hpp2") or min(counts.values()) < 1
                or any(v != float(r[k]) for k, v in counts.items())
                or counts["p"] + counts["a"] + counts["f"] != 16):
            raise ValueError("Expected a 16-card H200 or H200 + HPP2 configuration")
        if any(not math.isfinite(v) or v <= 0 for v in observed.values()):
            raise ValueError("Expected positive finite TPS and latency measurements")
        if r["group"] == "hpp2" and "hpp2_sram_mib_per_die" in r:
            observed["sram"] = float(r["hpp2_sram_mib_per_die"])
            if ideal and "hpp2_free_mib_per_die" in r:
                observed["free"] = float(r["hpp2_free_mib_per_die"])
        if "f_tp" in r and "f_replicas" in r:
            counts.update(f_tp=int(r["f_tp"]), f_replicas=int(r["f_replicas"]))
        items.append(dict(group=r["group"], **counts, **observed))
    if not items:
        raise ValueError("No simulated configurations to plot")
    speed, delay = float(meta["bandwidth_GBps"]), float(meta["hop_us"])
    if not (math.isfinite(speed) and speed > 0 and math.isfinite(delay) and delay >= 0):
        raise ValueError("Invalid M2N link configuration")
    data = dict(rows=items, bandwidth_GBps=speed, hop_us=delay, strict=strict, capacity=capacity,
                ideal=ideal, fixed=fixed, defaultView=default, limit=170 if ideal else 192,
                notes={key: note for key, (_, note) in views.items()})
    options = "\n".join(f'<option value="{key}">{label}</option>' for key, (label, _) in views.items())
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    note = IDEAL_NOTE if ideal else LEGACY_NOTE
    if "sol" in meta:
        note += " SOL 参数采用" + sol_caption(meta) + "。"
    html = HTML.replace("__VIEWS__", options).replace("__HPP2_NOTE__", note)
    if meta.get("model_revision") == "V7.1":
        html = html.replace("Frontier V7", "Frontier V7.1")
    Path(dest).write_text(html.replace("__PAYLOAD__", payload.replace("<", "\\u003c")),
                          encoding="utf-8", newline="\n")


HTML = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="light">
<title>16 卡 AF 分离的 Decode 帕累托前沿 · Frontier V7</title>
<style>
:root{--ink:#142b3b;--soft:#526776;--rule:#dbe4ea;--orange:#bd530f;--accent:#006d71}
*{box-sizing:border-box}
[hidden]{display:none!important}
body{margin:0;background:#f2f5f7;color:var(--ink);font:14px/1.55 "Segoe UI","Microsoft YaHei","PingFang SC","Noto Sans CJK SC",sans-serif;font-variant-numeric:tabular-nums}
main{margin:clamp(0px,2vw,30px) auto;max-width:1350px;background:white;padding:clamp(16px,3vw,42px);box-shadow:0 5px 34px #1634440a}
h1,h2,p{margin:0}
h1{font-size:clamp(22px,2.4vw,32px);line-height:1.4}
.head,.bar,.choices,.check,.legend,.filters,.labels,.row{display:flex;align-items:center;flex-wrap:wrap}
.head,.bar,.legend,.row{justify-content:space-between;gap:8px 18px}
.eyebrow{font-size:14px;font-weight:600;letter-spacing:.02em;color:var(--soft)}
.sub{color:var(--soft);margin:10px 0 18px}
.bar{padding:12px 0;border-block:1px solid var(--rule)}
button,select,input{font:inherit;color:inherit;accent-color:var(--accent);cursor:pointer}
input[type=checkbox]{width:16px;height:16px;margin:0}
button,select{border:1px solid #bdccd4;border-radius:5px;background:white;padding:5px 11px}
button:hover,select:hover{background:#f2f7fa}
:focus-visible{outline:2px solid var(--accent);outline-offset:3px}
.choices,.filters{gap:12px 22px}
.check{gap:8px;cursor:pointer;font-weight:600}
.check:has(input:not(:checked)){color:#6a7a87}
.check:has(input:not(:checked)) .key{opacity:.35}
.key{display:inline-block;width:26px;height:2.5px;background:var(--c);position:relative}
.key:before{content:"";position:absolute;left:8px;top:-4px;border:1px solid white;width:9px;height:9px;background:var(--c);border-radius:50%}
.diamond:before{border-radius:1px;transform:rotate(45deg)}
.joint-key{width:22px;border-top:2px dashed var(--ink)}
#reset{color:var(--accent);font-weight:600}
.legend{color:var(--soft);font-size:13px;margin:16px 0 4px}
#count{color:var(--ink);font-weight:600}
.chart{display:grid;grid-template-columns:minmax(0,1fr) minmax(248px,23%);gap:clamp(18px,2vw,38px)}
.frame{position:relative;min-width:0}
#plot{display:block;width:100%;height:clamp(420px,43vw,570px);overflow:visible}
#plot text{fill:var(--soft);font-size:12px;pointer-events:none}
#plot .axis{fill:var(--ink);font-size:14px;font-weight:650}
#plot .point{cursor:pointer;outline:none}
.pin-ring{stroke:none;fill:none;pointer-events:none}
.point:is(:hover,:focus-visible,[aria-pressed=true]) .pin-ring{stroke:var(--ink);stroke-width:1.7px}
#tip,#empty{position:absolute;pointer-events:none}
#empty{inset:36% 10% auto;text-align:center;background:white;padding:18px}
#tip{background:#0e2739f2;color:white;white-space:pre-line;font-size:13px;line-height:1.7;padding:10px 13px;border-radius:6px;max-width:98%;box-shadow:0 4px 18px #00141e24}
#peaks{align-self:center;display:grid}
.peak{text-align:left;border:0;border-top:3px solid var(--c);border-radius:0;padding:16px 0 22px;display:grid;gap:4px;line-height:1.55}
.peak:hover{background:linear-gradient(90deg,transparent,#f6f9fb)}
.peak-label,.value{color:var(--c);font-weight:700}
.peak-label{font-size:15px}
.value{font-size:clamp(24px,2.2vw,30px);letter-spacing:.01em}
.value small{font-size:16px}
.spec{font-weight:700;font-size:17px;margin-top:5px}
.meta{font-size:13px;color:var(--soft)}
#inspector{border-left:4px solid var(--c);padding:14px 18px;margin:10px 0 16px;background:#f4f7fa}
h2{font-size:16px}
.labels{gap:6px 23px;margin-top:8px}
.labels b{font-weight:650}
.labels span{color:var(--soft)}
.labels b,.labels strong{color:var(--ink)}
#choice select{max-width:100%;font-size:13px}
footer{font-size:13px;color:var(--soft);border-top:1px solid var(--rule);padding-top:14px;display:grid;gap:4px}
details{border-top:1px solid var(--rule);margin-top:15px;padding-top:12px}
summary{cursor:pointer;font-weight:600}
.scroll{overflow:auto;max-height:350px;margin-top:8px}
table{width:100%;font-size:13px;text-align:right;border-collapse:collapse;white-space:nowrap}
th,td{padding:8px 10px;border-bottom:1px solid #e5ecf0}
th{position:sticky;top:0;background:#eef3f6}
td:first-child,th:first-child{text-align:left}
tbody tr:hover{background:#f7fafb}
td button{padding:0;border:0;color:var(--c);font-weight:600}
@media(max-width:900px){
main{margin:0}
.chart{grid-template-columns:1fr;gap:7px}
#peaks{grid-template-columns:repeat(auto-fit,minmax(min(225px,100%),1fr));gap:14px}
#plot{height:clamp(360px,58vw,480px)}
}
@media(max-width:500px){
.choices,.filters{gap:10px 15px}
#plot text{font-size:11px}
#plot .axis{font-size:12px}
#peaks{grid-template-columns:repeat(auto-fit,minmax(min(148px,100%),1fr))}
.peak-label,.meta{font-size:12px}
.peak{font-size:13px;padding:9px 0 16px}
.value{font-size:21px}
.value small{font-size:13px}
.spec{font-size:14px}
}
@media print{
body{background:white}
main{padding:0;margin:0;box-shadow:none}
#reset,details,#inspector,.pin-ring,#tip{display:none!important}
}
</style>
</head>
<body>
<main>
<header class="head"><h1>16 卡 AF 分离的 Decode 帕累托前沿</h1>
<div class="eyebrow">Qwen3-4B　 /　 Frontier V7 扩展仿真</div></header>
<p class="sub">P 为 Prefill，A 为 Decode Attention，F 为 Decode FFN。数字表示物理卡数，P + A + F = 16，D = A + F。</p>
<p id="scope" style="color:var(--orange);font-weight:600;margin:-9px 0 12px"></p>
<section class="bar" aria-label="筛选仿真点">
<div class="choices" id="modes"></div>
<div class="filters">
<label id="view-label">比较范围　<select id="view" aria-label="选择配比范围">
__VIEWS__
</select></label>
<label>并发 C　<select id="concurrency" aria-label="筛选同时到达的请求数"><option value="">全部</option></select></label>
<label class="check"><input id="joint" type="checkbox"><i class="joint-key"></i>联合前沿</label>
<button id="reset" type="button">重置</button>
</div>
</section>
<div class="legend"><span id="count" aria-live="polite"></span><span>淡色为全部仿真点，实线连接组内前沿。悬停查看，点击锁定。</span></div>
<div class="chart">
<div class="frame">
<svg id="plot" aria-label="每用户解码速度与整机输出吞吐的帕累托前沿" role="group"></svg>
<div id="tip" role="tooltip" hidden></div><div id="empty" hidden>请选择至少一个硬件组。</div>
</div>
<aside id="peaks" aria-label="当前筛选条件下各组吞吐峰值"></aside>
</div>
<section id="inspector" aria-label="已锁定的仿真配置" hidden>
<div class="row">
<h2 id="record"></h2><label id="choice">重合配置　<select id="detail-record"></select></label>
<button id="close" type="button">取消锁定</button>
</div>
<div class="labels" id="stats"></div>
</section>
<footer>
<p id="workload"></p>
<p>两组 P、A 均用 H200，F 分别用 H200 或 HPP2。H200 采用实测校准，__HPP2_NOTE__</p>
<p>横轴为 1000 ÷ 平均 TPOT（ms），纵轴为整波输出 token 数 ÷ 整波耗时（s）。两轴越大越好，联合前沿按当前可见配置重算。连线仅作引导。</p>
<p>两组统一使用 V7 的跨节点 KV 计时。单个 A 副本最多同时处理 32 个请求，超出的请求按先后顺序排队。各点为模型预测，未经异构实机验证。等物理卡数不代表等成本或等功耗。</p>
</footer>
<details>
<summary>查看筛选后的配置明细</summary>
<div class="scroll">
<table><thead><tr><th>硬件组</th><th>P / A / F</th><th>C</th><th>TPS/user</th><th>整机 TPS</th><th>TTFT (ms)</th><th>TPOT (ms)</th><th>E2E (ms)</th><th>组内前沿</th><th>联合前沿</th></tr></thead><tbody id="records"></tbody></table>
</div>
</details>
<noscript>请启用浏览器 JavaScript 以显示离线图表。</noscript>
</main>
<script type="application/json" id="dataset">__PAYLOAD__</script>
<script>
"use strict";
// SVG interaction and frontier scan adapted from HPP2sim 08fe5d1, scripts/report/build_pareto.py.
const data = JSON.parse(document.getElementById("dataset").textContent);
const modes = [
  {id:"h200",label:"全 H200",color:"#2157a6"},
  {id:"hpp2",label:"H200 + HPP2",color:"#bd530f"}
];
const $ = id => document.getElementById(id);
const formats = [0,1,2,3,4].map(digits => new Intl.NumberFormat("zh-CN", {
  minimumFractionDigits:digits, maximumFractionDigits:digits
}));
const number = (value, digits=0) => formats[digits].format(value);
function element(tag, text, cls) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (cls) node.className = cls;
  return node;
}
function svgElement(parent, tag, attrs, text) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
  if (text !== undefined) node.textContent = text;
  parent.append(node);
  return node;
}

// Coalesce exact coordinates, never rounded display values. Sorting both
// objectives descending makes equal-x and equal-y dominated points drop out.
const keyOf = r => r.tps_user + "/" + r.tps;
function groupedPoints(rows) {
  const byCoordinate = new Map();
  for (const r of rows) {
    const key = keyOf(r);
    if (!byCoordinate.has(key)) byCoordinate.set(key, {key,x:r.tps_user,y:r.tps,rows:[]});
    byCoordinate.get(key).rows.push(r);
  }
  return [...byCoordinate.values()].sort((a,b) => b.x-a.x || b.y-a.y);
}
function frontier(points) {
  const result = [];
  let highest = -Infinity;
  for (const p of points) {
    if (p.y <= highest) continue;
    result.push(p);
    highest = p.y;
  }
  return result;
}
function visibleSeries(pool) {
  const series = [], c = $("concurrency").value;
  for (const m of modes) {
    if (!m.input.checked) continue;
    const rows = pool.filter(r => r.group === m.id && (!c || r.c === Number(c)));
    if (!rows.length) continue;
    const points = groupedPoints(rows);
    series.push({...m, rows, points, front:frontier(points)});
  }
  return series;
}

const mode = row => modes.find(m => m.id === row.group);
const config = r => "P" + r.p + "/A" + r.a + "/F" + r.f;
const label = r => mode(r).label + " · " + config(r) + " · C=" + r.c;
function sramText(r) {
  if (data.ideal) return "SRAM 保守峰值 "+number(r.sram,2)+" MiB/die"+
    (r.free == null ? "" : "，余量 "+number(r.free,2)+" MiB/die");
  return "SRAM 需求 "+number(r.sram,1)+" MiB/die（"+(r.sram > data.limit ? "超出 " : "≤ ")+data.limit+"）";
}
function pointText(row, copies) {
  return label(row) + "\n" + number(row.tps_user,2) + " TPS/user　" + number(row.tps,1) + " TPS\n" +
    "TTFT " + number(row.ttft_ms,2) + " ms　TPOT " + number(row.tpot_ms,3) + " ms\n" +
    "E2E " + number(row.e2e_ms,2) + " ms" +
    (row.f_tp ? "\nF 采用 TP"+row.f_tp+" × "+row.f_replicas+" 副本" : "") +
    (row.sram ? "\n"+sramText(row) : "") +
    (copies > 1 ? "\n此坐标含 " + copies + " 条配置，点击切换" : "");
}
function showTip(text, marker) {
  const tip = $("tip"), frame = tip.parentElement.getBoundingClientRect();
  const b = marker.getBoundingClientRect();
  tip.textContent = text;
  tip.hidden = false;
  const rightLimit = frame.width-tip.offsetWidth-4;
  tip.style.left = Math.max(3,Math.min(rightLimit,b.right-frame.left+6)) + "px";
  const y = b.top-frame.top;
  tip.style.top = (y > tip.offsetHeight+8 ? y-tip.offsetHeight-4 : y+b.height+5) + "px";
}

let selected = null;
let allPoints = new Map();
function pinPoint(row) {
  selected = row;
  $("tip").hidden = true;
  $("inspector").hidden = !row;
  for (const g of $("plot").querySelectorAll(".point")) {
    g.setAttribute("aria-pressed", !!row && g.dataset.key === row.group + "/" + keyOf(row));
  }
  if (!row) return;
  $("inspector").style.setProperty("--c",mode(row).color);
  $("record").textContent = label(row);
  const same = allPoints.get(keyOf(row)).rows;
  $("choice").hidden = same.length === 1;
  const select = $("detail-record");
  select.replaceChildren(...same.map((r,i) => new Option(label(r),i)));
  select.value = same.indexOf(row);
  select.onchange = () => pinPoint(same[select.value]);
  $("stats").replaceChildren();
  for (const [name,value] of [
    ["TPS/user",number(row.tps_user,3)], ["整机 TPS",number(row.tps,2)],
    ["TTFT",number(row.ttft_ms,3)+" ms"], ["TPOT",number(row.tpot_ms,4)+" ms"],
    ["E2E",number(row.e2e_ms,3)+" ms"], ["P∶D",row.p+"∶"+(row.a+row.f)],
    ["A∶F",row.a+"∶"+row.f]
  ]) {
    const span = element("span",name+" ");
    span.append(element("b",value));
    $("stats").append(span);
  }
  if (row.f_tp) $("stats").append(element("span","F 采用 TP"+row.f_tp+" × "+row.f_replicas+" 副本"));
  if (row.sram) $("stats").append(element("strong",sramText(row)));
}
function showStats(series, joint) {
  $("peaks").replaceChildren();
  $("records").replaceChildren();
  const jointKeys = new Set(joint.map(p => p.key));
  for (const s of series) {
    const tied = s.front[s.front.length-1].rows;
    const best = [...tied].sort((a,b)=>a.c-b.c || a.p-b.p || a.a-b.a)[0];
    const peak = element("button",undefined,"peak");
    peak.style.setProperty("--c",s.color);
    peak.title = "点击查看峰值配置及延迟";
    const value = element("span",number(best.tps),"value");
    value.append(element("small"," TPS"));
    peak.append(element("span",s.label+"　·　吞吐峰值","peak-label"),value,
      element("span",number(best.tps_user,1)+" TPS/user　 ·　 C="+best.c),
      element("span",config(best),"spec"),
      element("span","P∶D = "+best.p+"∶"+(best.a+best.f)+"　 A∶F = "+best.a+"∶"+best.f,"meta"),
      element("span","TTFT "+number(best.ttft_ms,1)+" ms　TPOT "+number(best.tpot_ms,2)+" ms","meta"),
      element("span","E2E "+number(best.e2e_ms,1)+" ms　·　"+s.front.length+" 个前沿点","meta"));
    if (best.sram) peak.append(element("span",sramText(best),"meta"));
    peak.onclick = () => pinPoint(best);
    $("peaks").append(peak);
    const ownKeys = new Set(s.front.map(p => p.key));
    for (const r of s.rows) {
      const tr = element("tr"), first = element("td"), button = element("button",s.label);
      button.style.setProperty("--c",s.color);
      button.onclick = () => {
        pinPoint(r);
        $("inspector").scrollIntoView({block:"nearest"});
      };
      first.append(button);
      tr.append(first);
      for (const cell of [config(r),r.c,number(r.tps_user,3),number(r.tps,2),number(r.ttft_ms,3),
        number(r.tpot_ms,4),number(r.e2e_ms,3),ownKeys.has(keyOf(r))?"是":"—",jointKeys.has(keyOf(r))?"是":"—"]) {
        tr.append(element("td",cell));
      }
      $("records").append(tr);
    }
  }
}

// Keep both scales anchored at zero and fixed for comparable filtered views.
function axis(values, tickCount) {
  const max = Math.max(...values)*1.025;
  const rough = max/tickCount;
  const power = Math.pow(10,Math.floor(Math.log10(rough)));
  const unit = [1,2,2.5,5,10].find(x => x >= rough/power) || 10;
  const step = unit * power;
  const ticks = [];
  for (let i=0; i<=Math.floor(max/step); i++) ticks.push(i*step);
  return {upper:max,ticks};
}
function plotSeries(series, joint) {
  const plot = $("plot"), tip = $("tip");
  const focusedKey = plot.contains(document.activeElement) ? document.activeElement.dataset.key : null;
  plot.replaceChildren();
  tip.hidden = true;
  const frame = plot.getBoundingClientRect(), w = frame.width, h = frame.height;
  if (!w || !h) return;
  plot.setAttribute("viewBox","0 0 "+w+" "+h);
  const left = w<430 ? 62 : 76, top = 18, right = w-20, bottom = h-53;
  const ax = axis(data.rows.map(r=>r.tps_user), Math.max(3,Math.floor((right-left)/66)));
  const ay = axis(data.rows.map(r=>r.tps), Math.max(4,Math.floor((bottom-top)/55)));
  const px = x => left+x/ax.upper*(right-left);
  const py = y => bottom-y/ay.upper*(bottom-top);
  const tick = v => number(v,Number.isInteger(v)?0:1);
  for (const x of ax.ticks) {
    svgElement(plot,"line",{x1:px(x),x2:px(x),y1:top,y2:bottom,stroke:x?"#e4eaef":"#9caeba"});
    svgElement(plot,"text",{x:px(x),y:bottom+19,"text-anchor":"middle"},tick(x));
  }
  for (const y of ay.ticks) {
    svgElement(plot,"line",{x1:left,x2:right,y1:py(y),y2:py(y),stroke:y?"#e4eaef":"#9caeba"});
    svgElement(plot,"text",{x:left-9,y:py(y)+4,"text-anchor":"end"},tick(y));
  }
  svgElement(plot,"text",{x:(left+right)/2,y:h-7,"text-anchor":"middle",class:"axis"},"TPS/user");
  svgElement(plot,"text",{transform:"translate(12 "+(top+bottom)/2+") rotate(-90)",
    "text-anchor":"middle",class:"axis"},"TPS");
  $("empty").hidden = !!series.length;
  $("empty").textContent = modes.some(m=>m.input.checked) ? "暂无匹配配置" : "请选择至少一个硬件组。";

  function line(points,color,dash="none") {
    const coords = points.map(p=>px(p.x)+","+py(p.y)).join(" ");
    svgElement(plot,"polyline",{points:coords,fill:"none",stroke:color,"stroke-width":dash==="none"?2.5:1.8,
      "stroke-linejoin":"round","stroke-dasharray":dash,"pointer-events":"none"});
  }
  for (const s of series) line(s.front,s.color);
  if ($("joint").checked && joint.length) {
    line(joint,"#142b3b","6 5");
    for (const p of joint) svgElement(plot,"circle",{cx:px(p.x),cy:py(p.y),
      r:7.3,fill:"none",stroke:"#142b3b","stroke-width":1.2,"pointer-events":"none"});
  }
  function marker(s,p,isFront) {
    const row = p.rows[0], key = s.id+"/"+p.key;
    const text = pointText(row,allPoints.get(p.key).rows.length);
    const attrs = {transform:"translate("+px(p.x)+" "+py(p.y)+")",class:"point",role:"button",tabindex:"0",
      "data-key":key,"aria-controls":"inspector","aria-pressed":p.rows.includes(selected),"aria-label":text};
    const group = svgElement(plot,"g",attrs);
    svgElement(group,"circle",{r:isFront?7:4,fill:"transparent"});
    const radius = isFront ? 4.3 : 2.5;
    const diamond = s.id === "hpp2";
    const shape = diamond ? {x:-radius,y:-radius,width:2*radius,height:2*radius,transform:"rotate(45)"} : {r:radius};
    svgElement(group,diamond?"rect":"circle",{...shape,fill:s.color,"fill-opacity":isFront?1:0.19,
      stroke:isFront?"white":"none","stroke-width":1.15});
    svgElement(group,"circle",{r:isFront?9:6,class:"pin-ring"});
    const show = () => showTip(text,group);
    group.addEventListener("pointerenter",show);
    group.addEventListener("pointerleave",()=>{tip.hidden=true});
    group.addEventListener("focus",show);
    group.addEventListener("blur",()=>{tip.hidden=true});
    group.addEventListener("click",()=>pinPoint(row));
    group.addEventListener("keydown",e=>{
      if (e.key!=="Enter" && e.key!==" ") return;
      e.preventDefault();
      pinPoint(row);
    });
    if (key === focusedKey) group.focus({preventScroll:true});
  }
  for (const s of series) {
    const front = new Set(s.front);
    for (const p of s.points) if (!front.has(p)) marker(s,p,false);
  }
  for (const s of series) for (const p of s.front) marker(s,p,true);
}

let shown = [], jointFront = [];
function refresh() {
  const view = $("view").value;
  const pool = data.rows.filter(r => {
    if (view === "fixed") return r.p === 4 && r.a === 4 && r.f === 8;
    if (view === "paired") return r.f === 8;
    if (view === "capacity") return r.group === "h200" || r.sram <= data.limit;
    return !data.ideal || r.group === "h200" || r.f === 8;
  });
  $("scope").textContent = data.notes[view] + (data.ideal ?
    "混合组用 8 片 HPP2（TP16），36 层 FP8 FFN 权重常驻，BF16 激活保留在片上。" : "");
  const ratios = modes.map(m => m.label+" "+new Set(pool.filter(r=>r.group===m.id).map(config)).size+" 种配比");
  const levels = data.ideal ? "，共 "+new Set(pool.map(r=>r.c)).size+" 档并发" : "";
  $("workload").textContent = ratios.join("，")+levels+"。C 为同时到达的请求数。输入 512、输出 64 token。每个 A 副本使用独立 A–F 链路，每方向 "+
    data.bandwidth_GBps+" GB/s，单跳 "+data.hop_us+" μs，未计 F 侧共享带宽争用。";
  shown = visibleSeries(pool);
  const rows = shown.flatMap(s=>s.rows);
  const points = groupedPoints(rows);
  allPoints = new Map(points.map(p=>[p.key,p]));
  jointFront = frontier(points);
  $("count").textContent = rows.length+" 条配置　·　"+points.length+" 个坐标"+
    ($("joint").checked ? "　·　联合前沿 "+jointFront.length+" 点" : "");
  pinPoint(rows.includes(selected) ? selected : null);
  showStats(shown,jointFront);
  plotSeries(shown,jointFront);
}

for (const m of modes) {
  const check = element("label",undefined,"check");
  check.style.setProperty("--c",m.color);
  m.input = element("input");
  m.input.type = "checkbox";
  m.input.checked = true;
  m.input.onchange = refresh;
  check.append(m.input,element("i",undefined,m.id==="hpp2"?"key diamond":"key"),m.label);
  $("modes").append(check);
}
for (const c of [...new Set(data.rows.map(r=>r.c))].sort((a,b)=>a-b)) {
  $("concurrency").append(new Option(c,c));
}
if (data.ideal) document.title += " · 8 片 HPP2 TP16 全驻留";
if (data.fixed) document.title += "（P4/A4/F8）";
else if (data.strict) document.title += "（F=8）";
if (data.capacity) document.title += "（"+data.limit+" MiB）";
const defaultView = data.defaultView;
$("view-label").hidden = defaultView !== "all";
$("view").value = defaultView;
$("view").onchange = refresh;
$("concurrency").onchange = $("joint").onchange = refresh;
$("close").onclick = () => pinPoint(null);
$("reset").onclick = () => {
  for (const m of modes) m.input.checked = true;
  $("view").value = defaultView;
  $("concurrency").value = "";
  $("joint").checked = false;
  selected = null;
  refresh();
};
document.addEventListener("keydown", e => { if (e.key==="Escape") pinPoint(null); });
refresh();
new ResizeObserver(()=>plotSeries(shown,jointFront)).observe($("plot"));
</script>
</body>
</html>"""
