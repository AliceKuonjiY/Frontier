"""Self-contained, read-only viewer for the three scored AF16 Poisson sweeps."""
import json
import math
from html import escape
from pathlib import Path

from frontier.performance.hpp2_tile import tile_caption
from frontier.performance.kv_policy import scenario_label


def write(path, views, meta):
    """Keep the simulation's frontier flags. Selecting a load never rescales a run."""
    keys = ("", "paired_f8", "fixed_p4a4f8")
    fields = ("group p a f qps tps tps_user actual_qps ttft_ms tpot_ms e2e_ms "
              "ttft_p95_ms tpot_p95_ms growth output_ratio passed_seeds "
              "eligible group_frontier joint_frontier").split()
    if any(r.get("c_mean") is not None for rows in views.values() for r in rows):
        # Never substitute a count of arrivals or a Little's-law approximation.
        for rows in views.values():
            for r in rows:
                c = r.get("c_mean")
                if c is None or not math.isfinite(c) or c < 0:
                    raise ValueError("Expected a measured mean concurrency for each point")
        fields.append("c_mean")
    data = {k: [{f: r[f] for f in fields} for r in views[k]] for k in keys}
    if any(not rows or any(r["group"] not in ("h200", "hpp2") or
                           (r["group_frontier"] and not r["eligible"]) for r in rows)
           for rows in data.values()):
        raise ValueError("Expected nonempty Poisson views with screened frontiers")
    data["meta"] = {k: meta[k] for k in ("seeds", "warmup_s", "window_s", "guard_s",
                                          "prompt", "output", "bandwidth_GBps", "hop_us")}
    label = scenario_label(meta)
    if label:
        data["meta"]["kv_scenario"] = label
    tile = tile_caption(meta)
    if tile:
        data["meta"]["hpp2_scenario"] = tile
    estimate = " FP16 GEMM 周期估算分块耗时，FP8 权重与 BF16 激活驻留片上" if tile else "理想全驻留 SOL 估算"
    page = HTML.replace("__HPP2_ESTIMATE__", estimate)
    page = page.replace("__HPP2_LABEL__", "　 /　" + escape(tile) if tile else "")
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False)
    Path(path).write_text(page.replace("__DATA__", payload.replace("<", "\\u003c")), encoding="utf-8")


HTML = r"""<!doctype html>
<html lang="zh-CN"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>泊松到达下的 Decode 帕累托前沿 · Frontier V7.1</title>
<style>
*{box-sizing:border-box}
body{margin:0;color:#142b3b;font:14px/1.55 "Segoe UI","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1340px;margin:auto;padding:26px 4vw 50px}
header,.tools,.legend,nav,.rate,.datahead{display:flex;flex-wrap:wrap;align-items:center;gap:9px 20px}
header,.tools,.datahead{justify-content:space-between}
h1,h2,p{margin:0}h1{font-size:clamp(21px,2vw,30px);line-height:1.35}h2{font-size:18px}
p,header span,small,.hint{color:#506779}small{font-size:13px}
#intro{margin:8px 0 16px}
button,select{font:inherit;border:1px solid #bdccd5;border-radius:5px;background:white;color:inherit;padding:6px 12px;cursor:pointer}
nav{gap:6px}button[aria-pressed=true]{background:#16364d;color:white;border-color:#16364d}
button:hover,select:hover{border-color:#16364d}label{cursor:pointer}
input{vertical-align:middle;accent-color:#2456a9}
.legend{margin:14px 0 0;padding-top:12px;border-top:1px solid #d5e0e7}
.h200,.hpp2{font-weight:650}.h200{color:#2456a9}.hpp2{color:#b44c0c}
.h200:before{content:"●  "}.hpp2:before{content:"◆  "}
.scroll{overflow-x:auto}svg{display:block;min-width:310px;width:100%;touch-action:pan-x pan-y}
svg text{font-family:"Segoe UI","Microsoft YaHei",sans-serif}
svg .value{cursor:pointer;font-weight:650;paint-order:stroke;stroke:white;stroke-width:3px}
svg .value:hover,svg .value.active{fill:#132537;text-decoration:underline}
#peaks{display:flex;gap:10px 32px;flex-wrap:wrap;padding-top:10px;color:#506779;font-size:13px}
#peaks strong{color:#142b3b}#peaks span{white-space:nowrap}#peaks div{display:flex;flex-wrap:wrap;gap:1px 12px}
#tip{display:none;position:fixed;z-index:1;pointer-events:none;background:#fff;border:1px solid #c8d5de;
  border-radius:6px;box-shadow:0 4px 14px #18304518;padding:11px 14px;font-size:13px}
#tip b{display:block;font-size:14px;margin-bottom:4px}
#tip div{display:flex;justify-content:space-between;gap:22px}#tip span{color:#506779}
.datahead{border-top:1px solid #d5e0e7;padding:18px 0 12px;margin-top:12px}
table{border-collapse:collapse;width:100%;white-space:nowrap;font-size:13px}
th,td{padding:8px 10px;text-align:right;border-bottom:1px solid #e0e8ef}
th{color:#415b6d;background:#f0f5f9}th:nth-child(-n+2),td:nth-child(-n+2){text-align:left}
tbody tr:hover,tr.chosen{background:#eff6fb}tbody tr{cursor:pointer}
.bad{color:#884438}details{margin:20px 0 0;color:#506779}summary{cursor:pointer;font-weight:600;color:#142b3b}
details p{margin-top:6px}#status{margin:8px 0}.rate{gap:7px}
@media(max-width:700px){main{padding:18px 14px}nav button{font-size:13px;padding:5px 7px}.legend{gap:5px 12px}}
</style></head><body><main>
<header><h1>泊松到达下的 Decode 帕累托前沿</h1><span>Qwen3-4B　 /　Frontier V7.1　 /　16 卡__HPP2_LABEL__</span></header>
<p id="intro"></p>
<div class="tools">
<nav aria-label="配比范围">
<button data-view="">各组可选配比</button><button data-view="paired_f8">双方 F = 8</button>
<button data-view="fixed_p4a4f8">固定 P4 / A4 / F8</button></nav>
<div class="rate"><label for="rate">目标 QPS</label><select id="rate"></select>
<label><input type="checkbox" id="extra"> 显示未通过筛查的点</label></div>
</div>
<div class="legend"><span class="h200">全 H200</span><span class="hpp2">H200 + HPP2</span>
<small id="annotation"></small>
<small id="extraNote" hidden>灰叉表示未通过筛查。</small></div>
<div id="peaks"></div>
<div class="scroll" id="plot"><svg id="chart" role="img" aria-label="横轴为每用户解码速度，纵轴为整机输出吞吐"></svg></div>
<p class="hint">悬停点或标注可查看配比。选择一档 QPS 可逐点查看该档数据，点击空白处返回全部前沿。明细表可横向滑动。</p>
<div class="datahead"><h2 id="caption"></h2><small>按各组每用户解码速度降序排列，时间单位为 ms</small></div>
<div class="scroll"><table><thead><tr><th>设备</th><th>P / A / F</th><th>目标 QPS</th>
<th id="concurrency">平均在途 C</th><th>实际 QPS</th><th>整机 TPS</th><th>TPS/user</th><th>平均 TTFT</th><th>平均 TPOT</th>
<th>平均端到端</th><th>在途增量</th><th>通过轮数</th><th>状态</th></tr></thead><tbody id="rows"></tbody></table></div>
<p id="status" role="status"></p>
<details open><summary>实验与筛查口径</summary>
<p id="settings"></p>
<p id="definition">C 是窗口内平均同时在途的请求数，包含排队中的请求。对每个请求，计算它从到达到完成的时间段与统计窗口重叠了多久。累加这些时长，除以窗口时长，再取各轮中位数。C 可以是小数，实际批大小由调度决定。</p>
<p>整机 TPS 按窗口内实际输出的 token 数计算。时延统计跟踪窗口内到达的请求直至完成。各项取跨种子中位数，TPS/user 等于 1000 除以平均 TPOT。各组使用相同的到达轨迹。</p>
<p>在途增量为窗口末与窗口初未完成请求数之差。每轮要求增量不超过窗口到达数的 2%，输出量达到窗口到达需求的 98%。若在途数和分段平均 TTFT 均持续上升，增量上限收紧到 0.5%。</p>
<p>目标 QPS 不超过理论上界且至少 80% 的轮次通过筛查，才参与组内前沿计算。有限窗口无法保证长期稳定。选中 QPS 只突出该档并筛选下表，保留全部负载的前沿。</p>
<p id="model"></p></details>
</main><div id="tip"></div>
<script>
"use strict";
const data=__DATA__, meta=data.meta, el=id=>document.getElementById(id);
const svg=el("chart"), rate=el("rate"), extra=el("extra"), tip=el("tip");
const groups=["h200","hpp2"], names={h200:"全 H200",hpp2:"H200 + HPP2"}, colors={h200:"#2456a9",hpp2:"#b44c0c"};
const fmt=(v,d=1)=>v.toLocaleString("en-US",{minimumFractionDigits:d,maximumFractionDigits:d});
const hasC=Number.isFinite(data[""][0].c_mean);
const label=r=>hasC?r.qps+" / "+r.c_mean.toFixed(1):String(r.qps);
el("definition").hidden=el("concurrency").hidden=!hasC;
const split=r=>"P"+r.p+" / A"+r.a+" / F"+r.f;
const state=r=>!r.eligible?"未通过":r.group_frontier?"组内前沿":"通过";
const rates=[...new Set(data[""].map(r=>r.qps))].sort((a,b)=>a-b);
let view="", selected=null, dots=[], width=0, focus=null;
rate.add(new Option("全部",""));rates.forEach(q=>rate.add(new Option(q,q)));
el("settings").textContent="输入 "+meta.prompt+"、输出 "+meta.output+" token。预热 "+meta.warmup_s+" 秒，统计 "+meta.window_s+
 " 秒，窗口结束后继续发请求 "+meta.guard_s+" 秒。每档 "+meta.seeds.length+" 个随机种子。";
el("model").textContent="P、A、F 分别代表 Prefill、Decode Attention 和 Decode FFN 的物理卡数。混合组中仅 F 使用 8 张 HPP2。"+
 "A–F 仅计 Direct M2N，每个 A 副本每方向 "+meta.bandwidth_GBps+" GB/s，单跳 "+meta.hop_us+
 " μs。H200 经实测校准，HPP2 使用__HPP2_ESTIMATE__，异构结果未经实机验证。";
function node(tag,attrs,content){
 const n=document.createElementNS("http://www.w3.org/2000/svg",tag);
 for(const [k,v] of Object.entries(attrs)) n.setAttribute(k,v);
 if(content!==undefined)n.textContent=content;
 svg.append(n);return n;
}
function table(){
 const q=Number(rate.value), all=data[view].filter(r=>q?r.qps===q:r.group_frontier);
 const rows=all.filter(r=>extra.checked||r.eligible).sort((a,b)=>a.group.localeCompare(b.group)||b.tps_user-a.tps_user);
 el("caption").textContent=q?"目标 "+q+" QPS 的配置对比":"各组前沿明细";
 const hidden=all.length-rows.length;
 el("status").textContent="共显示 "+rows.length+" 个点。"+(hidden?"还有 "+hidden+" 个点未通过筛查，可勾选上方选项查看。":"");
 el("rows").replaceChildren();
 for(const r of rows){
  const tr=el("rows").insertRow();
  const cells=[names[r.group],split(r),r.qps,fmt(r.actual_qps,2),fmt(r.tps),fmt(r.tps_user,2),fmt(r.ttft_ms,2),
    fmt(r.tpot_ms,3),fmt(r.e2e_ms,2),r.growth,r.passed_seeds+"/"+meta.seeds.length,state(r)];
  if(hasC)cells.splice(3,0,r.c_mean.toFixed(1));
  cells.forEach(t=>tr.insertCell().textContent=t);
  tr.cells[0].className=r.group;
  if(!r.eligible)tr.cells[cells.length-1].className="bad";
  if(r===selected)tr.className="chosen";
  tr.onclick=()=>{selected=r;rate.value=r.qps;render();el("plot").scrollIntoView({block:"center"});};
 }
}
// Project ordered label centers onto the available vertical space, preserving
// a minimum baseline separation. Equal-QPS points stay individually addressable.
function pack(items,top,bottom,gap){
 const order=items.sort((a,b)=>a.y-b.y||a.x-b.x),blocks=[];
 gap=Math.min(gap,(bottom-top)/Math.max(order.length-1,1));
 order.forEach((d,i)=>{
  let value=d.y-i*gap,n=1;
  while(blocks.length&&blocks.at(-1).value>value){
    const prev=blocks.pop();
    value=(value*n+prev.value*prev.n)/(n+prev.n);n+=prev.n;
  }
  blocks.push({value,n});
 });
 const last=bottom-(order.length-1)*gap;
 let i=0;
 for(const {value,n} of blocks)for(let j=0;j<n;j++){
   order[i].v=Math.max(top,Math.min(value,last))+i*gap;i++;
 }
}
function uncross(column){
 // At a fixed QPS, nearly all of the dots may share the same vertical pixel.
 // Swapping two label slots shortens both crossing leaders in aggregate.
 const distance=(p,y)=>Math.hypot(p.u-p.x,p.y-y);
 for(let pass=0;pass<column.length;pass++){
  let swapped=false;
  for(let i=1;i<column.length;i++)for(let j=0;j<i;j++){
   const a=column[i],b=column[j];
   if(distance(a,b.v)+distance(b,a.v)+1e-7<distance(a,a.v)+distance(b,b.v)){
    [a.v,b.v]=[b.v,a.v];swapped=true;
   }
  }
  if(!swapped)return;
 }
}
function chart(){
 width=svg.clientWidth;
 const all=data[view], rows=all.filter(r=>extra.checked||r.eligible), load=Number(rate.value);
 const W=width,compact=W<680,fs=compact?10.5:12.5;
 const labelled=rows.filter(r=>load?r.qps===load:r.group_frontier);
 const count=Math.max(...groups.map(g=>labelled.filter(r=>r.group===g).length));
 const H=Math.max(130+count*(compact?16:18),compact?760:Math.max(680,Math.min(750,W*.60)));
 const L=compact?46:80,T=compact?48:34,B=H-62,R=W-(compact?13:28);
 svg.setAttribute("viewBox","0 0 "+W+" "+H);svg.style.height=H+"px";svg.replaceChildren();
 focus=null;
 const measure=document.createElement("canvas").getContext("2d");
 measure.font="650 "+fs+"px 'Segoe UI', sans-serif";
 const pad=16+Math.ceil(Math.max(0,...rows.map(r=>measure.measureText(label(r)).width)));
 const ticks=(max,n)=>{const t=max/n,f=10**Math.floor(Math.log10(t));return [1,1.5,2,2.5,3,4,5,6,8,10].find(k=>k*f>=t)*f;};
 const minDot=Math.min(...rows.map(r=>r.tps_user));
 const maxX=Math.max(...rows.map(r=>r.tps_user)),maxY=Math.max(...rows.map(r=>r.tps))*1.045;
 const minX=Math.min(0,minDot-pad*(maxX-minDot)/(R-L-2*pad));
 const stepX=ticks(maxX,compact?5:10);
 const X=v=>L+(v-minX)/(maxX-minX)*(R-L-pad),Y=v=>B-v/maxY*(B-T);
 const line=(x1,y1,x2,y2,stroke="#e2e9ef")=>node("line",{x1,y1,x2,y2,stroke});
 const txt=(x,y,s,attrs={})=>node("text",{x,y,fill:"#506779","font-size":compact?11:13,"text-anchor":"middle",...attrs},s);
 for(let k=0;k<=maxX;k+=stepX){line(X(k),T,X(k),B);txt(X(k),B+21,fmt(k,0));}
 for(let k=0;k<maxY;k+=ticks(maxY,8)){line(L,Y(k),R,Y(k));txt(L-(compact?6:12),Y(k)+5,fmt(k,0),{"text-anchor":"end"});}
 txt((L+R)/2,H-11,"每用户解码速度（TPS/user）",{"font-size":15,"font-weight":650,fill:"#142b3b"});
 if(compact)txt(0,22,"整机输出吞吐（TPS）",{"text-anchor":"start","font-size":13,"font-weight":650,fill:"#142b3b"});
 else txt(0,0,"整机输出吞吐（TPS）",{transform:"translate(18 "+(T+B)/2+") rotate(-90)","font-size":15,"font-weight":650,fill:"#142b3b"});
 dots=rows.map(r=>({r,x:X(r.tps_user),y:Y(r.tps)}));
 const front=dots.filter(d=>d.r.group_frontier);
 function point({r,x,y},s,opacity){
  const attr={fill:colors[r.group],opacity,stroke:"white","stroke-width":.8};
  if(!r.eligible)node("path",{d:"M"+(x-s)+" "+(y-s)+"l"+2*s+" "+2*s+"m0 "+(-2*s)+"l"+(-2*s)+" "+2*s,stroke:"#8796a1",opacity});
  else if(r.group==="h200")node("circle",{cx:x,cy:y,r:s,...attr});
  else node("path",{d:"M"+x+" "+(y-s)+"l"+s+" "+s+" "+(-s)+" "+s+" "+(-s)+" "+(-s)+"Z",...attr});
 }
 const emphasis=load?dots.filter(d=>d.r.qps===load):front;
 for(const d of dots)if(!d.r.group_frontier)point(d,compact?2.6:3.5,d.r.qps===load ? .95 : .22);
 for(const g of groups){
  const pts=front.filter(d=>d.r.group===g).sort((a,b)=>a.x-b.x);
  node("polyline",{points:pts.map(d=>d.x+","+d.y).join(" "),stroke:colors[g],"stroke-width":2.5,opacity:load ? .3 : 1,fill:"none"});
 }
 // Both label columns lie outside the active points on each row. The original
 // coordinates are preserved when several loads or layouts nearly coincide.
 for(const g of groups){
  const column=emphasis.filter(d=>d.r.group===g);
  pack(column,T+1,B-8,compact?16:18);
  for(const d of column){
   const left=g==="h200",dir=left?-1:1;
   const nearby=emphasis.filter(p=>load||Math.abs(p.y-d.v)<13||Math.abs(p.y-d.y)<11);
   const edge=left?Math.min(d.x,...nearby.map(p=>p.x)):Math.max(d.x,...nearby.map(p=>p.x));
   d.u=edge+dir*(load?15:11);
   d.anchor=left?"end":"start";
   d.color=d.r.eligible?colors[g]:"#5d6c77";
  }
  if(load)uncross(column);
  for(const d of column){
   d.leader=line(d.x,d.y,d.u+(g==="h200"?3:-3),d.v,d.color);
   d.leader.setAttribute("opacity",load ? .45 : .7);
   d.leader.setAttribute("pointer-events","none");
  }
 }
 for(const d of front)point(d,(d.r.group==="h200"?4.6:5.8)*(compact ? .8 : 1),load ? .3 : 1);
 if(load)for(const d of emphasis)point(d,5,1);
 for(const d of emphasis){
  d.text=txt(d.u,d.v+fs*.35,label(d.r),{class:"value",fill:d.color,"font-size":fs,
       "text-anchor":d.anchor,"paint-order":"stroke","data-group":d.r.group,"data-qps":d.r.qps});
  d.text.datum=d.r;
 }
 if(load&&!emphasis.length)txt((L+R)/2,T+4,"该档无通过筛查的点，可勾选上方选项查看。");
 highlight(selected);
}
function highlight(r){
 if(focus===r)return;
 if(focus){
  const old=dots.find(d=>d.r===focus);
  old?.text?.classList.remove("active");
  for(const mark of svg.querySelectorAll(".focus"))mark.remove();
 }
 focus=r;
 const d=dots.find(p=>p.r===r);
 if(!d)return;
 d.text?.classList.add("active");
 if(d.leader){
  const leader=d.leader.cloneNode();
  leader.setAttribute("class","focus");leader.setAttribute("stroke-width",2.1);
  leader.setAttribute("opacity",1);leader.setAttribute("stroke","#132537");
  svg.append(leader);
 }
 node("circle",{class:"focus",cx:d.x,cy:d.y,r:8,stroke:"#132537","stroke-width":1.8,fill:"none","pointer-events":"none"});
}
function render(){
 tip.style.display="none";
 document.querySelectorAll("nav button").forEach(b=>b.setAttribute("aria-pressed",b.dataset.view===view));
 el("extraNote").hidden=!extra.checked;
 const sizes=groups.map(g=>new Set(data[view].filter(r=>r.group===g).map(split)).size);
 el("intro").textContent="全 H200 "+sizes[0]+" 种配比，混合组 "+sizes[1]+" 种配比，共 "+rates.length+" 档目标到达率（请求/秒）。两轴均为越大越好。";
 if(meta.kv_scenario)el("intro").textContent+=" 情景假设 · "+meta.kv_scenario+"。";
 const target=Number(rate.value), units=hasC?"目标 QPS / 平均在途请求数 C（含排队）":"目标 QPS";
 el("annotation").textContent=(target?"所选档的每个可见点均标注":"每个前沿点均标注")+units+"。实线连接组内前沿。";
 svg.setAttribute("aria-label","横轴为每用户解码速度，纵轴为整机输出吞吐。"+el("annotation").textContent);
 el("peaks").replaceChildren();
 for(const g of groups){
  const best=data[view].filter(r=>r.group===g&&r.eligible&&(!target||r.qps===target))
      .sort((a,b)=>b.tps-a.tps||b.tps_user-a.tps_user||a.p-b.p||a.a-b.a)[0];
  const info=document.createElement("div"),tag=document.createElement("span");
  tag.className=g;tag.textContent=names[g]+(target?" · 本档最高吞吐  ":" · 吞吐峰值  ");info.append(tag);
  if(best){
   const headline=document.createElement("strong");
   headline.textContent=fmt(best.tps,0)+" TPS";
   const loadInfo=document.createElement("span"),layout=document.createElement("span");
   loadInfo.textContent=best.qps+" QPS"+(hasC?"，C = "+best.c_mean.toFixed(1):"");
   layout.textContent=split(best);
   info.append(headline,loadInfo,layout);
  }else info.append("本档无通过筛查的点");
  el("peaks").append(info);
 }
 chart();table();
}
function nearest(e){
 if(e.target.datum)return e.target.datum;
 const b=svg.getBoundingClientRect();let best=13,result=null;
 for(const d of dots){const diff=Math.hypot(d.x+b.left-e.clientX,d.y+b.top-e.clientY);
  if(diff<best){best=diff;result=d.r;}}
 return result;
}
function show(e,r){
 if(!r){tip.style.display="none";return;}
 const lines=[["目标 / 实际 QPS",r.qps+" / "+fmt(r.actual_qps,2)],["整机 TPS / TPS/user",fmt(r.tps)+" / "+fmt(r.tps_user,2)],
   ["TTFT 平均 / P95 (ms)",fmt(r.ttft_ms,2)+" / "+fmt(r.ttft_p95_ms,2)],
   ["TPOT 平均 / P95 (ms)",fmt(r.tpot_ms,3)+" / "+fmt(r.tpot_p95_ms,3)],
   ["在途增量 / 输出需求比",r.growth+" / "+fmt(100*r.output_ratio,2)+"%"],
   [state(r),"通过 "+r.passed_seeds+" / "+meta.seeds.length+" 轮"]];
 if(hasC)lines.splice(1,0,["平均在途请求数 C",r.c_mean.toFixed(1)]);
 const title=document.createElement("b");
 title.className=r.group;title.textContent=names[r.group]+"　"+split(r);
 tip.replaceChildren(title);
 for(const [name,value] of lines){
  const row=document.createElement("div"),key=document.createElement("span");
  key.textContent=name;row.append(key,value);tip.append(row);
 }
 tip.style.display="block";
 tip.style.left=Math.max(5,e.clientX+tip.offsetWidth+24>innerWidth?e.clientX-tip.offsetWidth-12:e.clientX+12)+"px";
 tip.style.top=Math.max(5,Math.min(innerHeight-tip.offsetHeight-8,e.clientY+14))+"px";
}
svg.onpointermove=e=>{const r=nearest(e);svg.style.cursor=r?"pointer":"default";highlight(r||selected);show(e,r);};
svg.onpointerleave=()=>{tip.style.display="none";highlight(selected);};
svg.onclick=e=>{selected=nearest(e);rate.value=selected?selected.qps:"";render();};
for(const button of document.querySelectorAll("nav button"))button.onclick=()=>{selected=null;view=button.dataset.view;render();};
rate.onchange=extra.onchange=()=>{selected=null;render();};
window.addEventListener("scroll",()=>tip.style.display="none",true);
window.onresize=()=>{if(width!==svg.clientWidth)chart();};
render();
</script></body></html>
"""
