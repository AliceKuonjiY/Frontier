"""Standalone two-model version of V7.1's existing offline Poisson results viewer."""
import argparse
import json
from pathlib import Path
from compare import read_pts
from projection import RATES, SEEDS, SHORT
from experiments.pareto.online_explorer import HTML

VIEWS=('', 'paired_f8', 'fixed_p4a4f8')
FIELDS=('group p a f qps tps tps_user actual_qps ttft_ms tpot_ms e2e_ms ttft_p95_ms '
        'tpot_p95_ms growth output_ratio passed_seeds eligible group_frontier joint_frontier c_mean').split()

def encode(base):
    data={}
    for tag in ('Q25','Q3'):
        data[tag]={}
        for grid in ('original','dense'):
            folder=base/(tag+'_'+grid)
            rows=read_pts(folder/'points.csv')
            idx={tuple(r[k] for k in FIELDS[:5]):i for i,r in enumerate(rows)}
            assert len(rows)==len(idx)==24*(len(RATES) if grid=='original' else 96)
            result={'':[[r[k] for k in FIELDS] for r in rows]}
            for view in VIEWS[1:]:
                pts=read_pts(folder/view/'points.csv')
                result[view]=[[idx[tuple(r[k] for k in FIELDS[:5])],r['group_frontier'],r['joint_frontier']] for r in pts]
            data[tag][grid]=result
    return dict(fields=FIELDS,models=data,meta=dict(warmup_s=SHORT[0],window_s=SHORT[1],guard_s=SHORT[2],
                      seeds=SEEDS,prompt=512,output=64,bandwidth_GBps=18,hop_us=0))

CSS="""
.modelbar{margin-top:16px;display:flex;align-items:center;flex-wrap:wrap;gap:9px 18px}
.modelbar .note{color:#526e7b;font-size:13px}.modelbar select{font-weight:600}
#peaks{gap:7px 20px}#peaks .ratio{color:#006c65;font-weight:650}
#velocity{margin:18px 0 24px;border-block:1px solid #c6d6df;padding:14px 0 13px}
#velocity .modelbar{margin:0 0 8px}
#velocity input{border:1px solid #bdccd5;border-radius:5px;padding:5px 7px;width:78px;font:inherit;color:inherit}
#floorRows td:first-child{font-weight:650}
#floorRows tr{cursor:default}#velocity td,#velocity th{text-align:right}
#velocity th:first-child,#velocity td:first-child{text-align:left}#velocity p{margin-top:8px;font-size:13px}
#floorMsg{font-weight:600;color:#006c65}#plot svg{min-width:300px}
@media(max-width:560px){#plot svg{min-width:294px}.modelbar{gap:7px}#peaks span{white-space:normal}#peaks div{gap:0 7px}}
"""
TOP="""
<div class="modelbar">
<label for="modelChoice">模型 <select id="modelChoice"><option value="Q25">Qwen2.5-3B</option><option value="Q3">Qwen3-4B</option></select></label>
<label for="gridChoice">负载 <select id="gridChoice"><option value="original">原图 29 档 · 25–430 QPS</option><option value="dense">加密 96 档 · 25–500 QPS</option></select></label>
<span class="note" id="sourceLabel"></span>
</div>
<p id="intro"></p>
"""
FLOOR="""
<section id="velocity" aria-label="同一用户速度门槛下的整机吞吐">
<div class="modelbar"><h2>同一用户速度门槛下的整机吞吐</h2>
<label for="floor">每用户至少 <input type="number" id="floor" min="0" max="500" step="1" value="250"> TPS</label></div>
<div class="scroll"><table><thead><tr><th>模型</th><th>全 H200（TPS）</th><th>全 H200 配比与负载</th><th>异构（TPS）</th><th>异构配比与负载</th><th>异构相对增益</th></tr></thead><tbody id="floorRows"></tbody></table></div>
<p id="floorMsg" aria-live="polite"></p>
<p>在所选配比范围与负载网格内，各组选取通过筛查且每用户速度中位数达标的最高吞吐点。此表使用全部负载，独立于图中的单档高亮。填 0 可查看无附加门槛的峰值。“无达标点”表示没有可比结果。</p>
</section>
"""
START=r"""
const payload=__DATA__, el=id=>document.getElementById(id), meta=payload.meta, sets=payload.models;
for(const model of Object.values(sets))for(const part of Object.values(model)){
 part[""]=part[""].map(arr=>Object.fromEntries(payload.fields.map((k,i)=>[k,arr[i]])));
 for(const viewKey of ["paired_f8","fixed_p4a4f8"]){
  part[viewKey]=part[viewKey].map(([i,a,b])=>({...part[""][i],group_frontier:a,joint_frontier:b}));
 }
}
const modelChoice=el("modelChoice"), gridChoice=el("gridChoice"), floor=el("floor");
let data=sets[modelChoice.value][gridChoice.value];
const denseGrid=()=>gridChoice.value==="dense";
const byTps=(a,b)=>b.tps-a.tps||b.tps_user-a.tps_user||a.qps-b.qps||a.p-b.p||a.a-b.a;
function pick(rows,group,x=0,q=0){
 return rows.filter(r=>r.group===group&&r.eligible&&r.tps_user>=x&&(!q||r.qps===q)).sort(byTps)[0];
}
"""
SWITCH=r"""
function floorTable(){
 const v=floor.valueAsNumber;
 el("floorRows").replaceChildren();
 if(!Number.isFinite(v)||v<0||v>500){
  el("floorMsg").textContent="请输入 0 至 500 之间的速度。";return;
 }
 const results=[];
 for(const tag of ["Q3","Q25"]){
  const available=sets[tag][gridChoice.value][view];
  const [h,l]=groups.map(g=>pick(available,g,v));
  const delta=h&&l?100*(l.tps/h.tps-1):null;
  results.push(delta);
  const row=el("floorRows").insertRow();
  const value=p=>p?fmt(p.tps,1):"无达标点", spec=p=>p?split(p)+" · "+p.qps+" QPS":"—";
  const gain=delta===null?"—":Math.abs(delta)<0.005?"约 0%":(delta>0?"+":"")+fmt(delta,2)+"%";
  [tag==="Q3"?"Qwen3-4B":"Qwen2.5-3B",value(h),spec(h),value(l),spec(l),gain]
    .forEach(x=>row.insertCell().textContent=x);
  if(tag===modelChoice.value)row.className="chosen";
 }
 const change=results[1]-results[0];
 el("floorMsg").textContent=results.includes(null)?"两模型缺少共同可比点。":
   (Math.abs(change)<.005?"两模型相对增益基本相同。":"换模后，异构相对增益"+(change>0?"增加 ":"减少 ")+fmt(Math.abs(change),2)+" 个百分点。");
}
floor.oninput=floorTable;
modelChoice.onchange=gridChoice.onchange=()=>{
 const last=Number(rate.value);
 data=sets[modelChoice.value][gridChoice.value];
 rates=[...new Set(data[""].map(r=>r.qps))].sort((a,b)=>a-b);
 rate.replaceChildren(new Option("全部",""));
 rates.forEach(q=>rate.add(new Option(q,q)));
 if(rates.includes(last))rate.value=String(last);
 selected=null;render();
};
"""
RENDER=r"""
 const [ph,pl]=groups.map(g=>pick(data[view],g,0,target));
 if(ph&&pl){
  const span=document.createElement("span");span.className="ratio";
  span.textContent=(target?"本档吞吐比":"异构 / 全 H200 峰值比")+" "+fmt(100*pl.tps/ph.tps,2)+"%";
  el("peaks").append(span);
 }
 el("sourceLabel").textContent=(modelChoice.value==="Q25"?"H200 按 4B 计时外推，3B 未实测":"H200 采用 4B 实测校准")+" · HPP2 为理想全驻留 SOL";
 if(denseGrid()&&!target&&view===""){
   el("sourceLabel").textContent+=" · 加密全 H200 峰值未通过 300 秒复验";
 }
 chart();table();floorTable();
"""
def build(data,out):
    page=HTML
    def change(old,new):
        nonlocal page
        assert page.count(old)==1,old
        page=page.replace(old,new)
    change('Qwen3-4B　 /　Frontier V7.1　 /　16 卡__HPP2_LABEL__','Frontier V7.1　 /　16 卡 AF 分离')
    change('</style>',CSS+'</style>')
    change('<p id="intro"></p>',TOP)
    change('<div class="datahead">',FLOOR+'<div class="datahead">')
    change('const data=__DATA__, meta=data.meta, el=id=>document.getElementById(id);',START)
    change('const rates=[...new Set','let rates=[...new Set')
    change('rate.onchange=extra.onchange=',SWITCH+'rate.onchange=extra.onchange=')
    change('H200 经实测校准，HPP2 使用__HPP2_ESTIMATE__，异构结果未经实机验证。',
           'Qwen3-4B 沿用原校准，Qwen2.5-3B 按算子形状外推，HPP2 采用理想全驻留 SOL。此处均为仿真结果。')
    change('const labelled=rows.filter(r=>load?r.qps===load:r.group_frontier);',
           '''const winners=groups.map(g=>pick(all,g));
 const annotate=r=>load?r.qps===load:r.group_frontier&&(!denseGrid()||r.qps%25===0||winners.includes(r));
 const labelled=rows.filter(annotate);''')
    change('const emphasis=load?dots.filter(d=>d.r.qps===load):front;', 'const emphasis=dots.filter(d=>annotate(d.r));')
    change(':"每个前沿点均标注"',':denseGrid()?"峰值和 25 QPS 整倍数的前沿点标注":"每个前沿点均标注"')
    change(' chart();table();',RENDER)
    change(' .sort((a,b)=>b.tps-a.tps||b.tps_user-a.tps_user||a.p-b.p||a.a-b.a)[0];',' .sort(byTps)[0];')
    change('const W=width,compact=W<680,fs=compact?10.5:12.5;','const W=width,compact=W<680,fs=compact?11:12.5;')
    payload=json.dumps(encode(data),ensure_ascii=False,separators=(',',':'),allow_nan=False)
    change('__DATA__',payload.replace('<',r'\u003c'))
    assert '__HPP2_' not in page and 'fetch(' not in page
    out.mkdir(exist_ok=True,parents=True)
    file=out/'泊松前沿交互对照.html'
    file.write_text(page,encoding='utf8')
    print(file.name,file.stat().st_size)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    build(a.data,a.out)
