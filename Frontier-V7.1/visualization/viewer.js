'use strict';
(()=>{
const $=id=>document.getElementById(id), narrow=()=>innerWidth<625;
const clamp=(x,a,b)=>Math.max(a,Math.min(b,x)),fmt=(x,n=3)=>Number(x).toFixed(n);
const mean=a=>a.reduce((x,y)=>x+y,0)/a.length;
const number=x=>typeof x==='number'&&Number.isFinite(x);
const delta=(x,n=3)=>(x>0?'+':'')+fmt(x,n);
const sw=(c,k)=>'<span><i class="swatch" style="background:'+c+'"></i>'+k+'</span>';
const table=(headers,rows)=>'<div class="scroll"><table><thead><tr>'+headers.map(s=>'<th>'+s+'</th>').join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr>'+r.map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>';
const transposed=(headers,rows)=>narrow()&&headers.length>4?table([headers[0],...rows.map(r=>r[0])],headers.slice(1).map((h,i)=>[h,...rows.map(r=>r[i+1])])):table(headers,rows);
function options(id,data,selected){const el=$(id);el.replaceChildren(...data.map(([v,label])=>new Option(label,v)));el.value=String(selected)}
function tooltip(ev,text){
 const t=$('tooltip');t.textContent=text;t.hidden=false;
 const x=ev.clientX+14,y=ev.clientY+14;
 t.style.left=clamp(x,4,innerWidth-t.offsetWidth-6)+'px';
 t.style.top=(y+t.offsetHeight<innerHeight?y:Math.max(4,ev.clientY-t.offsetHeight-10))+'px';
}
function untip(){$('tooltip').hidden=true}
function parse(raw){
 const compact=Array.isArray(raw);
 const pairs=compact?raw:raw.schema==='frontier-af16-timeline/1'?raw.pairs:null;
 const check=x=>{if(!x)throw Error('数据格式与 V7.1 的时间线不一致。请选择 compact.json 或配套 build.py 导出的 JSON。')};
 const vector=(v,n)=>Array.isArray(v)&&v.length===n&&v.every(number);
 check(Array.isArray(pairs)&&pairs.length>0&&pairs.length<=100);
 for(const p of pairs){
  check(Number.isSafeInteger(p.qps)&&p.qps>0&&Number.isSafeInteger(p.seed)&&p.seed>=0&&[1,2].includes(p.runs.length)&&p.runs[0].mode==='v71');
  for(const run of p.runs){
   check(['v71','ffn20_30','ops20_30','high_only'].includes(run.mode)&&run.lanes.length===2&&run.req.length===128);
   if(compact){
    run.lanes=run.lanes.map(arr=>arr.map(a=>({t:a[0],i:a[1],s:a[2],b:a[3],e:a[4],op:a[6],g:a[7],ids:a[8]})));
    run.req=run.req.map(m=>({m:m.slice(0,10),steps:[],tokens:[]}));
   }
   run.blocks=run.lanes.map((list,w)=>{
    const ds=[];
    check(Array.isArray(list)&&list.length<3000);
    for(const t of list){
     check([0,1,2,3].includes(t.t)&&Number.isInteger(t.i)&&t.i>=0&&[t.s,t.b,t.e].every(number)&&t.s>=0&&t.s<=t.b&&t.b<=t.e&&t.e<1e9&&Array.isArray(t.ids)&&t.ids.length>0&&t.ids.length<=128&&t.ids.every(x=>Number.isInteger(x)&&x>=0&&x<128&&x%2===w));
     if(t.t===2){
      check(t.i===ds.length&&number(t.op)&&number(t.g));
      if(!compact)check(vector(t.parts,6)&&t.f.length===36&&t.f.every(x=>vector(x,3)));
      ds.push(t);
      if(compact)for(const id of t.ids)run.req[id].steps.push(t.i);
     }
    }
    check(ds.length>0);return ds;
   });
   for(const [id,r] of run.req.entries()){
    check(vector(r.m,10)&&r.m.every((v,j,a)=>v>=0&&v<=1e9&&(j===0||a[j-1]<=v))&&r.steps.length===64&&r.steps.every(i=>Number.isInteger(i)&&run.blocks[id%2][i]?.ids.includes(id)));
    if(compact){
     const base=run.blocks[id%2][r.steps[0]].e;
     r.tokens=r.steps.map(i=>r.m[7]+run.blocks[id%2][i].e-base);
    }
    check(vector(r.tokens,64)&&r.tokens.every((x,j,a)=>!j||x>a[j-1]));
    r.itls=r.tokens.slice(1).map((x,i)=>x-r.tokens[i]);r.max=Math.max(...r.itls);
   }
   if(compact){
    const dur=Math.max(...run.req.map(x=>x.m[9]));
    run.metrics=[dur,8192000/dur,mean(run.req.map(x=>x.m[7]-x.m[0])),mean(run.req.map(x=>mean(x.itls))),mean(run.req.map(x=>x.m[9]-x.m[0]))];
   }
   check(vector(run.metrics,5)&&run.metrics[0]>0);
  }
 }
 return {pairs,compact};
}
const builtin=parse(JSON.parse($('dataset').textContent));
let db=builtin,pair,runs,worker=0,index=0,view='local',side=0,rid=14,tok=58,layer=1,span=18,mid=0,total=0;
const names={v71:'V7.1 原版',ffn20_30:'整段取档',ops20_30:'算子取档',high_only:'仅高估'};
const definitions={
 ffn20_30:'人为对照将实际批宽 18–25 按 20 计时，26–30 按 30 计时，FFN 算子和 TP 规约同时取档。',
 ops20_30:'人为对照将实际批宽 18–25 按 20 计时，26–30 按 30 计时，仅改变 FFN 算子，TP 规约按实际批宽。',
 high_only:'人为对照仅将 26–29 按 30 计时，FFN 算子和 TP 规约同时取档。'
};
const name=i=>names[runs[i].mode], cells=i=>runs[i].blocks[worker], stepAt=i=>cells(i)[index];
const mark=i=>'<b class="'+(i?'orange':'blue')+'">'+name(i)+'</b>';
const drawMetric=(label,values,unit='ms',n=3)=>{
 const show=x=>n===0?Math.round(x).toLocaleString('en-US'):fmt(x,n);
 return '<div class="metric"><div class="label">'+label+'</div><strong>'+show(values[0])+'</strong><span class="unit">'+unit+'</span>'+(values.length===2?'<div class="comp">'+name(1)+'　'+show(values[1])+'</div>':'')+'</div>';
};
function source(){
 $('source').textContent=(db===builtin?'内置':'导入')+'仿真 · '+db.pairs.length+' 组轨迹';
 $('restore').hidden=db===builtin;
 options('trace',db.pairs.map((p,i)=>[i,'QPS '+p.qps+'  /  种子 '+p.seed]),0);
 choose(0);
}
function choose(i){
 pair=db.pairs[i];runs=pair.runs;side=0;rid=14;tok=58;layer=1;
 total=Math.max(...runs.map(r=>r.metrics[0]));
 const key=pair.qps+'_'+pair.seed;
 const ex={'260_44':[0,61,14],'200_63':[0,152,78],'220_45':[1,84,27],'200_42':[1,65,1],'250_42':[1,19,1]}[key];
 const [w,k,r]=ex||[0,1,0];rid=r;
 $('condition').textContent='V7.1 的 HPP2 FFN 按实际批宽计算，每个 A 副本最多同时执行 32 个请求。'+(runs.length===2?definitions[runs[1].mode]:'本组仅含原版。')+(db.compact?' 已载入精简数据，逐层记录与细分耗时不可用。':'');
 $('sideLabel').hidden=runs.length===1;
 options('side',runs.map((run,j)=>[j,name(j)]),0);
 options('rid',runs[0].req.map((req,j)=>[j,'#'+j+' · A'+(j%2)+' · '+fmt(req.m[9]-req.m[0],1)+' ms']),rid);
 updateExamples();
 go(w,k);
}
function updateExamples(){
 const button=(v,t)=>'<button data-example="'+v+'">'+t+'</button>';
 const featured=db.pairs.some(p=>p.qps===260&&p.seed===44);
 $('examples').innerHTML='<span>快速定位</span>'+(featured?button('boundary','KV 调度分界点')+button('wait','请求 126 等待入批')+button('long','请求 14 输出停顿'):'')+button('max','本轮最长提交等待')+button('queue','当前副本最长 F 排队');
 if(db.compact)$('examples').querySelector('[data-example="queue"]').hidden=true;
}
function setView(x){
 view=x;for(const k of ['local','full','request'])$(k).setAttribute('aria-pressed',String(x===k));
 $('workerControls').hidden=$('system').hidden=x==='request';
 $('reqControls').hidden=$('client').hidden=x!=='request';
 $('inspect').hidden=true;untip();
}
function focus(){
 const d=stepAt(0);
 mid=(d.s+d.e)/2;
 if(view==='full'){span=total;mid=total/2}
}
function go(w,k,mode='local',reset=true){
 worker=w;$('replica').value=String(w);index=clamp(k,0,cells(0).length-1);
 if(!stepAt(side))side=0;
 options('step',cells(0).map(x=>[x.i,'步 '+x.i+' · '+x.ids.length+' 条']),index);
 $('prev').disabled=index===0;
 $('next').disabled=index===cells(0).length-1;
 setView(mode);
 if(reset||view==='full')span=view==='full'?total:Math.min(18,total);
 focus();
 renderSystem();
}
function toRequest(id,k){
 rid=clamp(id,0,127);$('rid').value=rid;
 const r=runs[0].req[rid];
 tok=k||r.itls.indexOf(r.max)+2;
 setView('request');renderClient();
}
function renderSystem(){
 const metric=(label,k,u,n)=>drawMetric(label,runs.map(r=>r.metrics[k]),u,n);
 $('systemMetrics').innerHTML=metric('整轮输出吞吐',1,'TPS',0)+metric('平均 TTFT',2)+metric('平均 TPOT',3)+metric('平均端到端时延',4);
 $('timelineHeading').textContent='A'+worker+' 调度时序'+(view==='local'?' · 步 '+index:' · 整轮');
 $('side').options[1]&&($('side').options[1].disabled=!stepAt(1));
 $('side').value=side;
 drawTracks();
 detail();
}
function drawTracks(){
 const plot=$('plot');
 const width=plot.clientWidth-(narrow()?72:113);
 mid=clamp(mid,span/2,total-span/2);
 const lo=Math.max(0,mid-span/2),hi=Math.min(total,mid+span/2);
 const x=v=>100*(v-lo)/span, bound=v=>clamp(v,lo,hi);
 const full=span>=total-.0001;
 plot.classList.toggle('zoomed',span<80);
 const divisions=narrow()?2:(plot.clientWidth>800?6:4);
 const ticks=Array.from({length:divisions+1},(_,i)=>'<span style="left:'+i/divisions*100+'%;transform:translateX(-'+i/divisions*100+'%)">'+fmt(lo+span*i/divisions,span>120?0:span>20?1:2)+'</span>').join('');
 const grid=Array.from({length:divisions-1},(_,i)=>'<div class="guide" style="left:'+(i+1)/divisions*100+'%"></div>').join('');
 const raw=runs[0].lanes[worker];
 const windows=raw.filter(t=>t.t===1&&t.b>lo&&t.s<hi);
 const bounds=span<80?windows.flatMap(t=>[t.s,t.b]).filter(z=>z>lo&&z<hi).map(z=>'<div class="edge" style="left:'+x(z)+'%"></div>').join(''):'';
 plot.innerHTML='<div class="trackRow"><div class="axis">时间 / ms</div><div class="axis">'+ticks+'</div></div>';
 const row=(label,list,type,j=0)=>{
  let contents='';
  for(const t of list){
   const isWait=type==='wait',start=isWait?t.b:t.s,end=isWait?t.e:t.b;
   if(start>=hi||end<=lo||end<=start)continue;
   const left=x(bound(start)),dx=x(bound(end))-left;
   const selected=t.t===2&&t.i===index&&!full;
   const label=isWait?'步 '+t.i+' · '+fmt(end-start,2)+' ms':t.t===2?'步 '+t.i:t.t===0?'批 '+t.i+' · '+t.ids.length+' 条':t.t===1?'KV '+t.i+' · '+t.ids.length+' 条':'等候启动';
   const pix=dx*width/100;
   const title=label+'　'+fmt(start,6)+' – '+fmt(end,6)+' ms\n'+(isWait?'等待提交':'时长')+' '+fmt(end-start,6)+' ms'+(t.t===2?'\n'+name(j)+'　实际批宽 '+t.ids.length+'　算子批宽 '+t.op:'');
   contents+='<span class="bar '+type+(selected?' isActive':'')+'" style="left:'+left+'%;width:'+dx+'%" data-tip="'+title+'" data-on="'+t.t+','+j+','+t.i+'">'+(pix>label.length*8+15?label:pix>34?String(t.i):'')+'</span>';
  }
  plot.insertAdjacentHTML('beforeend','<div class="trackRow"><div class="name">'+label+'</div><div class="track">'+grid+contents+bounds+'<div class="hoverline" hidden></div></div></div>');
 };
 row('P'+worker+' 预填充',raw.filter(t=>t.t===0),'pref');
 row('KV → A'+worker,windows,'kv');
 for(let i=0;i<runs.length;i++){
  row(i?name(i):'V7.1 解码',cells(i),i?'alt':'real',i);
  row('等待提交',cells(i),'wait',i);
  const blocked=runs[i].lanes[worker].filter(t=>t.t===3);
  if(blocked.length)row('等待启动',blocked,'launch',i);
 }
 $('pan').disabled=full;
 $('pan').value=full?0:Math.round(lo/(total-span)*10000);
 $('panText').textContent=fmt(lo,1)+' – '+fmt(hi,1)+' ms';
 $('rangeLabel').textContent=fmt(span,span<20?1:0)+' ms';
 $('out').disabled=full;$('in').disabled=span<=2.1;
 if(view==='full'){
  $('explain').textContent='每条解码轨道由多步组成。选一个色块可放大到对应步号。表内为所选 A 副本的整轮统计。';
  const rows=runs.map((r,j)=>{const ds=cells(j),wait=ds.map(d=>d.e-d.b);return [mark(j),ds.length,wait.filter(x=>x>0).length,fmt(Math.max(...wait)),fmt(wait.reduce((a,b)=>a+b,0))]});
  $('timing').innerHTML=transposed(['计时方案','解码步数','延后提交步数','最大等待 (ms)','累计等待 (ms)'],rows);
 }else{
  const d=stepAt(0),v=stepAt(1),same=v&&d.ids.join()===v.ids.join();
  const changed=v?'　'+name(1)+'启动偏移 '+delta(v.s-d.s)+' ms。'+(same?'两版该步的请求相同。':'两版该步包含的请求不同。'):'';
  const closest=windows.slice().sort((a,b)=>Math.abs(a.s-d.s)-Math.abs(b.s-d.s))[0];
  const extra=closest?'　最近的 KV 传输 '+fmt(closest.s)+'–'+fmt(closest.b)+' ms。':'';
  $('explain').textContent='步 '+index+'　V7.1 实际批宽 '+d.ids.length+'，H200 图宽 '+d.g+'。'+changed+extra;
  $('timing').innerHTML=transposed(['步 '+index+' · ms','实际 / 算子批宽','启动','执行结束','提交','等待提交'],runs.map((r,j)=>{
   const t=stepAt(j);return t?[mark(j),t.ids.length+' / '+t.op,fmt(t.s),fmt(t.b),fmt(t.e),fmt(t.e-t.b)]:[mark(j),'—','—','—','—','—'];
  }));
 }
}
function band(columns,denom){
 return '<div class="band">'+columns.map(([c,k,v])=>'<span data-tip="'+k+'　'+fmt(v,6)+' ms" style="width:'+(100*v/denom)+'%;background:'+c+'"></span>').join('')+'</div>';
}
function detail(){
 const t=stepAt(side),ids=t.ids;
 $('breakTitle').textContent='步 '+index+' · '+name(side)+'耗时分解';
 const heads='<div class="keys"><span>实际批宽 <b>'+ids.length+'</b></span><span>算子批宽 <b>'+t.op+'</b></span><span>H200 图宽 <b>'+t.g+'</b></span><span>启动至提交 <b>'+fmt(t.e-t.s)+' ms</b></span></div>';
 let html=heads;
 if(!db.compact){
  const cols=['H200 注意力','A–F 通信','FFN 算子','TP 规约','F 排队','调度间隔','等 KV 解锁'];
  const colors=['#306dba','#10977c','#ed8b23','#9d5bb0','#ad6420','#8192a7','#c4486c'];
  const values=[...t.parts,t.e-t.b];
  const bars=cols.map((k,i)=>[colors[i],k,values[i]]);
  html+=band(bars,t.e-t.s)+'<div class="legend">'+bars.map(([c,k,v])=>sw(c,k+' '+fmt(v*1000,2)+' μs')).join('')+'</div>';
  html+='<p class="hint">分母为该步从启动到提交的时间。FFN 设备服务 '+fmt((values[2]+values[3])*1000,2)+' μs，占 '+fmt((values[2]+values[3])/(t.e-t.s)*100,2)+'%。分段宽度表示构成比例，不代表发生顺序。</p>';
 }
 html+='<details><summary>该步中的 '+ids.length+' 条请求</summary><div class="reqGrid">'+ids.map(i=>'<button data-req="'+i+'">#'+i+'</button>').join('')+'</div></details>';
 $('stepDetails').innerHTML=html;
 $('layerPanel').hidden=db.compact;
 if(!db.compact)drawLayer();
}
function drawLayer(){
 const t=stepAt(side), vals=t.f.map(([a,b,c])=>[(b-a)*1000,(c-b)*1000]);
 $('layer').value=layer;
 const max=Math.max(...vals.map(([q,d])=>q+d));
 $('layerLine').innerHTML='<div class="keys">'+sw('#8ab7e9','设备服务')+sw('#cf4776','排队')+'<span>最长 '+fmt(max,3)+' μs</span></div><div class="barChart" style="grid-template-columns:repeat(36,minmax(0,1fr))">'+vals.map(([q,d],i)=>{
  const desc='第 '+(i+1)+' 层　设备 '+fmt(d,4)+' μs，排队 '+fmt(q,4)+' μs';
  return '<button data-layer="'+(i+1)+'" data-tip="'+desc+'" aria-label="'+desc+'" aria-pressed="'+(layer===i+1)+'">'+(q>0?'<span class="q" style="height:'+(q/max*100)+'%"></span>':'')+'<span style="height:'+(d/max*100)+'%"></span></button>';
 }).join('')+'</div><div class="tickRow"><span>第 1 层</span><span>12</span><span>24</span><span>36</span></div>';
 const [a,b,c]=t.f[layer-1];
 $('layerDetails').innerHTML=transposed(['FFN 层','到达 (ms)','开始 (ms)','结束 (ms)','排队 (μs)','设备服务 (μs)'],[[layer,fmt(a,6),fmt(b,6),fmt(c,6),fmt(1000*(b-a),4),fmt(1000*(c-b),4)]]);
}

function renderClient(){
 const reqs=runs.map(r=>r.req[rid]);
 const cm=(label,f)=>drawMetric(label,reqs.map(f));
 $('clientMetrics').innerHTML=cm('首 token 延迟 · TTFT',r=>r.m[7]-r.m[0])+cm('平均 TPOT',r=>mean(r.itls))+cm('端到端时延',r=>r.m[9]-r.m[0])+cm('最长输出间隔',r=>r.max);
 $('requestHeading').textContent='请求 #'+rid+' · P'+rid%2+' → A'+rid%2;
 const labels=['等待预填充','预填充','等待 KV 发出','KV 传输','等待 KV 就绪','等待首次入批','首次入批至首 token','后续 63 个间隔','收尾'];
 const colors=['#8498a7','#8353ba','#426477','#099989','#9ac6b9','#cc4773','#244c89','#6ca7e4','#7b8892'];
 const durations=reqs.map(r=>r.m.slice(1).map((v,i)=>Math.max(0,v-r.m[i])));
 const max=Math.max(...reqs.map(r=>r.m[9]-r.m[0]));
 const s=reqs.map((r,j)=>'<div class="lifeRow">'+mark(j)+band(labels.map((l,i)=>[colors[i],l,durations[j][i]]),max)+'<span>'+fmt(r.m[9]-r.m[0],2)+' ms</span></div>').join('');
 const d=reqs[0],w=rid%2,missed=runs[0].blocks[w].filter(t=>t.s>=d.m[5]&&t.s<d.m[6]&&t.ids.length===32);
 $('lifecycle').innerHTML='<p class="hint">按请求到达对齐，色块从左至右对应下表各阶段。下表的起止时间从本轮首个请求到达起算。</p>'+s+'<div class="tip">原版在 '+fmt(d.m[5])+' ms 就绪，'+fmt(d.m[6])+' ms 首次入批，中间经历 '+missed.length+' 个满批，等待 '+fmt(d.m[6]-d.m[5])+' ms。</div>'+
  table(['阶段 · ms','原版开始','原版结束','原版耗时',...(runs.length===2?[name(1)+'耗时','差值']:[])],labels.map((l,i)=>[sw(colors[i],l),fmt(d.m[i]),fmt(d.m[i+1]),fmt(durations[0][i]),...(runs.length===2?[fmt(durations[1][i]),delta(durations[1][i]-durations[0][i])]:[])]))+
  '<p class="hint">'+(narrow()?'表格可左右滑动。':'')+'每条请求分配至同编号的 P 和 A 副本。TTFT 包含到达至首个 token 的全部间隔，后续 63 个间隔的平均值为 TPOT。</p>';
 drawItl();
}
function drawItl(){
 $('token').value=tok;
 const reqs=runs.map(r=>r.req[rid]);
 const max=Math.max(...reqs.map(r=>r.max));
 $('itls').innerHTML=reqs.map((r,j)=>'<div class="keys">'+mark(j)+'<span>最长 '+fmt(r.max)+' ms，出现在第 '+(r.itls.indexOf(r.max)+2)+' 个 token</span></div><div class="barChart" style="grid-template-columns:repeat(63,minmax(0,1fr))">'+r.itls.map((d,i)=>{
  const text='第 '+(i+2)+' 个 token　间隔 '+fmt(d)+' ms';
  return '<button class="'+(j?'amber':'')+'" data-token="'+(i+2)+'" aria-label="'+text+'" data-tip="'+text+'" aria-pressed="'+(tok===i+2)+'"><span style="height:'+(d/max*100)+'%"></span></button>';
 }).join('')+'</div><div class="tickRow"><span>第 2 个</span><span>16</span><span>32</span><span>48</span><span>64</span></div>').join('');
 $('itldetails').innerHTML=transposed(['第 '+tok+' 个 · ms','解码步','实际批宽','执行时间','等待提交','输出时刻','输出间隔'],reqs.map((r,j)=>{
  const k=r.steps[tok-1],step=runs[j].blocks[rid%2][k];
  return [mark(j),k,step.ids.length,fmt(step.b-step.s),fmt(step.e-step.b),fmt(r.tokens[tok-1]),fmt(r.itls[tok-2])];
 }))+'<p class="hint">同一请求的输出间隔还受入批顺序和提交节奏影响，未必等于单步执行时间。</p>';
}
function zoom(factor){
 const x=clamp(span*factor,2,total);
 setView(x>=total-.0001?'full':'local');span=x;
 renderSystem();
}
function align(){
 setView('local');span=18;focus();renderSystem();
}
$('local').onclick=align;
$('full').onclick=()=>go(worker,index,'full');
$('request').onclick=()=>toRequest(rid);
$('replica').onchange=()=>go(+$('replica').value,index,view);
$('trace').onchange=()=>choose(+$('trace').value);
$('step').onchange=()=>go(worker,+$('step').value,'local',view==='full');
$('prev').onclick=()=>go(worker,index-1,'local',view==='full');
$('next').onclick=()=>go(worker,index+1,'local',view==='full');
$('side').onchange=()=>{side=+$('side').value;detail()};
$('layer').onchange=()=>{layer=+$('layer').value;drawLayer()};
$('token').onchange=()=>{tok=+$('token').value;drawItl()};
$('rid').onchange=()=>toRequest(+$('rid').value);
$('firstStep').onclick=()=>{side=0;go(rid%2,runs[0].req[rid].steps[0]);$('system').scrollIntoView()};
$('tokenStep').onclick=()=>{side=0;go(rid%2,runs[0].req[rid].steps[tok-1]);$('system').scrollIntoView()};
$('waitMost').onclick=()=>{const arr=runs[0].req.map(r=>r.m[6]-r.m[5]);toRequest(arr.indexOf(Math.max(...arr)))};
$('pauseMost').onclick=()=>{const arr=runs[0].req.map(r=>r.max);toRequest(arr.indexOf(Math.max(...arr)))};
$('pan').oninput=()=>{mid=span/2+$('pan').value/10000*(total-span);drawTracks()};
$('in').onclick=()=>zoom(.5);
$('out').onclick=()=>zoom(2);
$('center').onclick=align;
$('plot').addEventListener('wheel',ev=>{
 if(!ev.ctrlKey&&!ev.metaKey)return;
 ev.preventDefault();
 zoom(ev.deltaY>0?1.35:1/1.35);
},{passive:false});
$('examples').onclick=e=>{
 const act=e.target.closest('[data-example]')?.dataset.example;
 if(!act)return;
 if(['boundary','long','wait'].includes(act)){
  const n=db.pairs.findIndex(x=>x.qps===260&&x.seed===44);
  if(n<0)return;
  $('trace').value=n;choose(n);
  if(act==='long')toRequest(14,58);
  if(act==='wait')toRequest(126);
 }else if(act==='max'){
  const lists=runs[0].blocks;
  const all=lists.flat();
  const worst=all.reduce((a,b)=>a.e-a.b>=b.e-b.b?a:b);
  side=0;go(lists[0].includes(worst)?0:1,worst.i);
 }else if(act==='queue'){
  const worst=cells(0).reduce((a,b)=>a.parts[4]>=b.parts[4]?a:b);
  side=0;go(worker,worst.i);
  const weights=worst.f.map(([a,b])=>b-a);
  layer=weights.indexOf(Math.max(...weights))+1;drawLayer();
 }
};
$('plot').onclick=e=>{
 const v=e.target.closest('[data-on]')?.dataset.on;if(!v)return;
 const [type,j,i]=v.split(',').map(Number);
 if(type===2){side=j;go(worker,i);return}
 const cell=runs[j].lanes[worker].find(t=>t.t===type&&t.i===i);
 const panel=$('inspect');panel.hidden=false;
 panel.innerHTML='<b>'+['预填充','KV 传输','解码','等待启动'][type]+' '+i+'　'+fmt(cell.s)+'–'+fmt(cell.b)+' ms</b><div class="reqGrid">'+cell.ids.map(n=>'<button data-req="'+n+'">#'+n+'</button>').join('')+'</div>';
};
document.addEventListener('click',ev=>{
 untip();
 const t=ev.target.closest('[data-req],[data-layer],[data-token]');
 if(!t)return;
 if(t.dataset.req!==undefined){toRequest(+t.dataset.req);document.querySelector('.controls').scrollIntoView()}
 if(t.dataset.layer){layer=+t.dataset.layer;drawLayer()}
 if(t.dataset.token){tok=+t.dataset.token;drawItl()}
});
document.addEventListener('pointermove',ev=>{
 if(ev.pointerType==='touch')return;
 const hit=ev.target.closest('[data-tip]'),track=ev.target.closest('.track');
 for(const l of $('plot').querySelectorAll('.hoverline')){
  l.hidden=!track;
  if(track){const rect=track.getBoundingClientRect();l.style.left=clamp(ev.clientX-rect.left,0,rect.width)+'px'}
 }
 if(hit)tooltip(ev,hit.dataset.tip);else untip();
});
document.addEventListener('pointerleave',untip);
window.addEventListener('scroll',untip,{passive:true});
$('helpOpen').onclick=()=>$('help').showModal();
$('helpClose').onclick=()=>$('help').close();
$('upload').onclick=()=>$('file').click();
$('restore').onclick=()=>{db=builtin;$('error').hidden=true;source()};
$('file').onchange=async()=>{
 const f=$('file').files[0];if(!f)return;
 try{
  if(f.size>50*1024*1024)throw Error('JSON 不可超过 50 MiB。');
  const next=parse(JSON.parse(await f.text()));db=next;
  $('error').hidden=true;source();
 }catch(e){
  $('error').textContent=e.message.startsWith('JSON 不可')?e.message:'文件无法读取。请选择 V7.1 的 compact.json 或配套 build.py 生成的 JSON。';
  $('error').hidden=false;
 }
 $('file').value='';
};
options('layer',Array.from({length:36},(_,i)=>[i+1,'第 '+(i+1)+' 层']),1);
options('token',Array.from({length:63},(_,i)=>[i+2,String(i+2)]),2);
let timer;
window.addEventListener('resize',()=>{clearTimeout(timer);timer=setTimeout(()=>view==='request'?renderClient():renderSystem(),120)});
source();
})();
