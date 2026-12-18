'use strict';
(() => {
const $=id=>document.getElementById(id), meta=JSON.parse($('meta').textContent);
const fmt=(v,p=3)=>Number(v).toFixed(p), ms=v=>fmt(v)+' ms', us=v=>fmt(v*1000,3)+' μs';
const limit=(v,low,high)=>Math.max(low,Math.min(v,high));
const num=(id,low,high)=>limit(Math.round(Number($(id).value)||0),low,high);
const cols=['#b3490b','#006e68'], soft=['#fff1e6','#e4f6f3'], cls=['L','R'];
const color={pre:'#567db2',kv:'#20a6a1',ffn:'#7753b0',wait:'#bc4664',host:'#8499aa',ink:'#152f43',muted:'#536e83',grid:'#dbe6ee'};
const names=['P4/A4/F8','P2/A6/F8'], dots=['25 / 4.4','25 / 4.5'];
const mark=i=>`<span class="point ${cls[i]}"><i class="pin"></i>${dots[i]}</span>`;
const sw=(c,t)=>`<span class="sw"><i style="background:${c}"></i>${t}</span>`;
const table=(heads,rows)=>`<div class="scroll"><table><thead><tr>${heads.map(t=>`<th>${t}</th>`).join('')}</tr></thead><tbody>${rows.map(row=>`<tr>${row.map((v,i)=>`<td data-k="${heads[i]}">${v}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`;
const values=items=>'<div class="numbers">'+items.map(([n,v])=>`<span>${n}<b>${v}</b></span>`).join('')+'</div>';
const jobs=ids=>ids.map(j=>`<button class="job" data-job="${j}">#${j}</button>`).join('');
const options=(id,entries,sel)=>{$(id).replaceChildren(...entries.map(([v,t])=>new Option(t,v)));$(id).value=String(sel)};
const pressed=(id,yes)=>$(id).setAttribute('aria-pressed',String(yes));
const parts=(pieces,max)=>`<div class="parts">${pieces.map(([c,n,t])=>`<i title="${n}　${ms(t)}" style="width:${100*t/max}%;background:${c}"></i>`).join('')}</div>`;
function tip(ev,text) {
 const el=$('tip');el.textContent=text;el.hidden=!text;if(!text)return;
 el.style.left=limit(ev.clientX+12,4,innerWidth-el.offsetWidth-4)+'px';
 el.style.top=(ev.clientY+el.offsetHeight+16>innerHeight?Math.max(3,ev.clientY-el.offsetHeight-12):ev.clientY+12)+'px';
}
function hideTip(){$('tip').hidden=true}
let runs,seed,rid=0,tok=1,side=0,layer=1,view='schedule',isMedian=false,total=0,span=72,mid=0,instant=0;
let hits=[],area,reqArea,wipArea,probes,drag,loading=0;
function activeRun(){return runs[side]}
function req(i=side){return runs[i].req[rid]}
function selected(i=side){const r=req(i);return runs[i].dec[r.d][r.steps[tok-1]]}
function atToken(i){return req(i).tokens_ms[tok-1]}
function bounds(){return [mid-span/2,mid+span/2]}
function canvas(id,height){
 const el=$(id),w=el.clientWidth,dpr=Math.max(1,window.devicePixelRatio||1);
 el.style.height=height+'px';el.width=Math.round(w*dpr);el.height=Math.round(height*dpr);
 const ctx=el.getContext('2d');ctx.scale(dpr,dpr);ctx.textBaseline='middle';
 return [ctx,w];
}
function text(c,t,x,y,align='left',fill=color.muted,bold=false,size=12){
 c.fillStyle=fill;c.textAlign=align;c.font=(bold?'600 ':'')+size+'px "Segoe UI","Microsoft YaHei",sans-serif';c.fillText(t,x,y);
}
function rect(c,x,y,w,h,fill){c.fillStyle=fill;c.fillRect(x,y,w,h)}
function rule(c,x,y,to,bottom,stroke,width=1){
 c.beginPath();c.strokeStyle=stroke;c.lineWidth=width;c.moveTo(x,y);c.lineTo(to,bottom);c.stroke()
}
function findExamples(){
 const candidates=runs[0].req.filter(r=>r.arrival_ms>=5000 && r.arrival_ms<35000);
 const pick={sample:[candidates[Math.floor(candidates.length*.5)].seq,1,0]};
 let best=-1,longest=-1,score=-1;
 for(const row of candidates){
  const j=row.seq, r=runs[1].req[j];
  const diff=Math.abs(r.ttft-row.ttft);
  if(diff>best){best=diff;pick.gap=[j,1,Number(r.ttft>row.ttft)]}
  for(const [i,q] of [row,r].entries()){
   for(let k=1;k<64;k++){
    const t=q.tokens_ms[k]-q.tokens_ms[k-1];
    if(t>longest){longest=t;pick.itl=[j,k+1,i]}
   }
  }
  // A middle-of-trace example with different routes and activity on both layouts.
  if(r.d===2 && row.d===1 && row.arrival_ms>14000 && row.arrival_ms<26000 && diff<10){
   const s=diff-0.0005*Math.abs(row.arrival_ms-20000);
   if(s>score){score=s;pick.sample=[j,1,0]}
  }
 }
 return pick;
}
async function loadSeed(value){
 const id=++loading; $('status').hidden=false;$('status').textContent='正在读取种子 '+value+' 的两条仿真轨迹…';$('app').hidden=true;hideTip();
 try{
  if(!window.DecompressionStream)throw Error('请使用新版 Chrome、Edge 或 Firefox 打开此文件。');
  const raw=atob($('s'+value).textContent),bytes=new Uint8Array(raw.length);
  for(let j=0;j<raw.length;j++)bytes[j]=raw.charCodeAt(j);
  const stream=new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
  const data=await new Response(stream).json();if(id!==loading)return;
  runs=data.runs;seed=data.seed;
  total=Math.max(37000,...runs.flatMap(r=>r.req.map(q=>q.end_ms)));
  for(const run of runs){
   run.events=run.req.flatMap(q=>[[q.arrival_ms,1],[q.end_ms,-1]]).sort((a,b)=>a[0]-b[0]);
   let n=0;for(const e of run.events){n+=e[1];e[1]=n}
  }
  $('rid').max=runs[0].req.length-1;$('cursor').max=total;
  probes=findExamples();$('status').hidden=true;$('app').hidden=false;
  stats(false);quick('sample');
 }catch(e){if(id===loading)$('status').textContent='轨迹读取失败。'+e.message}
}
function stats(useMedian){
 isMedian=useMedian;pressed('median',isMedian);pressed('round',!isMedian);
 $('summary').innerHTML=table(['原图 QPS / C','卡数配比','平均并发 C','整机 TPS','TPS/user','TTFT (ms)','TPOT (ms)','端到端 (ms)'],
 runs.map((r,i)=>{
  const v=isMedian?meta.medians[i]:r.metrics;
  return [mark(i),names[i],fmt(v.c_mean),fmt(v.tps,2),fmt(v.tps_user,2),fmt(v.ttft_ms,2),fmt(v.tpot_ms,4),fmt(v.e2e_ms,2)];
 }));
 const m=runs[0].metrics;
 $('note').textContent=(isMedian?'表中各项独立取五轮中位数。下方仍显示种子 '+seed+' 的单轮轨迹。':
 `种子 ${seed} 共 ${m.trace_size} 个请求，窗口内到达 ${m.arrivals} 个。左右两组在 30 秒内分别输出 ${m.tokens.toLocaleString('en-US')} 和 ${runs[1].metrics.tokens.toLocaleString('en-US')} 个 token。`)
 +(seed===46?' 本轮两个点的平均并发与横纵坐标都与原图一致。':' 第一列沿用原图标签，当前轮次的数值可能不同。');
}
function focusStep(){
 const a=selected(0),b=selected(1);
 mid=(Math.min(a[0],b[0])+Math.max(a[2],b[2]))/2;
 span=Math.max(tok===1?88:32,Math.abs(a[0]-b[0])+15);
 if(tok===1){mid-=12;span=Math.max(span,Math.max(a[2],b[2])-req().arrival_ms+22)}
}
function select(j,k=1,i=side,refocus=true){
 rid=limit(j,0,runs[0].req.length-1);tok=limit(k,1,64);side=i;
 $('rid').value=rid;$('tok').value=tok;$('side').value=side;
 $('reqinfo').textContent=`请求 #${rid}　到达 ${ms(req().arrival_ms)}　·　${runs.map((_,idx)=>`P${req(idx).p} → A${req(idx).d}`).join('　与　')}`;
 $('inspect').textContent=`黑框定位两组请求 #${rid} 的第 ${tok} 个 token。点击色块查看事件，拖动平移，Ctrl + 滚轮缩放。`;
 if(refocus){focusStep();instant=req().arrival_ms+.01}
 render();
}
function quick(key){
 const [j,k,i]=probes[key];select(j,k,i);
 if(key==='gap'&&view!=='request')setView('request');
 if(key==='itl'&&view!=='request')setView('request');
}
function setView(v){
 view=v;hideTip();
 for(const key of ['schedule','request','overview'])pressed(key,key===v);
 $('system').hidden=v!=='schedule';$('single').hidden=v!=='request';$('whole').hidden=v!=='overview';
 $('inputs').hidden=$('shortcuts').hidden=v==='overview';render();
}
function render(){
 if(!runs||$('app').hidden)return;
 if(view==='schedule'){drawTracks();detail()}
 if(view==='request')client();
 if(view==='overview')overview();
}
function layerTimes(run,event){
 const cost=run.costs[event[3].length],a=cost.attention_ms/36,w=(cost.wire_ms+cost.startup_ms)/72,f=cost.ffn_device_ms/36;
 const result=[],waits=event[4];let ptr=0,at=event[0]+a+w;
 for(let i=1;i<=36;i++){
  const wait=waits[ptr]?.[0]===i?waits[ptr++][1]:0;
  const start=at+wait,end=start+f;
  result.push([at,start,end,wait]);at=end+2*w+a;
 }
 return result;
}
function stepSelect(i,w,n,refocus=true,explicit=null){
 const lane=runs[i].dec[w],index=limit(n,0,lane.length-1),cell=lane[index];
 const j=explicit??(cell[3].includes(rid)?rid:cell[3][0]);
 const token=runs[i].req[j].steps.indexOf(index)+1;
 if(!token)throw Error('请求与步号不一致');
 select(j,token,i,refocus);
}
function drawTracks(){
 const mobile=$('tracks').clientWidth<600, height=mobile?19:20, header=25,gap=9;
 const h=29+height*17+2*(header+gap),[c,W]=canvas('tracks',h),x0=mobile?60:87,width=W-x0-4;
 span=limit(span,.02,Math.min(total,600));mid=limit(mid,span/2,total-span/2);
 const [lo,hi]=bounds(),x=t=>x0+width*(t-lo)/span;
 area={lo,hi,x0,width};hits=[];
 $('pan').value=100000*lo/(total-span);$('scale').textContent=fmt(span,span>=10?0:span>=1?1:2)+' ms';
 $('range').textContent=fmt(lo,span<1?4:2)+' – '+fmt(hi,span<1?4:2)+' ms';
 $('minus').disabled=span>=600;$('plus').disabled=span<=.020001;
 $('fLegend').textContent=span/width>.00013?'FFN 起点':'FFN 服务';
 const sections=mobile?2:Math.min(8,Math.floor(width/125));
 for(let j=0;j<=sections;j++){
  const t=lo+(hi-lo)*j/sections,xx=x(t);
  rule(c,xx,23,xx,h-4,color.grid);
  text(c,fmt(t,span>=100?1:span>=5?2:4),xx,10,j===0?'left':j===sections?'right':'center');
 }
 text(c,'时间 / ms',2,10,'left',color.muted,false,11);
 let y=25;
 for(const [i,run] of runs.entries()){
  const q=req(i),selectedIndex=q.steps[tok-1];
  rect(c,0,y,W,header-2,soft[i]);
  text(c,(i?'右点  ':'左点  ')+dots[i]+'    '+names[i],8,y+11,'left',cols[i],true,mobile?11:12);
  text(c,(mobile?'':`请求 #${rid}　·　Token ${tok}　·　`)+`A${q.d} 步 ${selectedIndex}`,W-8,y+11,'right',cols[i],true,mobile?10:12);
  y+=header;
  function lane(label){
   text(c,label,3,y+height/2,'left',color.muted,false,mobile?10:12);
   rule(c,x0,y+height,W,y+height,'#eff3f6');
   y+=height;return y-height;
  }
  function bar(row,s,e,fill,it,selected=false,label=''){
   if(e<=lo||s>=hi||e<=s)return;
   const left=x(Math.max(s,lo)),right=x(Math.min(e,hi)),size=right-left;
   const top=row+3,bh=height-6;
   rect(c,left,top,Math.max(.7,size-.65),bh,fill);
   if(selected){c.strokeStyle=color.ink;c.lineWidth=1.75;c.strokeRect(left-1,top-1,Math.max(2,size+1),bh+2)}
   if(size>Math.max(24,label.length*7+10)&&label)text(c,label,(left+right)/2,row+height/2,'center','#fff',false,10);
   hits.push({l:left,r:Math.max(left+1,right),y:row,h:height,i,s,e,...it});
  }
  function visible(list,end,draw){
   let l=0,r=list.length;while(l<r){let m=(l+r)>>1;if(list[m][end]<=lo)l=m+1;else r=m}
   for(let k=l;k<list.length&&list[k][0]<hi;k++)draw(list[k],k);
  }
  for(const [w,list] of run.pre.entries()){
   const row=lane('P'+w);
   visible(list,1,([s,e,ids],n)=>bar(row,s,e,color.pre,{type:'预填充 P'+w,w,n,ids},false,ids.length===1?'#'+ids[0]:ids.length+' 个请求'));
  }
  for(const [w,list] of run.kv.entries()){
   const row=lane('KV → A'+w);
   visible(list,1,([s,e,ids],n)=>bar(row,s,e,color.kv,{type:'KV → A'+w,w,n,ids},false,'KV'));
  }
  const all=[];
  for(const [w,list] of run.dec.entries()){
   const row=lane('A'+w);
   visible(list,2,(event,n)=>{
    const [s,b,end,ids]=event,on=w===q.d&&n===selectedIndex,info={w,n,ids,dec:true};
    bar(row,s,b,cols[i],{...info,type:'解码 A'+w},on,`步 ${n}`);
    bar(row,b,end,color.wait,{...info,type:'等待提交 A'+w});
    all.push({event,info});
   });
   visible(run.blocks[w],1,([s,b,ids],n)=>bar(row,s,b,color.wait,{type:'等待启动 A'+w,w,n,ids}));
  }
  const fRow=lane('F · TP16');
  const services=[];
  for(const {event,info} of all){
   for(const [k,[at,start,end,wait]] of layerTimes(run,event).entries()){
    if(start<hi&&end>lo)services.push([start,end,{...info,type:'FFN 服务',layer:k+1,wait}]);
   }
  }
  services.sort((a,b)=>a[0]-b[0]);
  for(const [s,e,it] of services){
   const left=x(Math.max(lo,s)),right=x(Math.min(hi,e));
   const tick=span/width>.00013;
   if(tick)rect(c,left,fRow+height/2-2,1,4,color.ffn);
   else rect(c,left,fRow+3,right-left,height-6,color.ffn);
   hits.push({l:left,r:Math.max(left+1,right),y:fRow,h:height,i,s,e,...it});
  }
  const out=lane('输出 #'+rid);
  for(const [k,t] of q.tokens_ms.entries()){
   if(t<lo||t>=hi)continue;
   const xx=x(t);
   rect(c,xx-1,out+3,2,height-6,k+1===tok?cols[i]:color.ink);
   hits.push({l:xx-2,r:xx+2,y:out,h:height,i,s:t,e:t,ids:[rid],type:'输出 token '+(k+1),token:k+1});
  }
  for(const t of [5000,35000]){
   if(t<=lo||t>=hi)continue;
   c.setLineDash([4,3]);rule(c,x(t),out+height-height*(run.pre.length+run.dec.length*2+2),x(t),out+height,'#a12c51',1.5);c.setLineDash([]);
  }
  y+=gap;
 }
}

function detail(){
 const run=activeRun(),q=req(),idx=q.steps[tok-1],e=selected(),cost=run.costs[e[3].length];
 $('step').max=run.dec[q.d].length-1;$('step').value=idx;
 $('prev').disabled=idx===0;$('next').disabled=idx===run.dec[q.d].length-1;
 options('rep',run.dec.map((_,w)=>[w,'A'+w]),q.d);
 const layers=layerTimes(run,e),queue=layers.reduce((v,t)=>v+t[3],0);
 const pieces=[[cols[side],'Attention',cost.attention_ms],[color.kv,'A–F 通信',cost.wire_ms+cost.startup_ms],
 [color.ffn,'FFN 计算',cost.hpp2_compute_ms],['#425594','TP 规约',cost.hpp2_reduce_ms],['#d69550','FFN 排队',queue],
 [color.host,'调度间隔',Math.max(0,e[1]-e[0]-cost.total_ms-queue)],[color.wait,'提交等待',e[2]-e[1]]];
 $('details').innerHTML=`<p>${mark(side)}　A${q.d} 步 ${idx}　·　${ms(e[0])} 至 ${ms(e[2])}　·　耗时 <b>${ms(e[2]-e[0])}</b>　·　实际批宽 ${e[3].length}　·　H200 图宽 ${cost.graph_width}</p>`
 +parts(pieces,e[2]-e[0])+'<div class="row keys">'+pieces.map(([c,t,v])=>sw(c,t+' <b>'+us(v)+'</b>')).join('')+'</div>'
 +`<div>同批请求 ${jobs(e[3])}</div>`;
 const high=Math.max(...layers.map(t=>t[2]-t[0]));
 $('layers').innerHTML=layers.map(([at,s,b,w],k)=>`<button data-l="${k+1}" aria-pressed="${layer===k+1}" title="第 ${k+1} 层，排队 ${us(w)}，服务 ${us(b-s)}"><i class="queue" style="height:${w/high*48}px"></i><i style="height:${(b-s)/high*48}px"></i>${k+1}</button>`).join('');
 $('layer').value=layer;
 const [at,s,b,w]=layers[layer-1];
 $('layerStats').innerHTML=values([['FFN 层号',layer+' / 36'],['到达 (ms)',fmt(at,6)],['开始 (ms)',fmt(s,6)],['结束 (ms)',fmt(b,6)],['排队时间',us(w)],['设备服务',us(b-s)]])
 +'<p class="small">紫色为 FFN 设备服务，红色为排队。每层时刻按引擎记录的步起点、实际批宽与各层等待还原。分解条显示各环节总耗时，次序仅用于分类。</p>';
}
function labelBoundary(t){
 const counts=runs.map(r=>r.req.map(q=>q.tokens_ms.filter(tt=>tt<t).length));
 const diff=counts[0].map((x,i)=>x-counts[1][i]);
 const sum=diff.reduce((a,b)=>a+b,0);
 const max=diff.map(Math.abs).reduce((a,b,k,arr)=>arr[a]>=b?a:k,0);
 return {counts,diff,sum,j:max};
}
function boundary(t){
 const ref=labelBoundary(t);
 const j=ref.diff[ref.j]!==0?ref.j:runs[0].req.reduce((a,r)=>Math.abs(r.first_ms-t)<Math.abs(a.first_ms-t)?r:a).seq;
 const k=limit(Math.min(...ref.counts.map(c=>c[j]))+1,1,64);
 select(j,k,0);setView('schedule');mid=t-12;span=138;drawTracks();
 const diff=ref.sum,net=runs[0].metrics.tokens-runs[1].metrics.tokens;
 $('inspect').innerHTML=`<b>${t/1000} 秒边界</b>　请求 #${j} 此前已输出 ${ref.counts[0][j]} / ${ref.counts[1][j]} 个 token（左 / 右）。所有请求在该时刻之前的累计输出差为 ${diff} 个（左减右），30 秒窗口内净差为 ${net} 个。`;
}
function client(){
 const qs=runs.map((_,i)=>req(i));
 $('lifeTitle').textContent=`请求 #${rid} 的生命周期`;
 const duration=Math.max(...qs.map(q=>q.e2e));
 const legends=[[color.host,'等 P'],[color.pre,'预填充'],['#bf9e76','交接准备与等待'],[color.kv,'KV 传输'],['#9296cb','KV 结束至首 token'],[color.ink,'后续 63 个间隔'],['#bac6d2','收尾']];
 $('life').innerHTML='<div class="row keys">'+legends.map(([c,n])=>sw(c,n)).join('')+'</div>'+qs.map((q,i)=>{
  const times=[q.arrival_ms,q.prefill_start_ms,q.prefill_end_ms,q.kv_start_ms,q.kv_end_ms,q.first_ms,q.last_ms,q.end_ms];
  const ps=legends.map(([c,n],k)=>[c,n,times[k+1]-times[k]]);
  return `<div class="lifeRow">${mark(i)}${parts(ps,duration)}<span>${fmt(q.e2e,2)} ms</span></div>`;
 }).join('');
 $('reqStats').innerHTML=table(['配比','路由','等待 P','预填充','KV 传输','TTFT','TPOT','端到端'],qs.map((q,i)=>[
  names[i],`P${q.p} → A${q.d}`,ms(q.prefill_start_ms-q.arrival_ms),ms(q.prefill_end_ms-q.prefill_start_ms),ms(q.kv_end_ms-q.kv_start_ms),ms(q.ttft),ms(q.tpot),ms(q.e2e)]));
 const [c,W]=canvas('intervals',205),left=40,unit=(W-left-8)/63;
 const ds=qs.map(q=>q.tokens_ms.slice(1).map((t,k)=>t-q.tokens_ms[k])),max=Math.ceil(Math.max(...ds.flat())*1.08);
 reqArea={left,unit,ds};
 for(let i=0;i<=4;i++){
  const y=176-i*37;rule(c,left,y,W-6,y,color.grid);text(c,fmt(max*i/4,1),left-7,y,'right');
 }
 for(let j=0;j<63;j++){
  const x=left+j*unit;
  if(j===tok-2)rect(c,x,16,unit,160,'#d4e4f6');
  for(let i=0;i<2;i++){
   const h=ds[i][j]/max*148;rect(c,x+.04*unit+i*unit*.475,176-h,unit*.435,h,cols[i]);
  }
  if(j===0||(j+2)%(W<600?16:8)===0)text(c,String(j+2),x+unit*.5,192,'center',color.muted,false,11);
 }
 text(c,tok===1?'第 1 个 token 对应 TTFT':'选中第 '+tok+' 个 token',left,10,'left',color.ink,true);
 $('tokenStats').innerHTML=table(['标注','Token','A 副本','解码步','实际批宽','输出时刻','间隔 / TTFT',''],qs.map((q,i)=>[mark(i),tok,'A'+q.d,q.steps[tok-1],selected(i)[3].length,ms(atToken(i)),ms(tok===1?q.ttft:ds[i][tok-2]),`<button data-back="${i}">查看此步</button>`]));
}
function occupancy(run,t){
 let l=0,r=run.events.length;
 while(l<r){const m=(l+r)>>1;if(run.events[m][0]<=t)l=m+1;else r=m}
 return l?run.events[l-1][1]:0;
}
function overview(){
 const [c,W]=canvas('wip',290),x0=32,w=W-42,xx=t=>x0+w*t/total;
 const max=Math.max(...runs.map(r=>Math.max(...r.events.map(e=>e[1]))))+1;
 const yy=n=>255-216*n/max;
 wipArea={x0,w};
 rect(c,x0,28,xx(5000)-x0,227,'#f0f3f7');rect(c,xx(35000),28,xx(total)-xx(35000),227,'#f0f3f7');
 const spacing=Math.ceil(max/5);
 for(let n=0;n<=max;n+=spacing){
  rule(c,x0,yy(n),xx(total),yy(n),color.grid);text(c,n,x0-6,yy(n),'right');
 }
 for(let j=0;j<=35;j+=W<550?10:5){
  const x=xx(j*1000);text(c,j+' s',x,273,'center');rule(c,x,29,x,255,color.grid);
 }
 for(const t of [5000,35000])rule(c,xx(t),28,xx(t),255,'#849dad');
 text(c,'统计窗口   5–35 s',(xx(5000)+xx(35000))/2,13,'center',color.ink,true);
 if(W>650){text(c,'预热',xx(2500),13,'center');text(c,'收尾',(xx(35000)+xx(total))/2,13,'center')}
 runs.forEach((r,i)=>{
  c.strokeStyle=cols[i];c.lineWidth=1.45;c.beginPath();c.moveTo(x0,yy(0));let last=0;
  for(const [t,n] of r.events){c.lineTo(xx(t),yy(last));c.lineTo(xx(t),yy(n));last=n}
  if(i)c.setLineDash([4,2]);c.stroke();c.setLineDash([]);
 });
 instant=limit(instant,0,total);$('cursor').value=instant;
 $('instant').textContent=fmt(instant/1000,5)+' s';
 rule(c,xx(instant),26,xx(instant),255,color.ink,1.6);
 $('active').innerHTML=runs.map((r,i)=>{
  const ids=r.req.filter(q=>q.arrival_ms<=instant&&instant<q.end_ms).map(q=>q.seq);
  return `<p>${mark(i)}　此刻在途 <b>${ids.length}</b> 个　${ids.length?jobs(ids):'暂无请求'}</p>`;
 }).join('');
 $('counts').innerHTML=table(['配置','窗口内到达','窗口内完成','窗口开始在途','窗口结束在途','输出 token 数','平均并发 C'],
 runs.map(({metrics:m},i)=>[names[i],m.arrivals,m.completions,m.wip_start,m.wip_end,m.tokens,fmt(m.c_mean)]));
}
function pan(t){mid=t;drawTracks();hideTip()}
function zoom(factor,portion=.5){
 const before=span;span=limit(span*factor,.02,600);pan(mid+(portion-.5)*(before-span));
}
function eventAt(ev){
 const r=$('tracks').getBoundingClientRect(),x=ev.clientX-r.left,y=ev.clientY-r.top;
 return hits.find(t=>t.y<=y&&y<t.y+t.h&&x>=t.l&&x<t.r)
}
function labelEvent(it){
 if(it.token)return names[it.i]+'　请求 #'+rid+'　'+it.type+'　'+fmt(it.s,6)+' ms';
 return `${names[it.i]}　${it.type}${it.dec?' · A'+it.w+' 步 '+it.n:''}${it.layer?' · 第 '+it.layer+' 层':''}\n${fmt(it.s,6)} – ${fmt(it.e,6)} ms\n耗时 ${us(it.e-it.s)}${it.layer?'　排队 '+us(it.wait):''}\n请求 ${it.ids.map(id=>'#'+id).join('、')}`;
}
function hitClick(ev){
 const it=eventAt(ev);if(!it)return;
 if(it.token){select(rid,it.token,it.i,false);$('inspect').textContent=names[it.i]+'　请求 #'+rid+'　第 '+it.token+' 个 token 于 '+fmt(it.s,6)+' ms 输出。';return}
 if(it.dec){
  if(it.layer)layer=it.layer;
  stepSelect(it.i,it.w,it.n,false);
 }
 $('inspect').innerHTML=`<b>${names[it.i]}　${it.type}${it.dec?' · 步 '+it.n:''}${it.layer?' · 第 '+it.layer+' 层':''}</b>　${fmt(it.s,6)} – ${fmt(it.e,6)} ms　·　${us(it.e-it.s)}　${jobs(it.ids)}`;
}
function jumpStep(n){stepSelect(side,req().d,n)}
function pos(ev){return ev.clientX-ev.currentTarget.getBoundingClientRect().left}
const tracks=$('tracks');
tracks.onpointerdown=e=>{if(e.button!==0)return;drag={x:e.clientX,mid};tracks.setPointerCapture(e.pointerId);hideTip()};
tracks.onpointermove=e=>{
 if(drag){pan(drag.mid-(e.clientX-drag.x)*span/area.width);return}
 const it=eventAt(e);if(it)tip(e,labelEvent(it));else hideTip();
};
tracks.onpointerup=e=>{if(drag&&Math.abs(drag.x-e.clientX)<3)hitClick(e);drag=null};
tracks.onpointercancel=()=>drag=null;
tracks.addEventListener('wheel',e=>{if(e.ctrlKey){e.preventDefault();zoom(e.deltaY>0?1.35:1/1.35,limit((pos(e)-area.x0)/area.width,0,1))}},{passive:false});
function col(e){return limit(Math.floor((pos(e)-reqArea.left)/reqArea.unit),0,62)}
$('intervals').onpointermove=e=>{
 const j=col(e);tip(e,`第 ${j+2} 个 token\n左点　${ms(reqArea.ds[0][j])}\n右点　${ms(reqArea.ds[1][j])}`);
};
$('intervals').onclick=e=>select(rid,col(e)+2);
function wipTime(e){return limit((pos(e)-wipArea.x0)/wipArea.w*total,0,total)}
$('wip').onpointermove=e=>{const t=wipTime(e);tip(e,`${ms(t)}\n左点在途 ${occupancy(runs[0],t)} 个\n右点在途 ${occupancy(runs[1],t)} 个`)};
$('wip').onclick=e=>{instant=wipTime(e);overview()};
for(const el of document.querySelectorAll('canvas'))el.onpointerleave=hideTip;
$('cursor').oninput=e=>{instant=+e.target.value;overview()};
$('go').onclick=()=>select(num('rid',0,runs[0].req.length-1),num('tok',1,64));
for(const id of ['rid','tok'])$(id).onkeydown=e=>{if(e.key==='Enter')$('go').click()};
$('step').onchange=()=>jumpStep(num('step',0,activeRun().dec[req().d].length-1));
$('step').onkeydown=e=>{if(e.key==='Enter')$('step').blur()};
$('layer').onchange=e=>{layer=+e.target.value;detail()};
$('layerFocus').onclick=()=>{
 const [at,s,e]=layerTimes(activeRun(),selected())[layer-1];
 span=.02;pan((s+e)/2);
 $('inspect').textContent=names[side]+'　A'+req().d+' 步 '+req().steps[tok-1]+' 第 '+layer+' 层　FFN 设备服务 '+us(e-s)+'，排队 '+us(s-at)+'。点击“回到所选”恢复对照。';
 $('tracks').scrollIntoView({block:'center'});
};
$('side').onchange=e=>{side=+e.target.value;focusStep();render()};
$('rep').onchange=e=>{
 const w=+e.target.value,t=selected()[0],lane=activeRun().dec[w];
 let idx=lane.findIndex(step=>step[0]>=t);if(idx<0)idx=lane.length-1;
 if(idx>0&&Math.abs(lane[idx-1][0]-t)<Math.abs(lane[idx][0]-t))idx--;
 stepSelect(side,w,idx);
};
$('prev').onclick=()=>jumpStep(req().steps[tok-1]-1);
$('next').onclick=()=>jumpStep(req().steps[tok-1]+1);
$('pan').oninput=e=>pan(+e.target.value/100000*(total-span)+span/2);
$('plus').onclick=()=>zoom(.5);$('minus').onclick=()=>zoom(2);
$('prevTime').onclick=()=>pan(mid-span*.6);$('nextTime').onclick=()=>pan(mid+span*.6);
$('center').onclick=()=>{focusStep();drawTracks()};
$('round').onclick=()=>stats(false);$('median').onclick=()=>stats(true);
$('help').onclick=()=>$('guide').showModal();$('close').onclick=()=>$('guide').close();
$('seed').onchange=e=>loadSeed(+e.target.value);
for(const v of ['schedule','request','overview'])$(v).onclick=()=>setView(v);
document.addEventListener('click',ev=>{
 const b=ev.target.closest('button');if(!b)return;
 const a=b.dataset;
 if(a.quick)quick(a.quick);
 if(a.open){focusStep();setView(a.open)}
 if(a.job!==undefined){select(+a.job,1);setView('request')}
 if(a.l){layer=+a.l;detail()}
 if(a.back!==undefined){side=+a.back;$('side').value=side;focusStep();setView('schedule')}
 if(a.edge)boundary(+a.edge);
});
let frame=0;window.addEventListener('resize',()=>{cancelAnimationFrame(frame);frame=requestAnimationFrame(render)});
$('legend').innerHTML=sw(color.pre,'预填充')+sw(color.kv,'KV')+sw(cols[0],'左点解码')+sw(cols[1],'右点解码')+sw(color.ffn,'<span id="fLegend">FFN 起点</span>')+sw(color.wait,'阻塞')+sw(color.ink,'输出 token');
$('legend2').innerHTML=sw(cols[0],'左点 · P4/A4/F8')+sw(cols[1],'右点 · P2/A6/F8');
options('layer',Array.from({length:36},(_,i)=>[i+1,'第 '+(i+1)+' 层']),1);
options('seed',meta.seeds.map(n=>[n,'种子 '+n]),46);
loadSeed(46);
})();
