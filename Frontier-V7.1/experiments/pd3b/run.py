"""Run Frontier's PD-only C++ replay in deterministic paired batches."""
import sys,os,subprocess,shutil,statistics,time,itertools,math
from pathlib import Path
from dataclasses import asdict,replace
from collections import defaultdict,Counter
from experiments.pd16.runner import Clock,unit,CONFIRM,BLIND
from experiments.pd16.io_tools import ROOT,sha,js,dump,check,write,close,data
from .model import Model,Layout,Policy
from .kv_layout import roundtrip

SRC=ROOT/'frontier'/'engine'/'pd3b_replay.cpp'
SMOKE=Clock(2,6,1,(19,29))
SEARCH=Clock(3,12,2,(101,211,307))
CHECK=Clock(8,45,3,(401,509,547))
FULL=Clock(10,120,5,CONFIRM.seeds+BLIND.seeds)
DEVICES=('GPU','DDR','HBM')

def build(folder):
    d=Path(folder)/'build';d.mkdir(exist_ok=True,parents=True)
    digest=sha(SRC)
    binary=d/('pd3b_'+digest[:10]+('.exe' if sys.platform=='win32' else ''))
    stamp=d/(binary.stem+'.json')
    if stamp.exists() and binary.exists() and js(stamp)['engine']==sha(binary):
        return binary
    cc=shutil.which('g++')
    if not cc:raise RuntimeError('g++ supporting C++17 is required')
    flags=['-std=c++17','-O3','-Wall','-Wextra','-pthread','-fno-fast-math','-ffp-contract=off']
    if sys.platform=='win32':flags.append('-static')
    subprocess.run([cc,*flags,str(SRC),'-o',binary.name],cwd=d,check=True)
    dump(stamp,dict(source=digest,engine=sha(binary),flags=flags,compiler=subprocess.check_output([cc,'--version'],text=True).splitlines()[0]))
    return binary

def cases(devices=DEVICES,caps=(16,32,64,128),policies=None):
    if policies is None:policies=[Policy(balance=a,wire=b) for a in ('round','least') for b in ('scatter','packed')]
    for m in devices:
        for t in ((2,)if m=='GPU' else (2,4,8,16)):
            unit=t if m=='GPU' else t//2
            for p in range(2,16,2):
                if (16-p)%unit:continue
                for cap in caps:
                    for u in policies:yield Layout(p,t,m,cap),u

def bounds(model,c,u):
    links=model.comm(c.device,c.tp,u)
    p=c.np*max(1000*i/(model.t.P[i]+i*(links['pack_ms']+links['read_ms']))for i in range(1,9))
    d=c.nd*max(1000*i/(64*r['step_ms'])for i,r in enumerate(model.curve(c.device,c.tp,u.bw,u.penalty_us,u.host,u.context,u.tied_bytes)[:c.cap],1))
    rx=1000*c.nd/(links['rx_ms']+links['unpack_ms'])
    tx=1000*min(math.ceil(c.np/2),math.ceil((c.total-c.p)/4))/links['send_ms']
    return dict(p_bound=p,d_bound=d,rx_bound=rx,fabric_bound=tx,upper=min(p,d,rx,tx))

def run(model,name,points,clock,threads,force=False):
    prog=build(model.folder)
    out=model.folder/'runs'/name;out.mkdir(exist_ok=True,parents=True)
    pts=list(dict.fromkeys(points))
    check(pts,'empty stage')
    prof=list(dict.fromkeys((c,u,tag)for c,u,q,tag in pts))
    ids={k:i for i,k in enumerate(prof)}
    n=len(pts)*len(clock.seeds)
    plan=[f'{len(clock.seeds)} {len(ids)} {n}']
    limit=max(q for c,u,q,tag in pts)
    trace=[]
    for s in clock.seeds:
        path=out/('arrival_'+str(s)+'.bin')
        payload=unit(s,clock.end*limit+1)
        path.write_bytes(payload)
        plan.append(f'{len(payload)//8} {path.name}')
        trace.append([s,sha(path)])
    meta=[]
    for idx,(c,u,tag) in enumerate(prof):
        plan.append(model.serialize(c,u))
        meta.append(dict(profile=idx,config=c.key,tag=tag,**asdict(c),**asdict(u),replicas=c.nd,
            max_live=model.maxlive(c,u),**model.comm(c.device,c.tp,u),**bounds(model,c,u)))
    labels=[]
    for c,u,q,tag in pts:
        idx=ids[c,u,tag]
        for j,seed in enumerate(clock.seeds):
            key=len(labels);plan.append(f'{key} {idx} {j} {q} {clock.warm} {clock.window} {clock.guard}')
            labels.append(dict(profile=idx,device=c.device,config=c.key,tag=tag,policy=u.key,p=c.p,d=c.total-c.p,
             tp=c.tp,replicas=c.nd,cap=c.cap,qps=q,seed=seed,window=clock.window))
    inp=out/'jobs.txt'
    inp.write_text('\n'.join(plan)+'\n',encoding='ascii')
    spec=out/'profiles.csv';write(spec,meta)
    stamp=dict(stage=name,n=n,points=len(pts),clock=asdict(clock),plan=sha(inp),
               metadata=sha(spec),source=sha(SRC),binary=sha(prog),traces=trace)
    final=out/'runs.csv'
    if not force and final.exists() and (out/'stamp.json').exists():
        prior=js(out/'stamp.json')
        if all(prior[k]==stamp[k] for k in ('plan','metadata','source','binary')) and prior['output']==sha(final):
            print('reuse',name,n,flush=True);return data(final)
    dump(out/'design.json',stamp)
    t=time.monotonic()
    print('start',name,len(pts),'points',n,'replays',threads,'threads',flush=True)
    subprocess.run([str(prog),'jobs.txt','metrics.csv',str(threads)],cwd=out,check=True)
    rows=data(out/'metrics.csv')
    check(len(rows)==n,'row count')
    for i,(r,k)in enumerate(zip(rows,labels)):
        info=meta[k['profile']]
        check(r['id']==i and r['kv_count']==r['trace_n'] and r['all_tokens']==64*r['kv_count'],'complete trace')
        check(r['w0']+r['arrivals']==r['w3']+r['completions'],'cohort conservation')
        close(r['ttft']+63*r['tpot']+model.t.close,r['e2e'],'e2e')
        close(r['tpot'],r['decode']+r['preblock']+r['postblock']+r['mem_stall'],'D time sum')
        close(r['ttft'],sum(r[x] for x in ('entry','pqueue','pwork','handoff','kvqueue','service','post','admit','firststep')),'P and D time sum')
        close(r['user']*r['tpot'],1000.,'speed');close(r['tps']*clock.window,r['tokens'],'window output')
        close(r['service'],info['rx_ms']+info['unpack_ms'],'rx')
        for item in ('tx_time','pack','unpack'):
            close(r[item],info[{'tx_time':'send_ms','pack':'pack_ms','unpack':'unpack_ms'}[item]],item)
        check(max(r[x]for x in ('p_busy','kv_busy','d_busy','fabric_busy'))<1.000001,'resources')
        check(min(r[x]for x in ('preblock','postblock','mem_stall','kvqueue'))>=-1e-7,'accounting')
        r.update(k);r['memory_ok']=int(r['max_live']<=info['max_live'])
        r['ok']=int(r['stable'] and r['ttft_ok'] and r['memory_ok'])
    write(final,rows)
    dump(out/'stamp.json',dict(**stamp,seconds=round(time.monotonic()-t,3),output=sha(final)))
    print('finish',name,'passed',sum(x['ok']for x in rows),'/',n,'seconds',round(time.monotonic()-t,2),flush=True)
    return rows

def smoke(m,threads):
    dump(m.folder/'profiles/roundtrip.json',roundtrip())
    m.export()
    policies=[Policy(wire,ov,routing) for wire in ('scatter','packed')
              for ov in ('serial','async') for routing in ('round','least')]
    pts=[(c,u,q,'smoke') for c,u in cases(caps=(32,),policies=policies)
         for q in (25,100,300)]
    rows=run(m,'smoke',pts,SMOKE,threads)
    print('overlap examples',[(r['device'],r['policy'],round(r['user'],1))for r in rows if r['seed']==19 and r['tp']==16 and r['device']=='HBM' and r['qps']==100])
    return rows

if __name__=='__main__':
    smoke(Model(Path(sys.argv[1])),int(sys.argv[2]) if len(sys.argv)>2 else 8)
