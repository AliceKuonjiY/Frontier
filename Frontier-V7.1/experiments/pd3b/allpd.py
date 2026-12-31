"""Allocation search. Every scenario and every offered QPS independently competes
across all physically realizable P/D splits. No fixed-split experiment is used.
Times are in ms. Only the confirmed Qwen2.5-3B H200 TP2 data are used.
"""
from .run import *
from functools import lru_cache
import argparse
CAPS=(8,16,32,64,128)
SPLITS=tuple(range(2,16,2))
TRAIN=Clock(4,24,3,(101,211,307))
TUNE=Clock(8,45,3,(401,509,547))
VERIFY=Clock(10,120,5,(601,701,809,907,1009,4001,4021,4051,4091,4127))
LONG=Clock(20,360,10,(6101,6131,6197,6211,6257,6271,6299,6311,6361,6397))
# Dense where speed crosses or capacity changes, common across all devices.
GRID=tuple(sorted({10,25,50,75,100}|set(range(105,351,5))|set(range(375,1001,25))|
  set(range(1000,1101,5))|set(range(1100,1501,25))|set(range(1500,1611,5))|
  {1625,1650,1675}|set(range(1700,1811,5))))
CONTROL=(50,100,160,190,195,200,250,300,400,500,600,700,900,1000,1050,1055,1100,1200,
         1300,1400,1500,1550,1575,1600,1650,1700,1750,1775,1780,1800)
RISK=(100,300,500,900,1400,1575,1750)
PRIMARY='packed_async'
ABL=('scatter_serial','packed_serial','scatter_async')
PERT=('half','copy_2x','fence_50us','scatter_no_premium','bw50','bw100','proxy_p95',
      'proxy_mean','host_bounce','extra10','extra20','dispatch_2x','fp8_vocab','no_ctx_correction','guard')
INHERIT={'one_replica','two_cards','four_cards'}
SAME_GPU={'bw50','bw100','proxy_p95','proxy_mean','host_bounce','extra10','extra20','dispatch_2x','fp8_vocab'}
SCENARIOS=(PRIMARY,*ABL,*PERT)
def policy(tag,route,device):
    base=Policy(balance=route)
    if tag==PRIMARY:return base
    if tag in ABL:
        w,ov=tag.split('_')
        return replace(base,wire=w,overlap=ov)
    if tag=='guard':
        shared=replace(base,overlap='half',dma=2.)
        return shared if device=='GPU'else replace(shared,bw=.5,proxy='p95',penalty_us=20.)
    options=dict(half=dict(overlap='half'),copy_2x=dict(dma=2.),fence_50us=dict(fence_us=50.),
      scatter_no_premium=dict(wire='scatter',frag=0.),bw50=dict(bw=.5),bw100=dict(bw=1.),
      proxy_p95=dict(proxy='p95'),proxy_mean=dict(proxy='mean'),host_bounce=dict(proxy='host'),
      extra10=dict(penalty_us=10.),extra20=dict(penalty_us=20.),dispatch_2x=dict(host=2.),
      fp8_vocab=dict(tied_bytes=1),no_ctx_correction=dict(context=0.))
    return replace(base,**options[tag])

def profiles(tag):
    for d in DEVICES:
        if tag in SAME_GPU and d=='GPU':continue
        if tag=='no_ctx_correction' and d!='GPU':continue
        if tag=='scatter_no_premium' and d=='GPU':continue
        for c,u in cases((d,),CAPS,[policy(tag,route,d)for route in ('round','least')]):yield c,u

def rates(tag):return GRID if tag==PRIMARY else CONTROL if tag in ABL else RISK
def stage(tag):
    return ('grid' if tag==PRIMARY else 'controls' if tag in ABL else 'risk')
def alljobs(m,label):
    jobs=[];ledger=[];candidates=[]
    for tag in SCENARIOS:
        if stage(tag)!=label:continue
        groups=defaultdict(list)
        for c,u in profiles(tag):
            b=bounds(m,c,u)
            groups[c.device,c.p].append((b['upper'],c,u))
            candidates.append(dict(scenario=tag,device=c.device,config=c.key,policy=u.key,
                p=c.p,d=16-c.p,tp=c.tp,replicas=c.nd,cap=c.cap,**b))
        for d in {a[0]for a in groups}:
            check({p for t,p in groups if t==d}==set(SPLITS),'missing P/D split')
        for q in rates(tag):
            for (d,p),vs in groups.items():
                # For each split run ALL configurations that can plausibly
                # keep up. If all are analytically overloaded, still replay
                # one largest-capacity witness and retain its rejection.
                ok=[(c,u,q,tag) for upper,c,u in vs if q<=1.025*upper]
                lim,c,u=max(vs,key=lambda a:(a[0],a[1].cap,a[2].balance=='least'))
                jobs.extend(ok or [(c,u,q,tag)])
                ledger.append(dict(scenario=tag,device=d,qps=q,p=p,d=16-p,
                    enumerated=len(vs),eligible=len(ok),witness=int(not ok),replays=len(ok) or 1,upper=lim))
    write(m.folder/'profiles'/(label+'_limits.csv'),candidates)
    write(m.folder/'profiles'/(label+'_coverage.csv'),ledger)
    return jobs

ID=('device','config','policy','p','d','tp','replicas','cap','qps','tag')
FIELDS=('tps','user','tpot','ttft','ttft95','e2e','e2e95','tpot95','slo_rate','kvqueue','service','pqueue',
 'admit','decode','preblock','mem_stall','postblock','p_busy','kv_busy','d_busy','fabric_busy',
 'avg_batch','cap_rate','pack','unpack','tx_time','ratio','growth')
def key(r):return (r['tag'],r['device'],r['qps'],r['config'],r['policy'])
def by(rows,idx):
    pools=defaultdict(list)
    for r in rows:pools[idx(r)].append(r)
    return pools
def aggregate(rows):
    for k,v in by(rows,key).items():
        check(len({a['seed']for a in v})==len(v),'duplicate replay')
        a={s:v[0][s]for s in ID}
        a.update(n=len(v),passed=sum(r['ok']for r in v),valid=int(all(r['ok']for r in v)),
            stable=sum(r['stable']for r in v),memory_pass=sum(r['memory_ok']for r in v),
            worst95=max(r['ttft95']for r in v),min_user=min(r['user']for r in v))
        a.update({s:statistics.fmean(r[s]for r in v)for s in FIELDS})
        yield a
def process(m,name,jobs,clock,threads):
    rows=list(aggregate(run(m,name,jobs,clock,threads)))
    write(m.folder/'summary'/(name+'.csv'),rows)
    return rows
def make(r):
    c=Layout(r['p'],r['tp'],r['device'],r['cap'])
    u=policy(r['tag'],r['policy'].rsplit('_',1)[1],r['device'])
    check(c.key==r['config'] and u.key==r['policy'],'parameter reconstruction')
    return c,u,r['qps'],r['tag']

def screen(m,label,threads):
    jobs=alljobs(m,label)
    print(label,'independent search:',len(jobs),'settings',flush=True)
    result=process(m,label+'_train',jobs,TRAIN,threads)
    coverage=by(result,lambda r:(r['tag'],r['device'],r['qps']))
    check(all({r['p']for r in group}==set(SPLITS)for group in coverage.values()),'split audit')
    print(label,len(coverage),'individual demand/scenario/device groups × seven P/D splits',flush=True)

# A separate search pass across resource splits before the untouched final seeds.
RANK=Clock(10,80,5,(1601,1637,1663,1693,1723))
def groupid(r):return r['tag'],r['device'],r['qps']
def allocid(r):return (*groupid(r),r['p'])
def speed(r):return (r['user'],-r['e2e'],-r['cap'],r['config'],r['policy'])
def delay(r):return (-r['e2e'],r['user'],-r['worst95'],-r['cap'],r['config'],r['policy'])
def safe(r):return (r['passed'],-r['worst95'],r['user'],-r['cap'],r['config'],r['policy'])
def available(r):return r['valid']==1
def best(v,rank=speed):
    good=list(filter(available,v))
    return max(good,key=rank) if good else max(v,key=safe)
def subset(g,mode):
    if mode=='one_replica':return [r for r in g if r['replicas']==1]
    if mode=='two_cards':return [r for r in g if r['tp']>=4]
    if mode=='four_cards':return [r for r in g if r['tp']>=8]
    return g
def objectives(dev,q,tag):
    yield tag
    if tag==PRIMARY:
        yield 'e2e'
        if dev!='GPU':
            yield 'one_replica'
            yield 'two_cards'
            yield 'four_cards'
def readstage(m,label,part):
    return data(m.folder/'summary'/(label+'_'+part+'.csv'))

def refine(m,label,threads):
    trial=readstage(m,label,'train')
    ledger={(r['scenario'],r['device'],r['qps'],r['p']):r for r in data(m.folder/'profiles'/(label+'_coverage.csv'))}
    jobs=[]
    for k,g in by(trial,allocid).items():
        if not ledger[k]['eligible']:
            # Conservatively retain any empirically adequate witness.
            if not any(r['valid'] for r in g):continue
        good=[r for r in g if r['valid']]
        keep=[best(g),best(g,delay),max(g,key=safe)]
        keep.extend(sorted(good,key=speed,reverse=True)[:2])
        # Preserve a winner from each D group width so that the single-replica
        # and minimum-width controls can choose a new P/D split independently.
        if label=='grid':
            for vv in by(g,lambda r:r['tp']).values():keep.append(best(vv))
        jobs.extend(make(a)for a in keep)
    return process(m,label+'_tune',list(dict.fromkeys(jobs)),TUNE,threads)

def rank_splits(m,label,threads):
    tuned=readstage(m,label,'tune')
    jobs=[]
    for (tag,d,q,p),g in by(tuned,allocid).items():
        for objective in objectives(d,q,tag):
            v=subset(g,objective)
            if not v:continue
            pick=best(v,delay if objective=='e2e'else speed)
            # Do not spend long windows on combinations that could not serve
            # even a single 45 s seed. All earlier failures remain in the audit.
            if pick['passed'] or pick['worst95']<300:jobs.append(make(pick))
        # If the fastest plan is near the SLO, keep an independent alternative.
        if best(g)['worst95']>=145 and any(r['valid'] for r in g):
            jobs.append(make(max(g,key=safe)))
    return process(m,label+'_rank',list(dict.fromkeys(jobs)),RANK,threads)

def lock(m,label,threads):
    rank=readstage(m,label,'rank')
    choices=[];evidence=[]
    for (tag,d,q),v in sorted(by(rank,groupid).items()):
        for objective in objectives(d,q,tag):
            vv=subset(v,objective)
            if not vv:continue
            func=delay if objective=='e2e' else speed
            candidates=[best(g,func) for _,g in sorted(by(vv,lambda a:a['p']).items())]
            win=best(candidates,func)
            for r in candidates:evidence.append(dict(track=objective,winner=int(key(r)==key(win)),**r))
            if win['passed'] or win['worst95']<=250:
                choices.append(dict(track=objective,**win))
    write(m.folder/'selection'/(label+'_splits.csv'),evidence)
    write(m.folder/'selection'/(label+'_locked.csv'),choices)
    process(m,label+'_test',list(dict.fromkeys(make(t)for t in choices)),VERIFY,threads)

def optimize(m,label,threads):
    refine(m,label,threads)
    rank_splits(m,label,threads)
    lock(m,label,threads)

def selected(m,label):
    lookup={key(t):t for t in readstage(m,label,'test')}
    res={}
    for a in data(m.folder/'selection'/(label+'_locked.csv')):
        b=lookup[key(a)]
        check(b['n']==len(VERIFY.seeds),'blind count')
        k=a['track'],a['device'],a['qps']
        check(k not in res,'duplicate objective')
        res[k]=dict(track=a['track'],**b)
    return res

def longcheck(m,threads):
    # The allocation is optimized for every demand in advance. Never lock a
    # peak split across neighboring loads, nor change a winner using this pass.
    rows=selected(m,'grid')
    jobs=[]
    for dev in DEVICES:
        viable=[r for (obj,d,q),r in rows.items() if obj==PRIMARY and d==dev and r['valid']]
        peak=max(viable,key=lambda r:r['tps'])
        q=peak['qps']
        group=[r for (obj,d,v),r in rows.items()if obj==PRIMARY and d==dev and
            (v in (100,300,900)or (q-20<=v<=q+15))]
        jobs.extend(make(r)for r in group)
    return process(m,'grid_long',jobs,LONG,threads)

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('dest',type=Path)
    a.add_argument('--steps',default='prep,train,optimize,long')
    a.add_argument('--sets',default='grid,controls,risk')
    a.add_argument('--threads',type=int,default=8)
    args=a.parse_args()
    check(1<=args.threads<=128,'invalid parallelism')
    m=Model(args.dest.resolve())
    for phase in args.steps.split(','):
        if phase=='prep':
            m.export()
            dump(m.folder/'profiles/roundtrip.json',roundtrip())
        elif phase=='long':
            longcheck(m,min(6,args.threads))
        else:
            for label in args.sets.split(','):
                check(label in ('grid','controls','risk'),'unknown experiment family')
                {'train':screen,'tune':refine,'rank':rank_splits,'test':lock,'optimize':optimize}[phase](m,label,args.threads)

if __name__=='__main__':main()
