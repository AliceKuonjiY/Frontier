"""Candidate grid, deterministic screening and held-out evaluations."""
from .run import *
from .audit_inputs import check_frozen

# The allocator uses *only* search + tuning seeds. Do not choose using blind results.
RATES=tuple([25,50,75,100,120,140,160,180,200,225,250,275,300]+list(range(350,2601,50)))
REP=(50,100,160,300,500,700,900,1100,1300,1400,1500)
CAPS=(8,16,32,64,128)
FIELDS=('tps','user','tpot','ttft','ttft95','e2e','e2e95','tpot95','slo_rate','kvqueue','service','pqueue',
 'admit','decode','preblock','mem_stall','postblock','p_busy','kv_busy','d_busy','fabric_busy',
 'avg_batch','cap_rate','pack','unpack','tx_time','ratio','growth')
ID=('device','config','policy','p','d','tp','replicas','cap','qps','tag')
def key(r):
    return r['device'],r['config'],r['policy'],r['qps'],r['tag']

def make(r):
    w,o,b=r['policy'].split('_')
    return Layout(r['p'],r['tp'],r['device'],r['cap']),Policy(w,o,b),r['qps'],r['tag']

def groups(rows):
    d=defaultdict(list)
    for r in rows:d[key(r)].append(r)
    return d

def summarize(rows):
    result=[]
    for k,v in groups(rows).items():
        check(len({a['seed'] for a in v})==len(v),'duplicate replay')
        a={s:v[0][s] for s in ID}
        a.update(n=len(v),passed=sum(r['ok'] for r in v),valid=int(all(r['ok']for r in v)),
            stable=sum(r['stable'] for r in v),sram_or_mem=sum(r['memory_ok']for r in v),
            worst95=max(r['ttft95']for r in v),min_user=min(r['user']for r in v))
        a.update({s:statistics.fmean(r[s]for r in v)for s in FIELDS})
        result.append(a)
    return result

def report(m,name,rows):
    summary=summarize(rows)
    write(m.folder/'summary'/(name+'.csv'),summary)
    return summary

def okay(m,c,u,q):
    return q<=bounds(m,c,u)['upper']*1.025

def screening(m,threads):
    configs=list(cases(caps=CAPS))
    feasible=[];caps=[]
    for c,u in configs:
        bound=bounds(m,c,u)
        caps.append(dict(config=c.key,policy=u.key,p=c.p,d=c.total-c.p,tp=c.tp,group=c.group,replicas=c.nd,
             device=c.device,cap=c.cap,**bound))
        # Retain just above fluid bound; hard bounds are not used as throughput predictions.
        feasible.extend((c,u,q,'optimized') for q in RATES if q<=bound['upper']*1.025)
    write(m.folder/'profiles'/'capacity_bounds.csv',caps)
    print('screen',len(configs),'profiles',len(feasible),'loads',flush=True)
    rows=run(m,'screen',feasible,SEARCH,threads)
    return report(m,'screen',rows)

def speed(r):
    return (r['user'],-r['e2e'],-r['cap'],r['config'],r['policy'])

def shortlist(summary,depth=3):
    pools=defaultdict(list)
    for r in summary:
        if not r['valid']:continue
        pools[r['device'],r['qps']].append(r)
    pick=[]
    for (d,q),vs in sorted(pools.items()):
        vs.sort(key=speed,reverse=True)
        # Retain candidates in each layout; always evaluate a packed version.
        for mode in ('scatter','packed'):
            items=[a for a in vs if a['policy'].startswith(mode+'_')]
            pick.extend(items[:depth])
            # Protect candidates with a short queue close to capacity.
            if items:pick.append(min(items,key=lambda r:r['worst95']))
        if q in REP:
            for t in sorted({a['tp']for a in vs}):
                pick.append(next(v for v in vs if v['tp']==t))
    return list(dict.fromkeys(make(x)for x in pick))

def tuning(m,threads):
    su=data(m.folder/'summary'/'screen.csv')
    jobs=shortlist(su)
    return report(m,'tune',run(m,'tune',jobs,CHECK,threads))

def preselect(su):
    pools=defaultdict(list)
    for x in su:
        if x['valid']:pools[x['device'],x['qps']].append(x)
    result=[]
    for (d,q),vs in sorted(pools.items()):
        for label in ('best','packed'):
            v=[x for x in vs if label=='best' or x['policy'].startswith('packed_')]
            if v:result.append(dict(track=label,**max(v,key=speed)))
    return result

def main_run(m,threads):
    su=data(m.folder/'summary'/'tune.csv')
    frozen=preselect(su)
    write(m.folder/'selection'/'frozen.csv',frozen)
    jobs=list(dict.fromkeys(make(x)for x in frozen))
    return report(m,'main',run(m,'main',jobs,FULL,threads))

def ablation(m,threads):
    pts=[]
    # Fixed common B128, same number of P and D cards. The first four
    # variants form a 2x2 controlled experiment for each architecture.
    for dev in DEVICES:
        for tp in ((2,) if dev=='GPU' else (16,8,4,2)):
            c=Layout(8,tp,dev,128)
            for w,ov in itertools.product(('scatter','packed'),('serial','async')):
                u=Policy(w,ov,'round')
                for q in (50,100,160,200,300,400,500,600,700,900,1100,1300,1400,1450):
                    if q<=1.1*bounds(m,c,u)['upper'] or q in (100,300):
                        pts.append((c,u,q,'ablation'))
    return report(m,'ablation',run(m,'ablation',pts,FULL,threads))

def main():
    m=Model(Path(sys.argv[1]))
    modes=sys.argv[2].split(',')
    threads=int(sys.argv[3]) if len(sys.argv)>3 else 10
    for task in modes:
        {'smoke':smoke,'screen':screening,'tune':tuning,'main':main_run,'ablation':ablation}[task](m,threads)
if __name__=='__main__':main()
