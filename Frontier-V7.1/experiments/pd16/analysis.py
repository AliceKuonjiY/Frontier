"""Pareto extraction in two maximizing dimensions. No fitting, convex hull, or extrapolation."""
from .study import *
from itertools import groupby
from math import sqrt
DEV=('GPU','DDR','HBM')
ALLFIELDS=('tps','user','tpot','ttft','ttft95','e2e','tpot95','e2e95','kvq95','ready95','kvqueue','service','post','pqueue','pwork','handoff','admit','firststep','decode','preblock','postblock','p_busy','kv_busy','d_busy','avg_batch','cap_rate','slo_rate','ratio','growth')
def batches(p,stages):
    groups=defaultdict(list)
    for name in stages:
        src=p/name/'runs.csv';meta=js(p/name/'stamp.json')
        check(sha(src)==meta['output'] and sha(ROOT/'frontier/engine/pd_replay.cpp')==meta['source'],'provenance '+name)
        items=data(src)
        check(len(items)==meta['runs'],'incomplete run')
        for r in items:
            check(r['window']==120 and r['model']==p.name,'mixed windows')
            check(r['p']+r['d']==16 and r['d']==r['replicas']*r['tp']/(1 if r['memory']=='GPU'else 2),'card counts')
            groups[r['config'],r['label'],r['qps']].append(r)
    for k,v in groups.items():
        v.sort(key=lambda r:r['seed'])
        check([r['seed'] for r in v]==sorted(CONFIRM.seeds+BLIND.seeds),('seeds',k))
    return groups
ALL_FLEX=('free','free_replicate','fine','fine_replicate')
def flex_groups(p, fixed):
    # The coarse screen and refinement are disjoint. No interpolation or virtual datapoints.
    tab=Tables(p.parents[1],p.name)
    extra=batches(p,ALL_FLEX)
    check(not set(extra).intersection(fixed),'duplicate grid')
    source={**fixed,**extra}
    expected={(c.key,x.label,q)for c in configs(tab)for _,x,q in grid(tab,c,BASE,LONG_RATES)}
    check(expected.issubset(source),'common workload coverage')
    # Retain insertion order for deterministic tie-breaking and reproducibility.
    return {k:v for k,v in source.items()if k in expected}

def ci(a):
    check(len(a)==10,'expected ten seeds')
    return 2.2621571628540993*stats.stdev(a)/math.sqrt(len(a))
def summarize(groups):
    rows=[]
    for (_,_,q),x in groups.items():
        a=x[0]
        r={k:a[k]for k in ('model','config','memory','label','p','d','tp','replicas','cap','qps','window')}
        r.update(n=len(x),stable=sum(y['stable']for y in x),first_pass=sum(y['ttft_ok'] for y in x),passed=sum(y['stable'] and y['ttft_ok']for y in x))
        r['valid']=int(r['passed']==len(x));r['worst_ttft95']=max(y['ttft95']for y in x)
        r['min_user']=min(y['user']for y in x)
        for k in ALLFIELDS:r[k]=avg(x,k)
        for k in ('user','tps','e2e'):r[k+'_ci']=ci([v[k]for v in x])
        rows.append(r)
    return rows
def pareto(rows):
    best=-1.;out=[]
    # Sort descending by total tokens/s, then by speed. Remove only dominated observations.
    for r in sorted(rows,key=lambda t:(-t['tps'],-t['user'],t['cap'],t['config'])):
        if r['user']>best:
            best=r['user'];out.append(r)
    return out[::-1]
def peak(rows):return max(rows,key=lambda t:(t['tps'],t['user'],-t['cap']))
def fastest(rows):return max(rows,key=lambda t:(t['user'],-t['e2e'],-t['cap']))
def compare(h,l,groups):
    def frompoint(r):return groups[r['config'],r['label'],r['qps']]
    x,y=frompoint(l),frompoint(h)
    check(all((a['seed'],a['trace_n'],a['qps'],a['arrivals'])==(b['seed'],b['trace_n'],b['qps'],b['arrivals'])for a,b in zip(x,y)),'paired arrivals')
    gaps=[100*(a['tps']/b['tps']-1) for a,b in zip(x,y)]
    speed=[100*(a['user']/b['user']-1)for a,b in zip(x,y)]
    saving=[100*(1-a['e2e']/b['e2e'])for a,b in zip(x,y)]
    maxgap=max(map(abs,gaps))
    ok=maxgap<=1.
    rec=dict(model=l['model'],memory=l['memory'],qps=l['qps'],h=h['config'],l=l['config'],paired=int(ok),
             worst_tps_gap_pct=maxgap,output_pct=stats.fmean(gaps),
             user_pct=stats.fmean(speed) if ok else '',user_ci=ci(speed)if ok else '',
             e2e_pct=stats.fmean(saving)if ok else '',e2e_ci=ci(saving)if ok else '')
    for s,t in [('h',h),('l',l)]:
        for k in ('tps','user','e2e','ttft','worst_ttft95','tpot','cap','avg_batch','kvqueue','preblock','postblock','decode'):
            rec[s+'_'+k]=t[k]
    return rec
def evaluate(path,name,rows,groups):
    pick=[r for r in rows if r['valid']]
    front=[];peaks=[];selected=[];pairs=[];caps=[]
    for mem in DEV:
        z=[r for r in pick if r['memory']==mem]
        check(len(z)>0,'missing '+mem)
        v=pareto(z)
        check(all(a['tps']<b['tps'] and a['user']>b['user']for a,b in zip(v,v[1:])),'front not monotone')
        front.extend(v);peaks.append(peak(z))
        for floor in (0,150,200,250,275,300,350,400,500,600):
            choices=[r for r in z if r['min_user']>=floor]
            w=peak(choices)if choices else {}
            caps.append(dict(memory=mem,at_least=floor,matched=int(bool(w)),**{k:w.get(k,'')for k in ('qps','tps','user','min_user','config','worst_ttft95','e2e')}))
        for q in sorted(set(t['qps'] for t in z)):selected.append(fastest([t for t in z if t['qps']==q]))
    ref={r['qps']:r for r in selected if r['memory']=='GPU'}
    for l in selected:
        if l['memory']!='GPU'and l['qps'] in ref:pairs.append(compare(ref[l['qps']],l,groups))
    for tag,rr in [('frontier',front),('peaks',peaks),('fastest',selected),('paired',pairs),('thresholds',caps)]:
        write(path/(name+'_'+tag+'.csv'),rr)
    print(name,len(pairs),'pairs, total usable',len(pick),'of',len(rows),'front',len(front))
    for r in peaks:print('  peak',r['config'],r['qps'],*[round(r[k],2)for k in ('tps','user','worst_ttft95')])
    if name=='fixed':
        for r in pairs:
            if r['qps'] in (100,140,160,250,300)and r['paired']:print(' ',r['memory'],r['qps'],*[round(r[k],2)for k in ('user_pct','user_ci','e2e_pct','worst_tps_gap_pct')])
        for r in caps:
            if r['at_least']==250:print('  >=250',r['memory'],r['qps'],r['tps'])
    return selected
def analyze(d,model):
    p=Path(d)/'results'/model
    out=p/'summary';out.mkdir(parents=True,exist_ok=True)
    fixed=batches(p,('long','replicate'))
    rr=summarize(fixed);write(out/'fixed_all.csv',rr)
    evaluate(out,'fixed',rr,fixed)
    evaluate(out,'b32',[r for r in rr if r['cap']==32],fixed)
    allowed=set(LONG_RATES)
    whole=flex_groups(p,fixed)
    e=summarize(whole);write(out/'free_all.csv',e)
    evaluate(out,'free',e,whole)
    sens=batches(p,('risk','risk_confirm'))
    sr=summarize(sens)
    write(out/'sensitivity.csv',sr)
    for_cfg={(r['config'],r['qps']):r for r in rr}
    delta=[]
    for r in sr:
        base=for_cfg.get((r['config'],r['qps']))
        if not base:continue
        a=dict(memory=r['memory'],label=r['label'],qps=r['qps'],cap=r['cap'],base_valid=base['passed'],test_valid=r['passed'])
        a.update(base_user=base['user'],test_user=r['user'],base_e2e=base['e2e'],test_e2e=r['e2e'])
        both=base['valid']and r['valid']
        a['pct_user_change']=100*(r['user']/base['user']-1) if both else ''
        a['pct_e2e_saved']=100*(1-r['e2e']/base['e2e'])if both else ''
        delta.append(a)
    write(out/'sensitivity_delta.csv',delta)
    intervals=[]
    for x in data(out/'fixed_paired.csv'):
        if x['paired']!=1:continue
        intervals.append(dict(memory=x['memory'],qps=x['qps'],gain=x['user_pct'],lower=x['user_pct']-x['user_ci'],upper=x['user_pct']+x['user_ci'],e2e=x['e2e_pct']))
    write(out/'intervals.csv',intervals)
    totals={name:js(p/name/'stamp.json')['runs']for name in ('scan','extended','sensitivity','long','replicate','free','free_replicate','fine','fine_replicate','risk','risk_confirm')}
    dump(out/'counts.json',dict(stages=totals,trials=sum(totals.values()),main_candidates=len(rr),main_valid=sum(r['valid'] for r in rr),frontier=len(read(out/'fixed_frontier.csv')),free_candidates=len(e),free_valid=sum(r['valid']for r in e),free_frontier=len(read(out/'free_frontier.csv')),search_loads=sorted(allowed)))
if __name__=='__main__':analyze(Path(sys.argv[1]),sys.argv[2])

