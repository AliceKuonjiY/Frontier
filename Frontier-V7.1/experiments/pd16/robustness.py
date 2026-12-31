"""Separate post-study tests. Frozen calibration, speed-only selection on first five seeds,
then a blind check and counterfactual missing kernel-time budget. No chart depends on these runs.
"""
from .analysis import *

class StressTables(Tables):
    @lru_cache(None)
    def kv(self,c,x):
        r=super().kv(c,x).copy()
        if x.variant not in ('regular_max','all_mean','line_only'):return r
        if x.variant=='line_only':
            value=r['receiver_floor_ms']
        else:
            check(c.memory!='GPU' and c.tp==16,'proxy receiver')
            n=512 if self.model=='4B' else 128
            z=[s for s in data(self.inp/'proxy_samples.csv') if s['route']=='Direct' and s['tp']==16 and s['tokens']==n]
            check(len(z)==20,'direct proxy traces')
            # repeat=0 for 128 tokens includes the single 374 ms spike. Preserve it
            # for the all-sample mean stress and report it separately in the table.
            val=stats.fmean(s['ms']for s in z)if x.variant=='all_mean'else max(s['ms']for s in z if s['repeat']>0)
            value=val+r['input_ms']-self.proxies['Direct',n]
        result=max(value,r['receiver_floor_ms'])
        r.update(key=x.variant,input_ms=value,service_ms=result,block_ms=result*x.block)
        return r
    def curve(self,c,x):
        base,h=super().curve(c,x)
        if x.variant.startswith('extra_us_'):
            add=float(x.variant.split('_')[-1])*self.m.layers/1000.
            return [0]+[b+add for b in base[1:]],h
        return base,h

def plan(tab):
    choices=[]
    for m,t in CARDS:
        c=LayoutPD(8,t,m,128)
        # A/X service on both sides is a counterfactual, not an archived PD-only HPP2 observation.
        opts=[Param('old_uniform',variant='oldservice',sender='serial',dispatch='reserve'),Param('line_only',variant='line_only')]
        if m!='GPU':
            opts.extend([Param(k,variant=k)for k in ('regular_max','all_mean')])
            opts.extend([Param(k,variant=k)for k in ['extra_us_'+str(i)for i in (2,5,10,15,20,25,30,40,50,60,75)]])
        for x in opts:
            for q in ([100,160] if m=='DDR'else [100,160,300]):
                choices.append((c,x,q))
    return choices

def blind(rows,name):
    # Select once on the confirmation pool and freeze a complete config before looking at the second set.
    choice={}
    for k,group in rows.items():
        a,b=group[:5],group[5:]
        if not all(r['stable']and r['ttft_ok']for r in a):continue
        key=a[0]['memory'],a[0]['qps']
        rank=avg(a,'user'),-avg(a,'e2e'),-a[0]['cap']
        if key not in choice or choice[key][0]<rank:choice[key]=(rank,b)
    out=[]
    for (mem,q),(_,l) in sorted(choice.items()):
        if mem=='GPU'or ('GPU',q)not in choice:continue
        h=choice['GPU',q][1]
        check(all((x['seed'],x['arrivals'])==(y['seed'],y['arrivals'])and x['seed'] in BLIND.seeds for x,y in zip(h,l)),'blind pairing')
        gaps=[abs(x['tps']/y['tps']-1)*100 for x,y in zip(l,h)]
        ok=all(r['ttft_ok'] and r['stable']for r in h+l)and max(gaps)<=1
        change=[100*(x['user']/y['user']-1)for x,y in zip(l,h)]
        out.append(dict(mode=name,memory=mem,qps=q,h=h[0]['config'],l=l[0]['config'],n=len(l),ok=int(ok),
            max_gap=max(gaps),user_pct=stats.fmean(change)if ok else '',
            user_ci=2.7764451051977987*stats.stdev(change)/sqrt(5)if ok else '',
            e2e_pct=stats.fmean(100*(1-x['e2e']/y['e2e'])for x,y in zip(l,h)) if ok else ''))
    return out

def assess(d,model):
    p=Path(d)/'results'/model
    out=p/'summary'
    main=batches(p,('long','replicate'));control=batches(p,('stress','stress_confirm'))
    whole=flex_groups(p,main)
    write(out/'independent_check.csv',blind(main,'fixed')+blind(whole,'free'))
    data_all={**main,**control};z=summarize(control)
    for r in summarize({k:v for k,v in main.items()if v[0]['qps'] in (100,160,300)and v[0]['cap']==128}):
        z.append(r)
    write(out/'stress.csv',z)
    cmp=[]
    for r in z:
        if r['memory']=='GPU':continue
        # Kernel and proxy stress leave the reference unchanged. Line-only and historical uniform
        # service have controls with identical assumptions on both sides.
        label=r['label'] if r['label'] in ('old_uniform','line_only') else 'base'
        h=next(v for v in z if v['memory']=='GPU' and v['label']==label and v['qps']==r['qps'])
        passed=bool(h['valid'] and r['valid'])
        pair=compare(h,r,data_all) if passed else {}
        cmp.append(dict(model=model,memory=r['memory'],scenario=r['label'],qps=r['qps'],cap=r['cap'],
            h_pass=h['passed'],l_pass=r['passed'],service=r['service'],ttft95_worst=r['worst_ttft95'],
            gap=pair.get('worst_tps_gap_pct',''),user_pct=pair.get('user_pct',''),e2e_pct=pair.get('e2e_pct','')))
    write(out/'stress_paired.csv',cmp)
    statsfile=out/'counts.json';totals=js(statsfile)
    for k in ('stress','stress_confirm'):totals['stages'][k]=js(p/k/'stamp.json')['runs']
    totals['trials']=sum(totals['stages'].values())
    dump(statsfile,totals)
    print('independent checks and stress',model,len(cmp),flush=True)

def run(d,model,threads=8):
    tab=StressTables(d,model);v=plan(tab)
    execute(tab,'stress',v,CONFIRM,threads)
    execute(tab,'stress_confirm',v,BLIND,threads)
    assess(d,model)
if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2],int(os.environ.get('PD_THREADS','10')))

