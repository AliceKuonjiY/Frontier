"""Re-optimize under explicit alternatives so a slow kernel isn't tested only
on a too-small frozen batch. No simulation in this module exceeds 16 cards."""
from .design import *
from .robust import ALT
from functools import lru_cache

def options(m):
    # Common overlap assumptions and equal strategy sets, plus dedicated
    # unmeasured HPP2 penalties. Decision criteria do not use ALT samples.
    choices=list(cases(caps=(16,32,64,128),policies=[Policy(balance=a)for a in ('round','least')]))
    for c,u in choices:
        for tag in ('standard','plus20','guard','serial'):
            v=u
            if tag=='plus20' and c.device!='GPU':
                v=replace(u,penalty_us=20.)
            if tag=='guard':
                v=replace(u,overlap='half',dma=2.)
                if c.device!='GPU':v=replace(v,bw=.5,proxy='p95',penalty_us=20.)
            if tag=='serial':v=replace(v,overlap='serial')
            lim=bounds(m,c,v)['upper']
            # Uniform grid for capacity plus 5 QPS confirmation near the
            # standard 8+8 endpoint and smaller previously supported groups.
            if tag=='standard':
                qs=set([100,300,500,700,900,1100,1300,1400,1500,1550,1600,1700,1750,1775,1780,1785,1790,1800])
                if c.p==8:qs.update(range(1350,1451,5) if c.device!='DDR' else range(800,931,5))
                if c.device=='DDR' and c.tp>=4:qs.update(range(430,821,10))
                if c.device=='HBM' and c.tp>=8:qs.update(range(1050,1281,10))
                if c.device=='DDR':qs.update([1000,1050,1055,1060])
                if c.device=='GPU':qs.update([1565,1570,1575,1580,1585,1590,1600])
            else:
                if tag=='plus20' and c.device=='GPU':continue
                qs=set([100,160,300,500,700,900,1100,1300,1400,1500,1550,1575,1600,1700,1750,1780])
                if c.device=='DDR':qs.update([400,600,800,950,1000,1050])
            for q in sorted(qs):
                if q<=lim*1.025:yield c,v,q,tag

def check_plans(m,threads):
    jobs=list(options(m))
    lookup={(c.key,u.key,q,tag):(c,u,q,tag)for c,u,q,tag in jobs}
    trial=report(m,'scenario_screen',run(m,'scenario_screen',jobs,SEARCH,threads))
    def select(rs,n=1):
        pools=defaultdict(list)
        for r in rs:
            if not r['valid']:continue
            k=(r['device'],r['qps'])
            if r['tag']=='standard':
                if r['p']==8:pools['balanced_budget',*k].append(r)
                if r['device']=='GPU' or r['tp']>=4:pools['min_two_cards',*k].append(r)
                if r['device']=='GPU' or r['tp']>=8:pools['min_four_cards',*k].append(r)
                if r['device']=='GPU':pools['plus20',*k].append(r)
                pools['standard',*k].append(r)
            else:pools[r['tag'],*k].append(r)
        return [dict(scenario=k[0],**a)for k,v in sorted(pools.items()) for a in sorted(v,key=speed,reverse=True)[:n]]
    def to_jobs(rows):
        return list(dict.fromkeys(lookup[x['config'],x['policy'],x['qps'],x['tag']]for x in rows))
    short=select(trial,3)
    tr=report(m,'scenario_tune',run(m,'scenario_tune',to_jobs(short),CHECK,threads))
    frozen=select(tr)
    write(m.folder/'selection'/'scenarios.csv',frozen)
    report(m,'scenarios',run(m,'scenarios',to_jobs(frozen),ALT,threads))

if __name__=='__main__':check_plans(Model(Path(sys.argv[1])),int(sys.argv[2]))
