"""Resolution, independent long trajectories, and sensitivity experiments."""
import argparse
from dataclasses import replace
from pathlib import Path
from statistics import median
from projection import (Q3_CASE,Q25_CASE,SEEDS,VALIDATION_SEEDS,LAYOUTS,LONG,
                        limits,profile,write_json,write_csv,export_profiles,online,SHORT)
from replay import (DENSE,run_fast,read_runs,fkey_point,group_points,aggregate_subset,
                    label_layout,screening,diagnose,export_view,fkey)

VARIANTS=[
    ('kv_residual','KV 线时加历史固定开销',dict(kv='fixed_plus_wire')),
    ('kv_wire','KV 仅计线时',dict(kv='wire')),
    ('attn_kv','Attention 以每秩 KV 头数匹配',dict(attn_probe='kv')),
    ('prefill_090','Prefill 设备时间 −10%',dict(p_scale=.9)),
    ('prefill_110','Prefill 设备时间 +10%',dict(p_scale=1.1)),
    ('attn_090','解码 A 时间 −10%',dict(a_scale=.9)),
    ('attn_110','解码 A 时间 +10%',dict(a_scale=1.1)),
    ('ffn_090','H200 解码 FFN 时间 −10%',dict(f_scale=.9)),
    ('ffn_110','H200 解码 FFN 时间 +10%',dict(f_scale=1.1)),
    ('sol2','两模型 HPP2 设备时间翻倍',dict(sol_scale=2.)),
    ('pessimistic','Prefill +10% 且 H200 FFN −10%',dict(p_scale=1.1,f_scale=.9)),
    ('optimistic','Prefill −10% 且 H200 FFN +10%',dict(p_scale=.9,f_scale=1.1)),
]
# Q3 is calibrated. Alter its timing only if changing an assumption shared by both models.
def variants():
    yield Q3_CASE
    yield Q25_CASE
    for label,txt,kwargs in VARIANTS:
        if label in ('kv_wire','sol2'):
            yield replace(Q3_CASE,name='Q3_'+label,**kwargs)
        yield replace(Q25_CASE,name='Q25_'+label,**kwargs)

def winner(pts,g):
    return online.peak([r for r in pts if r['group']==g and r['eligible']])

def caps(pts):
    h,l=[winner(pts,g) for g in online.GROUPS]
    return dict(H_qps=h['qps'],L_qps=l['qps'],H_layout=label_layout(h),L_layout=label_layout(l),
                H_tps=h['tps'],L_tps=l['tps'],H_user=h['tps_user'],L_user=l['tps_user'],
                H_ttft95=h['ttft_p95_ms'],L_ttft95=l['ttft_p95_ms'],H_pass=h['passed_seeds'],
                L_pass=l['passed_seeds'],ratio_pct=100*l['tps']/h['tps'],gain_pct=100*(l['tps']/h['tps']-1))

def dense_data(out,case):
    runs=read_runs(out/(case.name+'_dense')/'runs.csv')
    return list(runs.values()),group_points(case,runs.values(),DENSE,SEEDS)

def fixed_rows(points,view):
    if view=='all':
        return points
    if view=='F8':
        return [r for r in points if r['f']==8]
    return [r for r in points if label_layout(r)==view]

def lock_specs(out):
    """Lock 5-QPS peaks before opening the second set of seeds. Include lower neighbors."""
    locked=[]
    for case in (Q3_CASE,Q25_CASE):
        _,points=dense_data(out,case)
        for view in ('all','F8','P4/A4/F8'):
            selected=fixed_rows(points,view)
            for g in online.GROUPS:
                r=winner(selected,g)
                for lower in (0,5,10,15,20):
                    locked.append(dict(model=case.name,view=view,group=g,p=r['p'],a=r['a'],f=r['f'],
                        qps=r['qps']-lower,offset=-lower,chosen_qps=r['qps'],discovery_tps=r['tps'],
                        seeds=list(VALIDATION_SEEDS),window=list(LONG)))
    return locked

def validate_long(out,work,workers):
    folder=out/'validation'
    folder.mkdir(exist_ok=True)
    assert set(VALIDATION_SEEDS).isdisjoint(SEEDS)
    plans=lock_specs(out)
    write_json(folder/'locked.json',plans)
    lookup={'Q3':Q3_CASE,'Q25':Q25_CASE}
    tasks=list(dict.fromkeys((lookup[r['model']],fkey_point(r)[:4],r['qps'],s)
                             for r in plans for s in VALIDATION_SEEDS))
    runs=run_fast(work,'long',tasks,workers,LONG)
    pts=[]
    for c in lookup.values():
        write_csv(folder/(c.name+'_runs.csv'),runs[c])
        selected=aggregate_subset(c,runs[c],VALIDATION_SEEDS)
        write_csv(folder/(c.name+'_points.csv'),selected)
        write_csv(folder/(c.name+'_screening.csv'),diagnose(selected,runs[c]))
        for r in plans:
            if r['model']!=c.name:
                continue
            obs=next(x for x in selected if fkey_point(x)==fkey_point(r))
            pts.append(dict(model=c.name,view=r['view'],offset=r['offset'],chosen_qps=r['chosen_qps'],**obs))
    write_csv(folder/'by_layout.csv',pts)
    for r in pts:
        if r['view']=='all' and r['offset'] in (0,-5,-10):
            print('long',r['model'],r['group'],r['qps'],round(r['tps'],2),r['passed_seeds'],round(r['ttft_p95_ms'],1),flush=True)

def refine(out,work,workers):
    """1-QPS scan around each winning region. Lower-QPS rows retained from common 5-QPS scan."""
    dest=out/'edge'
    dest.mkdir(exist_ok=True)
    summaries=[]
    for c in (Q3_CASE,Q25_CASE):
        runs,ds=dense_data(out,c)
        choices={}
        for view in ('all','F8','P4/A4/F8'):
            p=fixed_rows(ds,view)
            for g in online.GROUPS:
                low=winner(p,g)['qps']-10
                for layout in set(fkey_point(r)[:4] for r in p if r['group']==g):
                    choices[layout]=min(low,choices.get(layout,low))
        # Retain the first QPS above the bound, so the last outcome is explicit.
        jobs=[(c,l,q,s) for l in LAYOUTS if l in choices
              for q in range(choices[l],int(limits(c,l)['upper_bound_qps'])+2) if q not in DENSE for s in SEEDS]
        edges=run_fast(work,'edge_'+c.name,jobs,workers)[c]
        dirs=dest/c.name
        dirs.mkdir(exist_ok=True)
        write_csv(dirs/'additional_runs.csv',edges)
        write_json(dirs/'plan.json',[dict(layout=l,from_qps=choices[l],until_qps=int(limits(c,l)['upper_bound_qps'])+1)
                                for l in LAYOUTS if l in choices and choices[l]<=int(limits(c,l)['upper_bound_qps'])+1])
        more=aggregate_subset(c,edges,SEEDS)
        write_csv(dirs/'additional_points.csv',more)
        write_csv(dirs/'screening.csv',diagnose(more,edges))
        for view in ('all','F8','P4/A4/F8'):
            vals=caps(fixed_rows(ds+more,view))
            print('1QPS',c.name,view,vals,flush=True)
            summaries.append(dict(model=c.name,view=view,**vals))
    write_csv(dest/'peaks.csv',summaries)

def sensitivity(out,work,workers):
    """Exhaustive 5-QPS rescans through each admissible analytic bound.
    Points higher than their bound fail by definition, with no replay needed.
    """
    dest=out/'sensitivity'
    dest.mkdir(exist_ok=True)
    results={}
    all_variants=list(variants())
    name_map={z.name:z for z in all_variants}
    for c in all_variants:
        if c in (Q3_CASE,Q25_CASE):
            _,points=dense_data(out,c)
        else:
            folder=dest/c.name
            folder.mkdir(exist_ok=True)
            export_profiles(folder/'profiles',c)
            grid_stop=max(500,5*(1+int(max(limits(c,l)['upper_bound_qps'] for l in LAYOUTS)//5)))
            jobs=[(c,l,q,s) for l in LAYOUTS for q in range(25,grid_stop+1,5)
                  if q<=limits(c,l)['upper_bound_qps'] for s in SEEDS]
            runs=run_fast(work,'sens_'+c.name,jobs,workers)[c]
            points=aggregate_subset(c,runs,SEEDS)
            assert len(points)*len(SEEDS)==len(runs)
            write_csv(folder/'runs.csv',runs)
            write_csv(folder/'points.csv',points)
            write_json(folder/'parameters.json',dict(start=25,step=5,until=grid_stop,omit_only='qps > upper_bound_qps',
                     layout_count=len(LAYOUTS),seeds=SEEDS,window=SHORT,simulated_trials=len(jobs)))
        stats=caps(points)
        results[c.name]=stats
        print(c.name,stats['H_qps'],stats['L_qps'],round(stats['ratio_pct'],2),flush=True)
    rows=[]
    for label,desc,kwargs in [('base','原服务下限，按 Q 头估算',{})]+VARIANTS:
        n=('Q25_'+label) if label!='base' else 'Q25'
        v='Q3_'+label if 'Q3_'+label in results else 'Q3'
        r=results[n]
        base=results[v]
        rows.append(dict(case=label,description=desc,ref_case=v,ref_H_tps=base['H_tps'],ref_L_tps=base['L_tps'],
                         ref_ratio_pct=base['ratio_pct'],**r,change_pp=r['ratio_pct']-base['ratio_pct'],
                         Q25_kv_ms=profile(name_map[n])['kv']))
    write_csv(dest/'comparison.csv',rows)

def main():
    if not __debug__:
        raise RuntimeError('Run without -O')
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--workers',type=int,default=8)
    p.add_argument('--stage',choices=['validate','edge','sensitivity','all'],default='all')
    a=p.parse_args()
    for stage,fn in [('validate',validate_long),('edge',refine),('sensitivity',sensitivity)]:
        if a.stage in (stage,'all'):
            fn(a.out,a.work,a.workers)

if __name__=='__main__':
    main()
