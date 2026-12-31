"""Freeze comparison points, then confirm on a third, disjoint set of clocks."""
from pathlib import Path
import argparse
from statistics import median
from replay import (SEEDS,VALIDATION_SEEDS,Q3_CASE,Q25_CASE,RATES,online,table,group_points,run_fast,
                    DENSE,read_runs,aggregate_subset,fkey_point,write_csv,write_json,diagnose,screening,label_layout)
from robustness import winner,dense_data

SEEDS_300=(2003,2011,2017,2027,2039,2053,2063,2081,2089,2099)
WINDOW_300=(20,300,5)
MODEL_MAP={'Q3':Q3_CASE,'Q25':Q25_CASE}
GROUPS=('h200','hpp2')
def metric_filter(pts,runs,strict=True,ttft=0,speed=0):
    ok={fkey_point(r) for r in pts if r['eligible'] and (not strict or r['passed_seeds']==r['total_seeds'])}
    if ttft or speed:
        ok-={fkey_point(r) for r in runs if (ttft and r['ttft_p95_ms']>ttft) or r['tps_user']<speed}
    return [r for r in pts if fkey_point(r) in ok]

def plan(out):
    result=[]
    stage=table(out/'validation/by_layout.csv')
    for tag,c in MODEL_MAP.items():
        rs,ps=dense_data(out,c)
        for g in GROUPS:
            stable=[r for r in stage if r['view']=='all' and r['group']==g and r['model']==tag and r['passed_seeds']=='5' and r['eligible']=='True']
            z=max(stable,key=lambda r:float(r['tps']))
            conf=tuple([z['group']]+[int(z[v]) for v in ('p','a','f','qps')])
            pick={
                'original29':winner([p for p in ps if p['qps'] in RATES],g),
                'dense96':winner(ps,g),
                'five_of_five_120s':next(r for r in ps if fkey_point(r)==conf),
                'one_step_below':next(r for r in ps if fkey_point(r)==conf[:4]+(conf[4]-5,)),
                'ttft200':winner(metric_filter(ps,rs,ttft=200),g),
                'ttft75':winner(metric_filter(ps,rs,ttft=75),g),
                'speed250':winner(metric_filter(ps,rs,speed=250),g),
            }
            for method,r in pick.items():
                result.append(dict(selection=method,model=tag,**{k:r[k] for k in online.KEY[:-1]},
                   user_floor=250 if method=='speed250' else 0,
                   ttft95_limit={'ttft200':200,'ttft75':75}.get(method,0)))
    return result

def confirm(out,work,workers):
    d=out/'confirmation'
    d.mkdir(exist_ok=True)
    assert not set(SEEDS_300)&(set(SEEDS)|set(VALIDATION_SEEDS))
    plans=plan(out)
    write_json(d/'locked.json',dict(seeds=SEEDS_300,window=WINDOW_300,plans=plans))
    todo=list(dict.fromkeys((MODEL_MAP[r['model']],fkey_point(r)[:4],r['qps'],s) for r in plans for s in SEEDS_300))
    raw=run_fast(work,'confirmation',todo,workers,WINDOW_300)
    selected=[]
    for tag,c in MODEL_MAP.items():
        rs=raw[c]
        points=aggregate_subset(c,rs,SEEDS_300)
        write_csv(d/(tag+'_runs.csv'),rs)
        write_csv(d/(tag+'_screening.csv'),diagnose(points,rs))
        for rec in plans:
            if rec['model']!=tag:
                continue
            p=next(z for z in points if fkey_point(z)==fkey_point(rec))
            reps=[r for r in rs if fkey_point(r)==fkey_point(rec)]
            n=sum(online.passes(j) and (not rec['ttft95_limit'] or j['ttft_p95_ms']<=rec['ttft95_limit'])
                         and j['tps_user']>=rec['user_floor'] for j in reps)
            selected.append({**rec,**p,'pass_with_constraint':n,'worst_ttft95':max(j['ttft_p95_ms'] for j in reps),
                             'max_growth_ratio':max(j['growth_ratio'] for j in reps)})
    write_csv(d/'points.csv',selected)
    summary=[]
    for method in dict.fromkeys(r['selection'] for r in plans):
        for tag in MODEL_MAP:
            h,l=(next(r for r in selected if r['selection']==method and r['model']==tag and r['group']==g) for g in GROUPS)
            valid=min(h['pass_with_constraint'],l['pass_with_constraint'])>=8
            summary.append(dict(selection=method,model=tag,H_qps=h['qps'],L_qps=l['qps'],
                         H_split=label_layout(h),L_split=label_layout(l),H_tps=h['tps'],L_tps=l['tps'],
                         H_user=h['tps_user'],L_user=l['tps_user'],H_ttft95=h['ttft_p95_ms'],L_ttft95=l['ttft_p95_ms'],
                         H_pass=h['pass_with_constraint'],L_pass=l['pass_with_constraint'],seeds=10,confirmed=valid,
                         ratio_pct=100*l['tps']/h['tps'] if valid else '',gain_pct=100*(l['tps']/h['tps']-1) if valid else ''))
            print(method,tag,h['qps'],l['qps'],h['pass_with_constraint'],l['pass_with_constraint'],summary[-1]['ratio_pct'],flush=True)
    write_csv(d/'comparison.csv',summary)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--workers',type=int,default=8)
    a=p.parse_args()
    if not __debug__:
        raise RuntimeError('Run without -O')
    confirm(a.out,a.work,a.workers)
