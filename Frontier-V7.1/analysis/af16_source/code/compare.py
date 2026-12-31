"""Post-process observed points only. No interpolation between Poisson loads."""
import argparse
from pathlib import Path
from statistics import median
from collections import defaultdict
from projection import (Q3_CASE,Q25_CASE,SEEDS,RATES,online,table,write_csv,write_json)
from replay import (DENSE,read_runs,fkey_point,group_points,diagnose,label_layout,screening)
from robustness import (caps,fixed_rows,winner)
from confirm import metric_filter,SEEDS_300

MODELS=(Q3_CASE,Q25_CASE)
GROUPS=('h200','hpp2')
VIEWS=('all','F8','P4/A4/F8','P2/A6/F8')
def cast(k,x):
    if x in ('True','False'):
        return x=='True'
    if k=='group' or k=='trace_sha256':
        return x
    if not x:
        return None
    try:
        return int(x)
    except ValueError:
        try:
            return float(x)
        except ValueError:
            return x

def read_pts(path):
    return [{k:cast(k,v) for k,v in r.items()} for r in table(path)]

def dataset(out,case,kind,*,draft=False):
    folder=out/f'{case.name}_{kind}'
    if draft and kind=='original' and not (folder/'points.csv').is_file():
        dense=read_pts(out/f'{case.name}_dense/points.csv')
        pts=[r for r in dense if r['qps'] in RATES]
        return online.scored_views(pts)['']
    return read_pts(folder/'points.csv')

def thresholds(points,minimum):
    r=[z for z in points if z['eligible'] and z['tps_user']>=minimum]
    win=[winner(r,g) if any(v['group']==g for v in r) else {} for g in GROUPS]
    h,l=win
    result={'min_user':minimum,'H_tps':h.get('tps'),'L_tps':l.get('tps'),
            'gain_pct':100*(l['tps']/h['tps']-1) if l and h else None}
    for name,pt in zip(('H','L'),win):
        for k in ('qps','tps_user','ttft_ms','ttft_p95_ms','tpot_ms','c_mean','passed_seeds'):
            result[name+'_'+k]=pt.get(k)
        result[name+'_layout']=label_layout(pt) if pt else None
    return result

def qps_view(points):
    for q in sorted({z['qps'] for z in points}):
        data={'qps':q}
        for g,name in zip(GROUPS,['H','L']):
            pool=[z for z in points if z['qps']==q and z['group']==g and z['eligible']]
            best=max(pool,key=lambda z:(z['tps_user'],-z['ttft_p95_ms'],z['tps'])) if pool else {}
            for k in ('tps','tps_user','ttft_ms','ttft_p95_ms','e2e_ms','passed_seeds'):
                data[name+'_'+k]=best.get(k)
            data[name+'_layout']=label_layout(best) if best else None
        both=data['H_tps'] and data['L_tps']
        data['speed_gain_pct']=100*(data['L_tps_user']/data['H_tps_user']-1) if both else None
        data['tps_diff_pct']=100*(data['L_tps']/data['H_tps']-1) if both else None
        yield data

def compare_locked(out):
    # Use common random numbers across the four fixed layouts. No per-seed re-selection.
    records=[]
    for window,seeds in ((30,SEEDS),(300,SEEDS_300)):
        lookup={}
        for c in MODELS:
            folder=out/(c.name+'_original')
            peaks=read_pts(folder/'peaks.csv')
            trials=read_runs(folder/'runs.csv' if window==30 else out/'confirmation'/(c.name+'_runs.csv'))
            lookup[c.name]=[(fkey_point(p),trials) for p in peaks]
        for s in seeds:
            r=dict(window_s=window,seed=s)
            for tag,pr in lookup.items():
                h,l=[rs[(*k,s)] for k,rs in pr]
                assert h['group']=='h200' and l['group']=='hpp2'
                r[tag+'_H_tps']=h['tps']
                r[tag+'_L_tps']=l['tps']
                r[tag+'_ratio_pct']=l['tps']/h['tps']*100
                r[tag+'_both_pass']=online.passes(h) and online.passes(l)
            r['change_pp']=r['Q25_ratio_pct']-r['Q3_ratio_pct']
            records.append(r)
    write_csv(out/'comparison/locked_seedwise.csv',records)

def sensitivity_original(out):
    # Re-use 5-QPS runs. Only original load levels are allowed to win in this table.
    folder=out/'sensitivity'
    summary=[]
    scenarios={}
    def measure(name):
        if name not in scenarios:
            f=out/(name+'_original') if name in ('Q3','Q25') else folder/name
            scenarios[name]=caps([p for p in read_pts(f/'points.csv') if p['qps'] in RATES])
        return scenarios[name]
    for r in read_pts(folder/'comparison.csv'):
        tag='Q25' if r['case']=='base' else 'Q25_'+r['case']
        comp=measure(tag)
        base=measure(r['ref_case'])
        summary.append(dict(case=r['case'],description=r['description'],ref_case=r['ref_case'],
                    ref_H_tps=base['H_tps'],ref_L_tps=base['L_tps'],ref_ratio_pct=base['ratio_pct'],
                    **comp,change_pp=comp['ratio_pct']-base['ratio_pct'],Q25_kv_ms=r['Q25_kv_ms']))
    write_csv(folder/'original29.csv',summary)

def summarize(out):
    folder=out/'comparison'
    folder.mkdir(exist_ok=True)
    peak_rows=[]; speed=[]; sla=[]; loads=[]; mechanism=[]
    for grid in ('original','dense'):
        for c in MODELS:
            tag=c.name
            p=dataset(out,c,grid)
            rs=list(read_runs(out/f'{tag}_{grid}/runs.csv').values())
            if grid=='original':
                write_csv(out/f'{tag}_{grid}/screening.csv',diagnose(p,rs))
            for view in VIEWS:
                subset=fixed_rows(p,view)
                peak_rows.append(dict(grid=grid,model=tag,view=view,**caps(subset)))
            for val in range(0,501,5):
                speed.append(dict(grid=grid,model=tag,**thresholds(p,val)))
            for item in qps_view(p):
                loads.append(dict(grid=grid,model=tag,**item))
            for th in (0,75,100,150,200,300,500):
                selected=metric_filter(p,rs,ttft=th)
                if set(r['group'] for r in selected)==set(GROUPS):
                    sla.append(dict(grid=grid,model=tag,ttft95_ms=th,require_n=5,**caps(selected)))
            if grid=='dense':
                for g in GROUPS:
                    r=winner(p,g)
                    keys=('qps','tps','tps_user','ttft_ms','ttft_p95_ms','c_mean','p_busy_fraction','a_busy_fraction',
                          'f_busy_fraction','kv_busy_fraction','avg_width','pre_to_finish_ms','pre_to_kvready_ms',
                          'ready_to_admit_ms','admit_to_first_ms','passed_seeds','upper_bound_qps')
                    mechanism.append(dict(model=tag,group=g,layout=label_layout(r),**{k:r[k] for k in keys}))
    write_csv(folder/'peaks.csv',peak_rows)
    write_csv(folder/'speed_floors.csv',speed)
    write_csv(folder/'ttft_constraints.csv',sla)
    write_csv(folder/'at_each_load.csv',loads)
    write_csv(folder/'peak_diagnostics.csv',mechanism)
    changes=[]
    for i in range(len(peak_rows)):
        rec=peak_rows[i]
        if rec['model']!='Q3':
            continue
        new=next(u for u in peak_rows if u['grid']==rec['grid'] and u['model']=='Q25' and u['view']==rec['view'])
        changes.append(dict(grid=rec['grid'],view=rec['view'],Q3_ratio_pct=rec['ratio_pct'],
                            Q25_ratio_pct=new['ratio_pct'],change_pp=new['ratio_pct']-rec['ratio_pct'],
                            H_change_pct=100*(new['H_tps']/rec['H_tps']-1),
                            L_change_pct=100*(new['L_tps']/rec['L_tps']-1),
                            Q3_gap_tps=rec['H_tps']-rec['L_tps'],Q25_gap_tps=new['H_tps']-new['L_tps']))
    write_csv(folder/'changes.csv',changes)
    compare_locked(out)
    sensitivity_original(out)
    for r in changes:print(r['grid'],r['view'],round(r['Q3_ratio_pct'],4),round(r['Q25_ratio_pct'],4),
                           round(r['change_pp'],4),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,required=True)
    summarize(ap.parse_args().out)
