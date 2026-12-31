"""Run both AF16 Poisson scans with the V7.1 Python event engine."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from time import perf_counter
from pathlib import Path

from projection import (online, RATES, SEEDS, LAYOUTS, SHORT, engine, profile, limits, audit_reference,
                        export_profiles, Q25_CASE, Q3_CASE, write_csv, write_json, load, sha, HERE, OUTPUT)

def simulate(case,key,window=SHORT):
    group,p,a,f,q,seed=key
    warm,seconds,guard=window
    clocks=online.poisson_times(q,seed,1000*sum(window))
    e=engine(case,(group,p,a,f))
    r=e.run_arrival_trace([(x,i%e.layout.p,i%e.layout.d) for i,x in enumerate(clocks)])
    assert len(clocks)==r['batch'] and r['totals']['decode_tokens']==len(clocks)*OUTPUT
    assert r['totals']['m2n_bytes']==2*case.model.layers*case.model.vector*len(clocks)*OUTPUT
    assert e.residency['fits_170']
    metrics=online.window_metrics(r['requests'],warm*1000,(warm+seconds)*1000)
    return dict(zip(online.KEY,key),trace_sha256=online.digest(clocks),trace_size=len(clocks),**metrics)

def group_points(case,runs,rates=RATES,seeds=SEEDS,window_s=30):
    def bound(g,p,a,f,tile):
        assert tile is None
        return limits(case,(g,p,a,f))['upper_bound_qps']
    return online.aggregate(runs,rates,seeds,bound_fn=bound,window_s=window_s)

def export_view(folder,points):
    views=online.scored_views(points)
    for name,marked in views.items():
        view=folder/name
        view.mkdir(exist_ok=True,parents=True)
        write_csv(view/'points.csv',marked)
        for flag in ('joint_frontier','group_frontier'):
            items=sorted((v for v in marked if v[flag]),key=lambda v:(v['group'],online.study.xy(v)))
            write_csv(view/(flag+'.csv'),items)
        peaks=[online.peak([v for v in marked if v['group']==g]) for g in online.GROUPS]
        write_csv(view/'peaks.csv',peaks)
        print(name or 'all',[(r['group'],r['p'],r['a'],r['f'],r['qps'],round(r['tps'],2),round(r['tps_user'],2)) for r in peaks],flush=True)
    return views

def run_primary(out,workers,resume=False):
    case=Q25_CASE
    assert audit_reference()
    info=dict(model=case.model.model,h200='operator projection based on Q3, not measured',hpp2='V7.1 analytic SOL',
              bandwidth_GBps=case.bandwidth,hop_us=0,source_profile_hash=sha(HERE/'model_dimensions.json'),
              kv_mode=case.kv,attn_probe=case.attn_probe,qps=list(RATES),seeds=list(SEEDS),warmup_s=SHORT[0],
              window_s=SHORT[1],guard_s=SHORT[2],prompt=512,output=64,layouts=[list(k) for k in LAYOUTS],
              timing_hash=sha(HERE/'projection.py'),engine_hash=sha(HERE/'v71/frontier/engine/engine.py'),
              online_hash=sha(HERE/'v71/experiments/qps/online.py'),script_hash=sha(Path(__file__)),
              q3_inputs=online.parameters(RATES,SEEDS)['profiles'])
    keys=[(*layout,q,s) for q in RATES for s in SEEDS for layout in LAYOUTS]
    for group,p,a,f in (LAYOUTS[0],LAYOUTS[-3]):
        simulate(case,(group,p,a,f,25,42),(0,1,0))
    runs={}
    if resume and (out/'runs.jsonl').stat().st_size==0:
        # No completed trial exists, the current settings own this fresh run.
        write_json(out/'parameters.json',info)
    if resume:
        if load(out/'parameters.json')!=info:
            raise ValueError('Cannot resume: inputs changed')
        runs=online.read_cache(out/'runs.jsonl')
        if not set(runs)<=set(keys):
            raise ValueError('unplanned trials')
    else:
        out.mkdir(parents=True)
        write_json(out/'parameters.json',info)
    t0=perf_counter()
    with (out/'runs.jsonl').open('a' if resume else 'x',encoding='utf8',newline='\n') as f,ProcessPoolExecutor(workers) as ex:
        tasks={ex.submit(simulate,case,k):k for k in keys if k not in runs}
        for task in as_completed(tasks):
            if task.exception() is not None:
                for other in tasks:
                    other.cancel()
            value=task.result()
            runs[tasks[task]]=value
            print(json.dumps(value,allow_nan=False),file=f,flush=True)
            if len(runs)%120==0 or len(runs)==len(keys):
                print(f'{len(runs)}/{len(keys)}, {perf_counter()-t0:.1f} s',flush=True)
    ordered=[runs[k] for k in keys]
    write_csv(out/'runs.csv',ordered)
    export_view(out,group_points(case,ordered))

def main():
    if not __debug__:
        raise RuntimeError('Run without -O')
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,required=True,help='Parent directory of Q25_original and profiles/')
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    assert audit_reference()
    for case in (Q3_CASE,Q25_CASE):
        export_profiles(args.out/'profiles'/case.name,case)
    run_primary(args.out/'Q25_original',args.workers,args.resume)

if __name__=='__main__':
    main()
