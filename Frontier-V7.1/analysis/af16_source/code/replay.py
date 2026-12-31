"""C++ replay bridge, invariant checks, and field-by-field Python parity."""
import argparse
from array import array
from collections import defaultdict,Counter
from dataclasses import asdict
import itertools
import json
import os
import subprocess
import sys
from pathlib import Path
from time import perf_counter
from statistics import median
from projection import (online,Case,Q25,Q3,Q25_CASE,Q3_CASE,LAYOUTS,SEEDS,RATES,SHORT,LONG,
                        VALIDATION_SEEDS,engine,profile,limits,table,HERE,sha,write_csv,
                        write_json,export_profiles,audit_reference,OUTPUT,LAYERS,PROMPT,load)
from run_primary import simulate,group_points,export_view

EXE='fast_replay.exe' if os.name=='nt' else 'fast_replay'
INTS={'arrivals','completions','tokens','wip_start','wip_1','wip_2','wip_end','growth','steps','ffn_layers','decode_tokens'}
def compile_engine(work):
    work.mkdir(exist_ok=True,parents=True)
    cmd=['g++','-O3','-std=c++17','-pthread','-Wall','-Wextra','-ffp-contract=off']
    if os.name=='nt':
        cmd+=['-static']
    subprocess.run(cmd+[str(HERE/'fast_replay.cpp'),'-o',str(work/EXE)],check=True)
    return dict(command=cmd,compiler=subprocess.check_output(['g++','--version'],text=True).splitlines()[0],
                source_sha256=sha(HERE/'fast_replay.cpp'),python=sys.version)

def compile_tables(case):
    eg=engine(case,('h200',4,8,4))
    el=engine(case,('hpp2',2,6,8))
    pm=eg.performance
    assert pm.kv_sender_cost(1)==pm.kv_cost(1)==el.performance.kv_cost(1)
    timings=[pm.ingress_ms,pm.token_tail('d'),pm.close_ms,pm.m['dispatch_gap'],pm.kv_ready_ms,pm.kv_cost(1)]
    for n in range(1,9):
        timings+=[eg.cycle('2',n,pm.forward('p',2,n*PROMPT,0)),pm.prefill_overhead(n)]
    for n in range(1,33):
        h,l=eg.costs[n],el.costs[n]
        assert all(h[k]==l[k] for k in ('attention_ms','bytes_per_hop','wire_ms','startup_ms'))
        assert h['bytes_per_hop']==n*case.model.vector and h['hops']==2*LAYERS and h['startup_ms']==0
        timings+=[h['attention_ms']/LAYERS,h['wire_ms']/(2*LAYERS),
                  h['ffn_device_ms']/LAYERS,l['ffn_device_ms']/LAYERS,eg.cycle('2',n,0)]
    return ' '.join(map(repr,timings))

def fkey(r):
    return tuple(r[k] for k in online.KEY)

def label_layout(r):
    return f"P{r['p']}/A{r['a']}/F{r['f']}"

def screening(r):
    flags=[]
    if r['growth_ratio']>.02:
        flags.append('growth')
    if r['output_ratio']<.98:
        flags.append('output')
    if r['growth_ratio']>.005 and r['wip_start']<r['wip_1']<r['wip_2']<r['wip_end'] and (
          all(r[f'ttft_part{i}_ms'] is not None for i in (1,2,3))
          and r['ttft_part1_ms']<r['ttft_part2_ms']<r['ttft_part3_ms']):
        flags.append('persistent')
    assert (not flags)==online.passes(r)
    return '+'.join(flags) or 'pass'

def clock(work,rate,seed,window):
    warm,seconds,guard=window
    times=online.poisson_times(rate,seed,1000*sum(window))
    a=array('d',times)
    if sys.byteorder!='little':
        a.byteswap()
    digest=online.digest(times)
    fn='clocks/'+digest+'.bin'
    path=work/fn
    if not path.is_file():
        with path.open('xb') as f:
            a.tofile(f)
    if sha(path)!=digest or path.stat().st_size!=len(times)*8:
        raise ValueError('inconsistent input clocks')
    return (digest,len(times),f'{warm*1000} {(warm+seconds)*1000} {len(times)} {fn}')

def run_fast(work,name,jobs,workers,window=SHORT):
    """jobs contains (Case, layout, QPS, seed); all trials use the same window."""
    work=work.resolve()
    jobs=list(jobs)
    assert len(jobs)==len(set(jobs)) and jobs
    (work/'clocks').mkdir(exist_ok=True,parents=True)
    cases=list(dict.fromkeys(k[0] for k in jobs))
    idx={c:i for i,c in enumerate(cases)}
    clocks={key:clock(work,*key,window) for key in dict.fromkeys((r,s) for c,l,r,s in jobs)}
    ci={k:i for i,k in enumerate(clocks)}
    inp=work/(name+'.txt')
    out=work/(name+'.csv')
    with inp.open('w',encoding='ascii') as f:
        print(len(cases),file=f)
        for c in cases:
            print(compile_tables(c),file=f)
        print(len(clocks),file=f)
        for digest,n,txt in clocks.values():
            print(txt,file=f)
        print(len(jobs),file=f)
        for i,(case,layout,q,seed) in enumerate(jobs):
            g,p,a,ff=layout
            print(i,idx[case],ci[q,seed],p,a,ff,int(g=='hpp2'),file=f)
    clock0=perf_counter()
    print(name, 'trials',len(jobs),'traces',len(clocks),'workers',workers,flush=True)
    subprocess.run([str(work/EXE),inp.name,out.name,str(workers)],cwd=work,check=True)
    print(name,'elapsed s',round(perf_counter()-clock0,2),flush=True)
    data=table(out)
    assert len(data)==len(jobs)
    result=defaultdict(list)
    for i,(z,(c,l,q,s)) in enumerate(zip(data,jobs)):
        assert int(z.pop('id'))==i
        d,n,txt=clocks[q,s]
        r=dict(zip(online.KEY,(*l,q,s)),trace_sha256=d,trace_size=n)
        r.update({k:None if a=='' else int(a) if k in INTS else float(a) for k,a in z.items()})
        assert r['completions']+r['growth']==r['arrivals'] and r['wip_start']+r['growth']==r['wip_end']
        assert abs(r['tps']*window[1]-r['tokens'])<1e-6 and abs(r['tps_user']*r['tpot_ms']-1000)<1e-8
        assert r['decode_tokens']==OUTPUT*n and r['ffn_layers']==LAYERS*r['steps']
        assert 1<=r['avg_width']<=32
        for k in ('p_busy_fraction','a_busy_fraction','f_busy_fraction','kv_busy_fraction'):
            assert 0<=r[k]<=1.0000001
        assert abs(r['ttft_ms']-sum(r[k] for k in ('pre_to_finish_ms','pre_to_kvready_ms','ready_to_admit_ms','admit_to_first_ms')))<1e-6
        result[c].append(r)
    return result

def parity(got,reference):
    matched=0
    errs=Counter()
    for r in got:
        key=fkey(r)
        if key not in reference:
            continue
        v=reference[key]
        for k,x in v.items():
            y=r[k]
            if isinstance(x,float):
                err=abs(y-x)
                if err>1e-7:
                    raise AssertionError((key,k,y,x,err))
                errs[k]=max(errs[k],err)
            elif x!=y:
                raise AssertionError((key,k,y,x))
        assert online.passes(r)==online.passes(v)
        matched+=1
    if not matched:
        raise ValueError('Missing reference runs')
    return dict(compared=matched,largest_abs_error=max(errs.values()),by_field=dict(errs))

def read_runs(path):
    lookup={}
    for r in table(path):
        record={}
        for k,val in r.items():
            if k in ('group','trace_sha256'):
                record[k]=val
            elif k in INTS or k in ('p','a','f','qps','seed','trace_size'):
                record[k]=int(val)
            else:
                record[k]=float(val) if val!='' else None
        assert fkey(record) not in lookup
        lookup[fkey(record)]=record
    return lookup

def smoke(work,workers):
    assert audit_reference()
    cases=[Q3_CASE,Q25_CASE]
    jobs=[(c,l,q,42) for c in cases for l,q in (
        (('hpp2',2,6,8),25),(('h200',4,8,4),400),(('hpp2',4,4,8),275),(('h200',2,2,12),430))]
    res=run_fast(work,'smoke',jobs,workers)
    ref=read_runs(HERE/'reference/runs.csv')
    print('Q3 smoke',parity(res[Q3_CASE],ref))
    check=run_fast(work,'short_test',jobs,workers,(1,2,1))
    for c in cases:
        ref1={}
        for z,l,q,s in jobs:
            if z==c:
                r=simulate(c,(*l,q,s),(1,2,1))
                ref1[fkey(r)]=r
        print(c.name,'short',parity(check[c],ref1))

def aggregate_subset(c,rs,seeds):
    """Any subset of layout/QPS combinations. Account for every seed."""
    grouped=defaultdict(list)
    for r in rs:
        grouped[fkey(r)[:-1]].append(r)
    pts=[]
    for key,group in grouped.items():
        assert len(group)==len(seeds) and set(r['seed'] for r in group)==set(seeds)
        n=sum(online.passes(r) for r in group)
        bound=limits(c,key[:4])['upper_bound_qps']
        ok=key[-1]<=bound and n*5>=len(seeds)*4
        pt=dict(zip(online.KEY[:-1],key),eligible=ok,passed_seeds=n,total_seeds=len(seeds),upper_bound_qps=bound)
        for k in group[0]:
            if k in online.KEY or k=='trace_sha256':
                continue
            vs=[r[k] for r in group if r[k] is not None]
            pt[k]=median(vs) if vs else None
        pt['tps_user']=1000/pt['tpot_ms']
        for k in ('tps','tps_user'):
            pt[k+'_min']=min(r[k] for r in group)
            pt[k+'_max']=max(r[k] for r in group)
        pts.append(pt)
    return pts

def diagnose(points,runs):
    keys=defaultdict(list)
    for r in runs:
        keys[fkey(r)[:-1]].append(r)
    for r in points:
        records=keys[fkey_point(r)]
        assert len(records)==r['total_seeds']
        flags=[screening(s) for s in records]
        yield dict(group=r['group'],p=r['p'],a=r['a'],f=r['f'],qps=r['qps'],eligible=r['eligible'],
                   over_bound=r['qps']>r['upper_bound_qps'],passed=r['passed_seeds'],
                   output_fail_n=sum('output' in k for k in flags),growth_fail_n=sum('growth' in k for k in flags),
                   persistent_fail_n=sum('persistent' in k for k in flags),
                   seed_status=' | '.join(str(s['seed'])+'='+flag for s,flag in zip(records,flags)))

def fkey_point(r):
    return tuple(r[k] for k in online.KEY[:-1])

DENSE=tuple(range(25,501,5))
def dense(out,work,workers):
    assert set(RATES)<=set(DENSE) and audit_reference()
    report={}
    for case in (Q3_CASE,Q25_CASE):
        assert max(limits(case,l)['upper_bound_qps'] for l in LAYOUTS)<max(DENSE)
        folder=out/(case.name+'_dense')
        folder.mkdir(parents=True,exist_ok=True)
        runs=[]
        for i in range(0,len(DENSE),16):
            qs=DENSE[i:i+16]
            jobs=itertools.product((case,),LAYOUTS,qs,SEEDS)
            batch=run_fast(work,'dense_'+case.name+'_'+str(i),jobs,workers)[case]
            write_csv(work/f'saved_{case.name}_{i}.csv',batch)
            runs.extend(batch)
        runs.sort(key=lambda r:(r['qps'],r['seed'],LAYOUTS.index(fkey(r)[:4])))
        write_csv(folder/'runs.csv',runs)
        points=group_points(case,runs,DENSE,SEEDS)
        mine={fkey_point(x):x for x in aggregate_subset(case,runs,SEEDS)}
        assert all(mine[fkey_point(x)]==x for x in points)
        write_json(folder/'parameters.json',dict(qps=DENSE,case=asdict(case),seeds=SEEDS,window=SHORT,
                     layout_count=len(LAYOUTS),grid='all layouts, no early stopping'))
        write_csv(folder/'screening.csv',diagnose(points,runs))
        export_view(folder,points)
        if case==Q3_CASE:
            report['Q3_archive']=parity(runs,read_runs(HERE/'reference/runs.csv'))
            assert report['Q3_archive']['compared']==3480
            print(report['Q3_archive'],flush=True)
    write_json(out/'dense_reference_check.json',report)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('action',choices=['compile','smoke','dense'])
    ap.add_argument('--work',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--workers',type=int,default=8)
    a=ap.parse_args()
    if not __debug__:
        raise RuntimeError('Run without -O')
    if a.action=='compile':
        a.out.mkdir(parents=True,exist_ok=True)
        write_json(a.out/'compile.json',compile_engine(a.work))
    elif a.action=='smoke':
        smoke(a.work,a.workers)
    else:
        dense(a.out,a.work,a.workers)
