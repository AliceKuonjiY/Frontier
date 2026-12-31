"""Read the delivered tables afresh. Rebuild clocks, screening and Pareto sets."""
import argparse
from bisect import bisect_left
from collections import defaultdict, Counter
from functools import lru_cache
from pathlib import Path
from statistics import median
import math
from compare import MODELS, GROUPS, read_pts
from confirm import WINDOW_300, SEEDS_300, plan
from projection import (HERE, LAYOUTS, RATES, SHORT, LONG, SEEDS, VALIDATION_SEEDS, online,
                        profile, limits, audit_reference, write_json, load, sha)
from replay import DENSE, fkey_point as key, parity, read_runs, screening, label_layout
from robustness import variants, lock_specs, fixed_rows

def equal(x,y):
    if isinstance(y,float):
        return isinstance(x,(int,float)) and math.isclose(x,y,abs_tol=1e-9,rel_tol=1e-12)
    return x==y

@lru_cache(None)
def expected_trace(q,s,window):
    w,t,_=window
    a=online.poisson_times(q,s,sum(window)*1000)
    return online.digest(a),len(a),bisect_left(a,(w+t)*1000)-bisect_left(a,w*1000)

def check_runs(case,raw,points,seeds,window,expected):
    bins=defaultdict(list)
    for k,r in raw.items():
        assert (r['trace_sha256'],r['trace_size'],r['arrivals'])==expected_trace(*k[-2:],window),k
        assert r['completions']+r['growth']==r['arrivals']
        assert r['wip_start']+r['growth']==r['wip_end']
        assert equal(r['tps'],r['tokens']/window[1]) and equal(r['tps_user'],1000/r['tpot_ms'])
        assert equal(r['growth_ratio'],r['growth']/r['arrivals'])
        assert equal(r['output_ratio'],r['tokens']/(64*r['arrivals'])) and r['c_mean']>=0
        if 'steps' in r:
            assert r['ffn_layers']==36*r['steps'] and r['decode_tokens']==64*r['trace_size']
            assert 1<=r['avg_width']<=32
            assert all(0<=v<=1.0000001 for k2,v in r.items() if k2.endswith('_busy_fraction'))
        bins[k[:-1]].append(r)
    assert set(bins)=={key(p) for p in points}==expected
    assert len(raw)==len(expected)*len(seeds)
    for p in points:
        b=bins[key(p)]
        assert {r['seed'] for r in b}==set(seeds)
        ok=sum(screening(r)=='pass' for r in b)
        bound=limits(case,key(p)[:4])['upper_bound_qps']
        assert ok==p['passed_seeds'] and p['total_seeds']==len(seeds) and equal(p['upper_bound_qps'],bound)
        assert p['eligible']==(p['qps']<=bound and ok*5>=len(seeds)*4)
        for field in b[0]:
            if field in online.KEY or field=='trace_sha256':
                continue
            xs=[r[field] for r in b if r[field] is not None]
            val=(median(xs) if xs else None) if field!='tps_user' else 1000/median(r['tpot_ms'] for r in b)
            assert equal(p[field],val),(case.name,key(p),field,p[field],val)
        if 'pass_with_constraint' in p:
            good=sum(online.passes(r) and r['tps_user']>=p['user_floor']
                     and (not p['ttft95_limit'] or r['ttft_p95_ms']<=p['ttft95_limit']) for r in b)
            assert good==p['pass_with_constraint']
    return len(raw)

def best(pts,group):
    return max((p for p in pts if p['eligible'] and p['group']==group),
               key=lambda p:(p['tps'],p['tps_user'],-p['qps'],-p['p'],-p['a']))

def check_views(d,all_points):
    view_totals={}
    for sub,spec in [('','all'),('paired_f8','F8'),('fixed_p4a4f8','P4/A4/F8')]:
        pts=read_pts(d/sub/'points.csv')
        original={key(p):p for p in fixed_rows(all_points,spec)}
        assert len(pts)==len(original) and set(original)=={key(p) for p in pts}
        valid=[p for p in pts if p['eligible']]
        for p in pts:
            assert all(original[key(p)][k]==v for k,v in p.items() if not k.endswith('_frontier'))
            # Direct pairwise dominance, independent of the V7.1 sort-based implementation.
            for flag in ('group_frontier','joint_frontier'):
                non_dominated=p['eligible'] and not any(
                    (flag=='joint_frontier' or r['group']==p['group']) and
                    r['tps']>=p['tps'] and r['tps_user']>=p['tps_user'] and
                    (r['tps']>p['tps'] or r['tps_user']>p['tps_user']) for r in valid)
                assert p[flag]==non_dominated,(d.name,spec,flag,key(p))
        for flag in ('group_frontier','joint_frontier'):
            expect={key(p):p for p in pts if p[flag]}
            saved=read_pts(d/sub/(flag+'.csv'))
            assert len(saved)==len(expect) and all(expect[key(p)]==p for p in saved)
        assert [best(pts,g) for g in GROUPS]==read_pts(d/sub/'peaks.csv')
        view_totals[spec]={'points':len(pts),'eligible':len(valid),
                           'group_frontier':dict(Counter(p['group'] for p in pts if p['group_frontier'])),
                           'joint_frontier':sum(p['joint_frontier'] for p in pts)}
    return view_totals

def check_summary(row,pts):
    h,l=[best(pts,g) for g in GROUPS]
    for prefix,p in [('H_',h),('L_',l)]:
        assert p['tps']==row[prefix+'tps'] and p['qps']==row[prefix+'qps']
        assert row[prefix+'layout']==label_layout(p) and p['passed_seeds']==row[prefix+'pass']
    assert equal(row['ratio_pct'],l['tps']/h['tps']*100)

def verify(d):
    if not __debug__:
        raise RuntimeError('Run without -O')
    assert audit_reference()
    assert len(LAYOUTS)==24 and all(p+a+f==16 and (g=='h200' or f==8) for g,p,a,f in LAYOUTS)
    assert len(set(SEEDS+VALIDATION_SEEDS+SEEDS_300))==20
    archived={p.name:sha(p) for p in (HERE/'reference').iterdir() if p.is_file()}
    assert len(archived)==5 and all(sha(d/'Q3_original'/k)==v for k,v in archived.items())
    inputs=load(d/'Q25_original/parameters.json')
    for k,name in [('timing_hash','projection.py'),('script_hash','run_primary.py'),
                   ('engine_hash','v71/frontier/engine/engine.py'),('online_hash','v71/experiments/qps/online.py'),
                   ('source_profile_hash','model_dimensions.json')]:
        assert sha(HERE/name)==inputs[k],name
    assert sha(HERE/'fast_replay.cpp')==load(d/'compile.json')['source_sha256']
    assert set(RATES)<=set(DENSE)
    counts=Counter()
    views={}; parity_checks={}; dense={}; base={}
    summary=read_pts(d/'comparison/peaks.csv')
    for c in MODELS:
        tag=c.name
        profile_file=load(d/'profiles'/tag/'profile.json')
        assert profile_file['gpu']==profile(c)['gpu'] and profile_file['kv_service_ms']==profile(c)['kv']
        assert len(read_pts(d/'profiles'/tag/'decode.csv'))==64
        assert all(x['fits_170'] for x in read_pts(d/'profiles'/tag/'residency.csv'))
        for grid,rates in [('original',RATES),('dense',DENSE)]:
            folder=d/f'{tag}_{grid}'
            raw=read_runs(folder/'runs.csv')
            pts=read_pts(folder/'points.csv')
            expected={(*l,q) for l in LAYOUTS for q in rates}
            counts[grid]+=check_runs(c,raw,pts,SEEDS,SHORT,expected)
            views[folder.name]=check_views(folder,pts)
            for row in summary:
                if row['model']==tag and row['grid']==grid:
                    check_summary(row,fixed_rows(pts,row['view']))
            if grid=='original':
                assert raw==online.read_cache(folder/'runs.jsonl')
                ref=raw
                base[tag]=pts
            else:
                dense[tag]=pts
                parity_checks[tag]=parity(raw.values(),ref)
                assert parity_checks[tag]['compared']==len(ref)==3480
                print(tag,'parity',parity_checks[tag]['compared'],parity_checks[tag]['largest_abs_error'],flush=True)
    for change in read_pts(d/'comparison/changes.csv'):
        a,b=[next(r for r in summary if r['model']==c.name and r['grid']==change['grid'] and r['view']==change['view']) for c in MODELS]
        assert equal(change['change_pp'],b['ratio_pct']-a['ratio_pct'])
        for pref in ('H','L'):
            assert equal(change[pref+'_change_pct'],100*(b[pref+'_tps']/a[pref+'_tps']-1))
    validation=load(d/'validation/locked.json')
    confirmation=load(d/'confirmation/locked.json')
    assert validation==lock_specs(d) and plan(d)==confirmation['plans']
    assert tuple(confirmation['window'])==WINDOW_300 and tuple(confirmation['seeds'])==SEEDS_300
    confirmed=read_pts(d/'confirmation/points.csv')
    for c in MODELS:
        tag=c.name
        edge=d/'edge'/tag
        todo={(*rec['layout'],q) for rec in load(edge/'plan.json')
              for q in range(rec['from_qps'],rec['until_qps']+1) if q not in DENSE}
        pts=read_pts(edge/'additional_points.csv')
        counts['edge']+=check_runs(c,read_runs(edge/'additional_runs.csv'),pts,SEEDS,SHORT,todo)
        for row in read_pts(d/'edge/peaks.csv'):
            if row['model']==tag:
                check_summary(row,fixed_rows(dense[tag]+pts,row['view']))
        for label,records,seconds,seeds in [('validation',validation,LONG,VALIDATION_SEEDS),
                                            ('confirmation',confirmation['plans'],WINDOW_300,SEEDS_300)]:
            expected={key(x) for x in records if x['model']==tag}
            rs=read_runs(d/label/(tag+'_runs.csv'))
            ps=read_pts(d/label/(tag+'_points.csv')) if label=='validation' else [x for x in confirmed if x['model']==tag]
            counts[label]+=check_runs(c,rs,ps,seeds,seconds,expected)
    for r in read_pts(d/'confirmation/comparison.csv'):
        h,l=[next(p for p in confirmed if p['model']==r['model'] and p['selection']==r['selection'] and p['group']==g) for g in GROUPS]
        valid=min(h['pass_with_constraint'],l['pass_with_constraint'])>=8
        assert valid==r['confirmed'] and equal(r['ratio_pct'],100*l['tps']/h['tps'] if valid else None)
        for p,pref in [(h,'H_'),(l,'L_')]:
            assert p['pass_with_constraint']==r[pref+'pass'] and p['tps']==r[pref+'tps']
            if r['selection']=='original29':
                assert key(p)==key(best(base[r['model']],p['group']))
    scenarios=dict(dense)
    for c in variants():
        if c in MODELS:
            continue
        folder=d/'sensitivity'/c.name
        info=load(folder/'parameters.json')
        expected={(*l,q) for l in LAYOUTS for q in range(25,info['until']+1,5) if q<=limits(c,l)['upper_bound_qps']}
        assert info['until']>max(limits(c,l)['upper_bound_qps'] for l in LAYOUTS)
        scenarios[c.name]=read_pts(folder/'points.csv')
        counts['sensitivity']+=check_runs(c,read_runs(folder/'runs.csv'),scenarios[c.name],SEEDS,SHORT,expected)
    for filename in ('comparison.csv','original29.csv'):
        active=scenarios if filename=='comparison.csv' else {
            k:[p for p in pts if p['qps'] in RATES] for k,pts in scenarios.items()}
        for r in read_pts(d/'sensitivity'/filename):
            check_summary(r,active['Q25' if r['case']=='base' else 'Q25_'+r['case']])
            h,l=(best(active[r['ref_case']],g)['tps'] for g in GROUPS)
            assert equal(r['change_pp'],r['ratio_pct']-100*l/h)
    paired=read_pts(d/'comparison/locked_seedwise.csv')
    assert len(paired)==len(SEEDS)+len(SEEDS_300)
    for r in paired:
        assert r['seed'] in (SEEDS if r['window_s']==30 else SEEDS_300)
        for tag in ('Q3','Q25'):
            assert equal(r[tag+'_ratio_pct'],100*r[tag+'_L_tps']/r[tag+'_H_tps'])
        assert equal(r['change_pp'],r['Q25_ratio_pct']-r['Q3_ratio_pct'])
    return {'passed':True,'runs_checked':dict(counts),'total_rows_including_replays':sum(counts.values()),
            'distinct_poisson_traces':expected_trace.cache_info().currsize,'byte_identical_Q3_files':archived,
            'primary_vs_fast_replay':parity_checks,'views':views,'sensitivity_additional_profiles':len(scenarios)-2}

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--report',type=Path)
    a=p.parse_args()
    result=verify(a.data)
    print('PASS',result['runs_checked'],result['total_rows_including_replays'])
    if a.report:
        write_json(a.report,result)
