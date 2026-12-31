"""Matched attribution inside the historical 16-card AF model. No change to the current PD run."""
from pathlib import Path
import csv, statistics as st, json, math, argparse, sys
from dataclasses import replace

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--legacy',type=Path,default=Path('analysis/af16_source'))
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--threads',type=int,default=6)
    args=ap.parse_args()
    old=args.legacy.resolve()
    work=args.output.resolve()
    work.mkdir(exist_ok=True,parents=True)
    sys.path.insert(0,str(old/'code'))
    import replay as r
    log=r.compile_engine(work)
    ref={(int(x['qps']),int(x['seed'])):x for x in r.table(old/'data/Q25_original/runs.csv')if (x['group'],x['p'],x['a'],x['f'])==('hpp2','2','6','8')}
    gpu=r.table(old/'data/profiles/Q25/decode.csv')
    wid={int(x['batch_tokens']):int(x['graph_width'])for x in gpu if x['group']=='hpp2'}
    core={int(x['n']):float(x['shape_ms']) for x in r.table(old/'data/profiles/Q25/operators.csv') if x['phase']=='decode' and x['term']=='attn_core'}
    original=list(map(float,r.compile_tables(r.Q25_CASE).split()))
    assert len(original)==6+8*2+32*5
    rates=(25,100,200,250,300)
    profiles=('baseline','no_wire','half_wire','zero_ffn_device','half_ffn_device','half_retained','half_attention_kernel','half_kv','zero_gap','half_gap')
    def materialized(case):
        label=case.name
        a=list(original)
        # First six fields are ingress, tail, close, dispatch gap, ready gap, KV handoff.
        if label=='half_kv':a[5]*=.5
        if label=='zero_gap':a[3]=0.
        if label=='half_gap':a[3]*=.5
        # Per-width tuple = retained GPU path/layer, bytes-on-wire time per
        # direction, GPU FFN, HPP2 FFN, scheduler's floor.
        for n in range(1,33):
            base=22+(n-1)*5
            if label=='no_wire':a[base+1]=0.
            if label=='half_wire':a[base+1]*=.5
            if label=='zero_ffn_device':a[base+3]=0.
            if label=='half_ffn_device':a[base+3]*=.5
            if label=='half_retained':a[base]*=.5
            if label=='half_attention_kernel':a[base]-=core[wid[n]]/(2*36)
        assert min(a)>=0
        return ' '.join(map(repr,a))
    raw_compile=r.compile_tables
    cases=[replace(r.Q25_CASE,name=s)for s in profiles]
    orig_layout=('hpp2',2,6,8)
    try:
        r.compile_tables=materialized
        dat=r.run_fast(work,'controlled',[(c,orig_layout,q,s)for c in cases for q in rates for s in r.SEEDS],args.threads)
    finally:r.compile_tables=raw_compile
    base={(x['qps'],x['seed']):x for x in dat[cases[0]]}
    for k,v in base.items():
        assert v['trace_sha256']==ref[k]['trace_sha256']
        for f in ('tps_user','tpot_ms','tps','ttft_ms','e2e_ms','tokens','arrivals','completions'):
            assert math.isclose(float(v[f]),float(ref[k][f]),abs_tol=1e-7,rel_tol=1e-8),(k,f,v[f],ref[k][f])
    metrics=['tps_user','tpot_ms','tps','e2e_ms','ttft_ms','ttft_p95_ms','avg_width','a_busy_fraction','f_busy_fraction','kv_busy_fraction']
    full=[];summary=[]
    for c in cases:
        for rate in rates:
            ex=sorted([x for x in dat[c]if x['qps']==rate],key=lambda x:x['seed'])
            assert len(ex)==len(r.SEEDS)
            for x in ex:
                b=base[rate,x['seed']]
                assert x['trace_sha256']==b['trace_sha256']
                full.append(dict(variant=c.name,**x))
            med={f:st.median(x[f]for x in ex) for f in metrics}
            init=st.median(base[rate,x['seed']]['tps_user'] for x in ex)
            summary.append(dict(variant=c.name,qps=rate,p=2,a=6,f=8,seeds=len(ex),**med,
                vs_baseline_pct=(med['tps_user']/init-1)*100,
                min_paired_pct=min(100*(x['tps_user']/base[rate,x['seed']]['tps_user']-1)for x in ex),
                max_paired_pct=max(100*(x['tps_user']/base[rate,x['seed']]['tps_user']-1)for x in ex)))
    r.write_csv(work/'seeds.csv',full);r.write_csv(work/'summary.csv',summary)
    r.write_json(work/'history.json',dict(source='Original Qwen2.5-3B AF16 estimated model, no HPP2 measurements',window=r.SHORT,seeds=r.SEEDS,variants=profiles,baseline_matched=len(base),compiler=log,old_handoff_ms=original[5],old_gap_ms=original[3],jobs=len(full)))
    for x in summary:
        if x['qps']==300:print(x['variant'],round(x['tps_user'],4),round(x['vs_baseline_pct'],3),round(x['tpot_ms'],5))
if __name__=='__main__':main()
