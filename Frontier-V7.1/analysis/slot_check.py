"""Window-integrated HPP2 slot accounting. Replays only the verified baseline jobs.
Records time reserved, time at the slot cap, and board-level decode concurrency.
The original simulator, submission, and release rules are preserved.
"""
import argparse, math, statistics as st, sys
from pathlib import Path
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--source',type=Path,default=Path.cwd())
    p.add_argument('--evidence',type=Path,default=Path('evidence'))
    p.add_argument('--fixed',type=Path,default=Path('analysis/pd_results'))
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--threads',type=int,default=8)
    a=p.parse_args()
    sys.path.insert(0,str(a.source.resolve()))
    from experiments.pd3b_sram import common as m
    out=a.output.resolve()
    out.mkdir(parents=True,exist_ok=True)
    text=m.ENGINE.read_text(encoding='utf8')
    def sub(before,after):
        nonlocal text
        if text.count(before)!=1:raise ValueError(before)
        text=text.replace(before,after)
    sub('Kahan ttft,tpot,e2e,checksum;', '''Kahan ttft,tpot,e2e,checksum,heldsum,beforesum,decodesum,fullsum;
 vector<double> marked;
 void track_credit(int k){
  if(d[k].reserved==g.slots) fullsum.add(overlap(marked[k],now));
  marked[k]=now;
 }''')
    sub('lo=c.warm*1000;', 'marked.assign(nd,0.0);lo=c.warm*1000;')
    sub('++tx;r.ks=now;', 'track_credit(j);++tx;r.ks=now;')
    sub('finish(r);--w.count;--w.reserved;', 'track_credit(j);finish(r);--w.count;--w.reserved;')
    sub('++served;for(int j=0;', '''heldsum.add(overlap(r.ks,now));beforesum.add(overlap(r.ks,r.start));
  decodesum.add(overlap(r.start,now));
  ++served;for(int j=0;''')
    sub('put(checksum.s);','put(checksum.s);put(heldsum.s/period);put(beforesum.s/period);put(decodesum.s/period);put(fullsum.s/period/nd);')
    sub(',all_tokens,digest\\n"', ',all_tokens,digest,mean_slots,mean_before,mean_decode,full_fraction\\n"')
    m.ENGINE=out/'count_slots.cpp'
    m.ENGINE.write_text(text,encoding='utf8')
    env,curves=m.get(a.evidence.resolve(),'SRAM')
    table=[r for r in m.rows(a.fixed/'accepted.csv') if r['variant']=='base']
    original={(r['qps'],r['seed']):r for r in m.rows(a.fixed/'runs/base/runs.csv')}
    observed=m.replay(out,'slot_integral',env,curves,[m.Job.of(r)for r in table],m.CLOCK_TEST,a.threads)
    for r in observed:
        for k in ('tokens','arrivals','digest','user','ttft','tpot','tps','e2e'):
            assert math.isclose(r[k],original[r['qps'],r['seed']][k],rel_tol=1e-10,abs_tol=1e-7)
        assert r['ok'] and r['mean_slots']<=310 and math.isclose(r['mean_before']+r['mean_decode'],r['mean_slots'],abs_tol=1e-7)
    result=[]
    for q,g in sorted(m.grouped(observed,lambda r:r['qps']).items()):
        assert len(g)==10
        state={k:st.mean(r[k]for r in g)for k in 'mean_slots mean_before mean_decode full_fraction rx_busy kvqueue user ttft tpot avg_batch tps'.split()}
        state.update(slot_pct=100*state['mean_slots']/310,min_slots=min(r['mean_slots']for r in g),max_slots=max(r['mean_slots']for r in g))
        result.append(dict(qps=q,p=36,d=220,replicas=10,slots_per_replica=31,seeds=len(g),**state))
        print(q,*(round(state[k],4)for k in ['mean_slots','slot_pct','full_fraction','rx_busy','kvqueue','tpot']))
    m.emit(out/'summary.csv',result)
if __name__=='__main__':main()
