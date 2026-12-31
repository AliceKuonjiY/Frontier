"""Input, per-split coverage, event ledger and independent single-request tests."""
from .allpd import *
from .audit_inputs import check_frozen
from .kv_layout import PAYLOAD,SHARD,MAX_SHARD
import array,csv,hashlib

def reference_test(m):
    # Cover every legal 16-card split. One request isolates timing components.
    dst=m.folder/'checks';dst.mkdir(parents=True,exist_ok=True)
    v=array.array('d',[.010,5.])
    if sys.byteorder!='little':v.byteswap()
    (dst/'one.bin').write_bytes(v.tobytes())
    idx=list(cases(caps=(8,),policies=[Policy(w,ov,b) for w in ('packed','scatter')
        for ov in ('serial','async') for b in ('round','least')]))
    check({c.p for c,u in idx}==set(SPLITS),'all splits covered')
    text=[f'1 {len(idx)} {len(idx)}','2 one.bin']+[m.serialize(c,u) for c,u in idx]
    text.extend(f'{i} {i} 0 1 0 1 0' for i in range(len(idx)))
    (dst/'one.txt').write_text('\n'.join(text)+'\n',encoding='ascii')
    subprocess.run([str(build(m.folder)),'one.txt','one.csv','1'],cwd=dst,check=True)
    rows=data(dst/'one.csv')
    check(len(rows)==len(idx),'singleton count')
    for r,(c,u) in zip(rows,idx):
        link=m.comm(c.device,c.tp,u);step=m.cost(c.device,c.tp,1,u)
        ttft=m.t.ingress+m.t.P[1]+m.t.handoff[1]+link['total_ms']+m.t.ready+step['step_ms']+m.t.tail
        tpot=step['step_ms']+32*step['extra_ms']
        close(r['ttft'],ttft,'singleton TTFT');close(r['tpot'],tpot,'singleton TPOT')
        close(r['e2e'],ttft+63*tpot+m.t.close,'singleton e2e')
        check(r['trace_n']==r['kv_count']==1 and r['tokens']==64 and r['arrivals']==1,'singleton trace')
        check(SHARD*c.tp==link['dest_B']and link['logical_B']==PAYLOAD==18874368,'KV size')
        check(c.nd*c.group+c.p==16 and c.p%2==0,'device budget')
    check(SHARD==9*1024**2 and MAX_SHARD==10616832,'KV rank capacity')
    check(roundtrip()==js(m.folder/'profiles/roundtrip.json'),'random page reorder verification')
    print(len(idx),'singletons and byte-for-byte KV checks passed.',flush=True)
    dump(dst/'singletons.json',{'checked':len(idx),'pre_cards':list(SPLITS),'devices':DEVICES,'unit':'ms',
       'checks':['KV identity','TTFT','mean TPOT','end-to-end','physical budget','KV bytes']})
    return len(idx)

def validate(m):
    check_frozen(m.folder/'inputs')
    seeds=[set(clk.seeds) for clk in (TRAIN,TUNE,RANK,VERIFY,LONG)]
    check(sum(map(len,seeds))==len(set.union(*seeds)),'seed overlap')
    ledger={}
    for p in sorted((m.folder/'runs').glob('*/stamp.json')):
        job=js(p);base=p.parent
        check(job['source']==sha(SRC),'engine mismatch')
        check(job['output']==sha(base/'runs.csv'),'raw replay integrity')
        check(job['metadata']==sha(base/'profiles.csv'),'profile integrity')
        n=0
        with (base/'runs.csv').open(encoding='utf-8-sig',newline='') as f:
            for r in csv.DictReader(f):
                # Independent of the C++ event collector and the batch checks.
                n+=1
                check(int(r['p']) in SPLITS and int(r['d'])+int(r['p'])==16,'P/D')
                check(int(r['replicas'])*int(r['tp'])==(1 if r['device']=='GPU'else 2)*int(r['d']),'workers')
                check(int(r['trace_n'])==int(r['kv_count']) and int(r['all_tokens'])==64*int(r['trace_n']),'KV once')
                close(float(r['user'])*float(r['tpot']),1000.,'TPOT')
                close(float(r['e2e']),float(r['ttft'])+63*float(r['tpot'])+m.t.close,'e2e')
                close(float(r['tps'])*float(r['window']),int(r['tokens']),'throughput')
                check(int(r['w0'])+int(r['arrivals'])==int(r['completions'])+int(r['w3']),'WIP')
        check(n==job['n'],'raw replay total')
        ledger[base.name]=n
    groups=[];count=0
    for label in ('grid','controls','risk'):
        plans=data(m.folder/'profiles'/(label+'_coverage.csv'))
        seen=by(readstage(m,label,'train'),allocid)
        allgroups=by(plans,lambda r:(r['scenario'],r['device'],r['qps']))
        for (scenario,d,q),plans_q in allgroups.items():
            check(len(plans_q)==7 and {a['p']for a in plans_q}==set(SPLITS),'incomplete search')
            for r in plans_q:
                actual=seen[scenario,d,q,r['p']]
                check(len(actual)==r['replays']>=1,'missing ratio witness')
                check(all(row['n']==len(TRAIN.seeds)for row in actual),'incomplete screening')
            groups.append(dict(scenario=scenario,device=d,qps=q,splits=7,configurations=sum(r['enumerated']for r in plans_q),
              simulated=sum(r['replays'] for r in plans_q),witnesses=sum(r['witness']for r in plans_q)))
        chosen=selected(m,label)
        train={key(t):t for t in readstage(m,label,'rank')}
        for k,row in chosen.items():
            check(key(row)in train,'unseen profile')
            source=by([x for x in train.values() if groupid(x)==groupid(row)],lambda r:r['p'])
            possible=subset([x for values in source.values() for x in values],row['track'])
            check(key(best(possible,delay if row['track']=='e2e' else speed))==key(row),'final seed leakage')
        count+=len(chosen)
    write(m.folder/'checks'/'search_audit.csv',groups)
    result=dict(replays=ledger,total=sum(ledger.values()),groups=len(groups),split_trials=7*len(groups),
        split_values=list(SPLITS),decisions=count,singletons=js(m.folder/'checks'/'singletons.json')['checked'],
        disjoint_seeds=True,rank_before_test=True)
    dump(m.folder/'checks'/'integrity.json',result)
    print('checked',result,flush=True)
    return result
if __name__=='__main__':
    model=Model(Path(sys.argv[1]).resolve())
    reference_test(model)
    if len(sys.argv)==2:validate(model)
