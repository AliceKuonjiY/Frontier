"""Attribution checks with the selected 36P+220D held fixed. These are not a new search."""
from pathlib import Path
import copy, sys, argparse, statistics, math
def main():
    arg=argparse.ArgumentParser()
    arg.add_argument('--source',type=Path,default=Path.cwd())
    arg.add_argument('--evidence',type=Path,default=Path('evidence'))
    arg.add_argument('--output',type=Path,required=True)
    arg.add_argument('--threads',type=int,default=8)
    a=arg.parse_args()
    sys.path.insert(0,str(a.source.resolve()))
    from experiments.pd3b_sram import common as m
    root=a.evidence.resolve();dst=a.output.resolve();dst.mkdir(parents=True,exist_ok=True)
    env,allz=m.get(root,'SRAM')
    selected=next(v for v in m.rows(root/'summary/tested.csv')if v['device']=='SRAM' and v['total']==256 and v['qps']==5312 and v['p']==36 and v['valid']==1 and v['tag']=='edge')
    job=m.Job.of(selected)
    z=allz[job.profile]
    assert job.cap==z['slots']==31 and job.replicas==10 and z['group']==22 and z['external']=='none' and job.lanes==1
    assert all(abs(v[0][0]-.524)<1e-9 and v[0][1]==0. for v in z['times'])
    assert abs(z['receive']-z['stop']-env['proxy']['median'])<1e-9
    qps=[1024,2560,4096,5120,5312,5344,5440,5600,6000]
    spec=['base','half_prefill','wire_floor','half_dispatch','half_device_path']
    full=[];samples=[]
    for variant in spec:
        l=copy.deepcopy(z);e=copy.deepcopy(env)
        if variant=='half_prefill':
            e['prefill']=[x*.5 for x in e['prefill']]
        if variant=='wire_floor':
            # Counterfactual direct receiver throughput, transferring all the same bytes.
            # Keep source/destination link contention, segment descriptors, DMA, scatter, unpack.
            l['share']*= (l['receive']-l['stop']) /l['send']
            l['receive']=l['send']+l['stop']
        if variant=='half_dispatch':
            for v in l['times']:v[0][0]*=.5
        if variant=='half_device_path':
            for v in l['times']:
                for t in v[1:]: t[0]*=.5;t[1]*=.5
        jobs=[m.replace(job,qps=r)for r in qps]
        res=m.batch(dst,variant,e,{job.profile:l},jobs,m.CLOCK_TEST,a.threads)
        raw=m.rows(dst/'runs'/variant/'runs.csv')
        samples.extend(dict(variant=variant,**r)for r in raw)
        for row in res:
            if variant=='base' and row['qps']==5312:
                for key in 'tps user tpot ttft e2e avg_batch rx_busy'.split():
                    assert math.isclose(row[key],selected[key],abs_tol=1e-7,rel_tol=1e-10),(row[key],selected[key])
            full.append(dict(variant=variant,**row))
        print(variant,[(r['qps'],r['passed'],round(r['user'],1),round(r['kvqueue'],2),round(r['worst95'],1)) for r in sorted(res,key=lambda x:x['qps'])],flush=True)
    group=m.grouped(samples,lambda x:(x['qps'],x['seed']))
    assert len(group)==len(qps)*10 and all(len(k)==len(spec) and len({r['arrivals']for r in k})==1 for k in group.values())
    valid=[r for r in full if r['valid']]
    m.emit(dst/'summary_all.csv',full);m.emit(dst/'accepted.csv',valid)
    params=dict(experiment='Fixed 36P + 10x22 HPP2. Only the named timing component changes.',rates=qps,clock=m.CLOCK_TEST,scenarios=spec,baseline_profile=job.profile,
        baseline_verified=True,num_replays=len(samples),dispatch_ms=z['times'][0][0][0],
        receive_full_ms=z['receive']+z['unpack'],receive_wire_only_ms=z['send']+z['stop']+z['unpack'],
        stage_card_counts=[int(t)//2 for t in z['tp'].split('/')],base_send_ms=z['send'])
    m.dump(dst/'params.json',params)
    for label in spec:
        v=max((r for r in valid if r['variant']==label),key=lambda r:r['qps'])
        print(label,'highest accepted from diagnostic grid',v['qps'],round(v['tps']),flush=True)
if __name__=='__main__':main()
