"""Exhaustive independent check at the selected common load of 10 QPS per budget card.
All candidate caps on H200 and both microbatch schedules on every unpruned SRAM profile
are replayed. No test seeds from the primary trial enter this cross-check.
"""
from .tune import *
TRAIN2=(5,18,3,(9181,9199,9221))
RANK2=(8,45,4,(9241,9257,9293,9311,9323))
TEST2=(10,120,5,(9341,9391,9431,9437,9461,9491,9533,9547,9619,9629))
def broad(root,dev,n,env,z,threads,rate=10):
    q=n*rate
    tag='wide' if rate==10 else f'wide{rate}'
    name=f'{tag}_{dev}_{n}'
    plans=valid_profiles(env,z,n);jobs=set();counts=[]
    for p,choices0 in plans.items():
        count=len(jobs)
        for x,bound in choices0:
            if bound*1.02<q:continue
            for cap in ((8,16,32,64,128) if dev=='GPU' else (x.cap,)):
                a=replace(x,qps=q,cap=cap)
                if dev=='GPU' and 1.02*top(env,z['GPU'],a)<q:continue
                jobs.add(a)
                if a.replicas>1:jobs.add(replace(a,least=1))
        counts.append(dict(total=n,device=dev,p=p,d=n-p,qps=q,structures=len(choices0),screened=len(jobs)-count))
    emit(root/'selection'/(name+'_coverage.csv'),counts)
    tr=batch(root,name+'_train',env,z,jobs,TRAIN2,threads)
    options=set()
    for a in grouped(tr,lambda r:r['p']).values():options|=picks(a,1)
    # Preserve the original rank-phase decisions as anchors, never use test measurements.
    base=[r for r in rows(root/'selection'/f'primary_{dev}_{n}_frozen.csv')if r['qps']==q]
    options.update(Job.of(r)for r in base)
    selected=batch(root,name+'_rank',env,z,options,RANK2,threads)
    v=freeze(root,name,selected)
    confirm(root,name,env,z,v+base,threads,TEST2)
def go(root,threads,rates=(10,)):
    for dev in ('SRAM','GPU'):
        env,z=get(root,dev)
        for rate in rates:
            for n in NUM:broad(root,dev,n,env,z,threads,rate)
if __name__=='__main__':go(Path(sys.argv[1]),int(sys.argv[2]),tuple(map(int,sys.argv[3:])) or (10,))
