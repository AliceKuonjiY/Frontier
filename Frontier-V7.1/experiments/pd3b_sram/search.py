"""Enumerate every even P count. Screen shapes, replay and freeze before held-out validation."""
from .common import *
from functools import lru_cache
import argparse
RATES=(.5,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,28,30,32,
       36,40,48,56,64,72,80,88,92,94,96,98,100,102,104,106,108)
def levels(total):return sorted(set([int(total*r)for r in RATES]+[100,300,900]))
def valid_profiles(env,z,total):
    limits={}
    for k,a in z.items():
        for lanes in ([1] if k=='GPU' or a['width']==1 else [1,2]):
            cap=a['width'] if lanes==1 else (a['width']+1)//2
            limits[k,lanes]=(cap,*bounds(env,a,cap,lanes))
    valid={p:[]for p in range(2,total,2)}
    for p in valid:
        d=total-p
        for (k,lanes),(cap,pr,dr,fr) in limits.items():
            a=z[k]
            if d%a['group']:continue
            n=d//a['group']
            bound=min(pr*(p//2),dr*n,fr*math.ceil(p/4),fr*(n if k!='GPU'else math.ceil(n/2)))
            valid[p].append((Job(total,k,p,n,cap,lanes,0,0),bound))
    return valid
def status(valid,q,total,dev):
    result=[]
    for p,vs in valid.items():
        upper=max([v for _,v in vs]or[0])
        result.append(dict(total=total,device=dev,qps=q,p=p,d=total-p,layouts=len(vs),
             upper_qps=upper,eligible=sum(q<=1.02*v for _,v in vs),
             reason='memory_or_layout' if not vs else 'rate_bound' if q>1.02*upper else 'screen'))
    return result
def choices(profs,vs,q):
    # Every feasible split competes. Large inner design spaces are pre-ranked by
    # speed, headroom, and near-saturation step time before the queue simulation.
    ok=[(replace(x,qps=q),v)for x,v in vs if q<=v*1.02]
    if not ok:return []
    if ok[0][0].profile=='GPU':
        return [replace(ok[0][0],least=k)for k in (0,1)]
    def scores(item):
        x,upper=item;z=profs[x.profile];t=z['costhint'][min(len(z['costhint'])-1,max(0,round(q/x.replicas/5)))]
        rho=q/upper
        return t,rho,z['receive']+z['unpack'],x
    a=sorted((scores(it)for it in ok))
    # Always cover the single-step minimum, the largest relaxed capacity,
    # and a balanced projected latency. Keep both pipeline depths.
    out=[a[0][-1],min(a,key=lambda r:(r[1],r[0]))[-1],
         min(a,key=lambda r:r[0]+.04*r[2]+.12*max(0,r[1]-.65))[-1]]
    for lanes in (1,2):
        y=[r for r in a if r[-1].lanes==lanes]
        if y:out.append(min(y,key=lambda r:r[0]+.18*r[1])[-1])
    return sorted({replace(x,least=route)for x in out for route in ((0,1) if x.replicas>1 else (0,))})
def screen(root,env,z,total,dev,qps,threads,label):
    valid=valid_profiles(env,z,total);audit=[];jobs=[]
    for q in qps:
        stat=status(valid,q,total,dev)
        for r in stat:
            new=choices(z,valid[r['p']],q)
            r['simulated']=len(new)
            require(bool(new)==bool(r['eligible']),'split completeness')
            jobs.extend(new)
        audit.extend(stat)
    name=label+'_train'
    emit(root/'selection'/(label+'_coverage.csv'),audit)
    if not jobs:return []
    seconds={32:8,64:6,128:4,256:3}[total]
    return batch(root,name,env,z,jobs,(2,seconds,1,FIRST),threads)
def initial(root,dev,scale,threads,mode='primary'):
    env,z=get(root,dev,mode)
    for n in scale:
        screen(root,env,z,n,dev,levels(n),threads,f'{mode}_{dev}_{n}')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('dev',choices=['GPU','SRAM'])
    p.add_argument('--scale',type=int,nargs='+',default=NUM);p.add_argument('--threads',type=int,default=12)
    args=p.parse_args()
    initial(args.root,args.dev,args.scale,args.threads)
