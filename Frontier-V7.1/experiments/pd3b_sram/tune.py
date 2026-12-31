from .search import *
def key(r,obj):
    # All successful seeds first. Avoid overfitting differences below 0.01%.
    X=Job.of(r)
    if obj=='fast':target=(-round(r['user'],2),r['e2e'])
    elif obj=='lat':target=(round(r['e2e'],3),-r['user'])
    else:target=(r['worst95'],r['e2e'])
    return (-r['valid'],-r['passed'],-r['stable'],0 if r['valid'] else r['worst95'],*target,X)
def picks(a,n,distinct_p=False):
    out=set()
    for goal,count in [('fast',n),('lat',n),('slack',1)]:
        used=set()
        for r in sorted(a,key=lambda r:key(r,goal)):
            x=Job.of(r)
            mark=x.p if distinct_p else x
            if mark not in used:
                out.add(x);used.add(mark)
                if len(used)>=count:break
    return out
def refine(env,z,v,phase):
    found=set()
    for q,a in grouped(v,lambda r:r['qps']).items():
        if phase=='tune':
            best=picks(a,3,True)|picks(a,2)
            for x in best:
                found.add(x)
                if x.replicas>1:found.add(replace(x,least=1-x.least))
                if x.profile=='GPU':
                    # Cover lower batch ceilings when supportable. For caps well above current
                    # occupancy the trace is identical until first contact with that ceiling.
                    for cap in (8,16,32,64):
                        y=replace(x,cap=cap)
                        if q>1.02*top(env,z['GPU'],y):continue
                        found.add(y)
                        break
                else:
                    # Include both one outstanding batch and two staggered microbatches.
                    b=z[x.profile]['width']
                    if b>=2:found.add(replace(x,cap=(b+1)//2 if x.lanes==1 else b,lanes=3-x.lanes))
        elif phase=='rank':found |= picks(a,2)
        else:raise ValueError(phase)
    return sorted(found)
def freeze(root,label,v):
    out=[]
    for q,a in sorted(grouped(v,lambda r:r['qps']).items()):
        for goal in ('fast','lat','slack'):
            r=min(a,key=lambda r:key(r,goal))
            out.append(dict(goal=goal,**r))
    if out:emit(root/'selection'/(label+'_frozen.csv'),out)
    return out
def shortlist(root,label,env,z,threads,upto='rank'):
    fn=root/'selection'/(label+'_train.csv')
    if not fn.exists():return []
    values=list(rows(fn))
    n=values[0]['total']
    jobs=refine(env,z,values,'tune')
    values=batch(root,label+'_tune',env,z,jobs,(4,{32:20,64:18,128:14,256:12}[n],2,SECOND),threads)
    if upto=='tune':return values
    jobs=refine(env,z,values,'rank')
    values=batch(root,label+'_rank',env,z,jobs,(6,{32:45,64:40,128:34,256:30}[n],3,THIRD),threads)
    return freeze(root,label,values)
def confirm(root,label,env,z,frozen,threads,clock=CLOCK_TEST,phase='test'):
    if not frozen:return []
    # The slack candidate acts as a separate capacity objective near the saturation edge.
    ceiling=max(r['qps']for r in frozen)
    jobs={Job.of(r)for r in frozen if r['goal']!='slack' or r['qps']>=.88*ceiling}
    return batch(root,label+'_'+phase,env,z,jobs,clock,threads)
def do(root,dev,scale,threads,upto):
    env,z=get(root,dev)
    for n in scale:
        label=f'primary_{dev}_{n}'
        if upto=='test':
            v=list(rows(root/'selection'/(label+'_frozen.csv')))
            confirm(root,label,env,z,v,threads)
        else:shortlist(root,label,env,z,threads,upto)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('dev',choices=['GPU','SRAM'])
    p.add_argument('--scale',type=int,nargs='+',default=NUM);p.add_argument('--threads',type=int,default=12)
    p.add_argument('--upto',choices=['tune','rank','test'],default='rank')
    args=p.parse_args()
    do(args.root,args.dev,args.scale,args.threads,args.upto)
