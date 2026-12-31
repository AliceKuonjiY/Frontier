"""Independent 360-second tests of both neighbors and public pairing at SRAM capacity."""
from .extended import *
def valid_sets(folder,dev,n,tags=('primary','edge')):
    result=[]
    for tag in tags:
        label=f'{tag}_{dev}_{n}'
        root=folder/'selection'
        plan=grouped(rows(root/(label+'_frozen.csv')),Job.of)
        for src in rows(root/(label+'_test.csv')):
            key=Job.of(src)
            selected=plan[key]
            obj='+'.join(sorted(y['goal'] for y in selected))
            result.append(dict(label=label,objective=obj,rawworst=selected[0]['worst95'],**src))
    return result
def choose_peak(group):
    passed=[x for x in group if x['valid']]
    require(passed,'no passed deployments')
    peak=min(passed,key=lambda z:(-z['qps'],z['rawworst'],z['e2e']))
    above=[z for z in group if z['qps']>peak['qps']]
    below=[z for z in passed if z['qps']<peak['qps']]
    return peak,min(above,key=lambda z:(z['qps'],z['rawworst']))if above else None,min(below,key=lambda z:(-z['qps'],z['rawworst']))if below else None
def knee(root,dev,n,threads,env,z):
    main=valid_sets(root,dev,n)
    peak,bad,prior=choose_peak(main)
    pts=[Job.of(v)for v in [peak,bad,prior] if v]
    name=f'recheck_{dev}_{n}'
    emit(root/'selection'/(name+'_plan.csv'),[dict(role=role,**v) for role,v in [('peak',peak),('next',bad),('prior',prior)]if v])
    print(name,'peak QPS',peak['qps'],'adjacent',[x.qps for x in pts],flush=True)
    return batch(root,name,env,z,pts,(20,360,10,LONG),threads)
def match_rates(root,n,threads,env,z):
    name=f'match_GPU_{n}'
    edge=valid_sets(root,'SRAM',n,['edge'])
    shared=sorted({r['qps']for r in edge if r['valid']}-set(levels(n)))
    if not shared:return
    screen(root,env,z,n,'GPU',shared,threads,name)
    freeze0=shortlist(root,name,env,z,threads)
    confirm(root,name,env,z,freeze0,threads)
def main(root,what,nums,threads):
    env,z=get(root,'GPU' if what=='match'else what)
    for n in nums:
        if what=='match':match_rates(root,n,threads,env,z)
        else:knee(root,what,n,threads,env,z)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('root',type=Path)
    ap.add_argument('steps',nargs='+',choices=['SRAM','GPU','match'])
    ap.add_argument('--scale',type=int,nargs='+',default=NUM);ap.add_argument('--threads',type=int,default=4)
    args=ap.parse_args()
    for step in args.steps:main(args.root,step,args.scale,args.threads)
