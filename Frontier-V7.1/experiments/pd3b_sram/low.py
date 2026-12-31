"""Coverage control: replay every feasible even split at a common low load.
This checks admission and physical eligibility only, and is kept out of the search scores.
"""
from .search import *
LOW=(4,24,2,(11003,11027,11047))
def run_low(root,threads):
    for dev in ('GPU','SRAM'):
        env,z=get(root,dev)
        for n in NUM:
            plans=valid_profiles(env,z,n)
            name=f'low_{dev}_{n}'
            q=16
            jobs=[]
            for p,a in plans.items():
                if not a:continue
                k=max(a,key=lambda t:t[1])
                require(k[1]>=q,'low rate not supported')
                jobs.append(replace(k[0],qps=q))
            res=batch(root,name,env,z,jobs,LOW,threads)
            assert {r['p']for r in res}=={p for p,v in plans.items()if v}
            keep={r['p']:r for r in res}
            table=[]
            for p,vs in plans.items():
                v=keep.get(p,{})
                table.append(dict(device=dev,total=n,p=p,d=n-p,layouts=len(vs),qps=q,
                    profile=v.get('profile',''),replayed=v.get('n',0),passed=v.get('passed',0),
                    worst95=v.get('worst95',''),user=v.get('user',''),e2e=v.get('e2e',''),tps=v.get('tps','')))
            emit(root/'selection'/(name+'_all_splits.csv'),table)
    # Separate feasibility control for a single all-SRAM 32-HPP2 replica.
    # These runs are not used to pick the main deployment.
    env,z=get(root,'SRAM')
    keys=[k for k,v in z.items()if v['group']==32 and v['tp']=='16/16/16/16']
    require(len(keys)==3,'four blocks of eight cards')
    jobs=[Job(64,k,32,1,z[k]['width'],1,0,q) for k in keys for q in (256,320,512,640)]
    batch(root,'replica_SRAM_64',env,z,jobs,CLOCK_TEST,threads)
if __name__=='__main__':run_low(Path(sys.argv[1]),int(sys.argv[2]))
