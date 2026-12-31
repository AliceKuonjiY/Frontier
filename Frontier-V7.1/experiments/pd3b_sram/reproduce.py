"""Offline, deterministic reproduction. C++17 + Python 3.10+, no pip packages required."""
from .products import *
from .audit import audit,engines,allocations
from . import wide,burst,low
def init(source,folder):
    folder=folder.resolve()
    if not (folder/'inputs/manifest3b.json').exists():
        shutil.copytree(source/'inputs',folder/'inputs',dirs_exist_ok=True)
    p=folder/'checks';p.mkdir(parents=True,exist_ok=True)
    if not (p/'reference_gpu16.csv').exists():shutil.copy2(source/'checks/reference_gpu16.csv',p)
    timing(folder)
    return folder
def walkthrough(root,threads):
    prepare(root)
    z=read_meta(root);print(engines(root,z));print(allocations(root,z))
    env,allz=get(root)
    candidates=[
       Job(32,'GPU',2,15,8,1,0,320),
       Job(32,'primary_D28_PP4_B23_e6bbab8d23',4,1,23,1,0,320),
       Job(256,'GPU',16,120,8,1,0,2560),
       Job(256,'primary_D24_PP3_B14_3f6a8f30fb',16,10,14,1,1,2560)]
    a=batch(root,'example',env,allz,candidates,(10,120,5,(601,)),threads)
    for s in a:print(s['total'],s['device'],s['p'],s['d'],s['user'],s['e2e'],s['tps'],s['valid'])
def run_all(root,threads):
    from .tune import do
    prepare(root)
    for d in ('GPU','SRAM'):
        initial(root,d,NUM,threads)
        do(root,d,NUM,threads,'rank');do(root,d,NUM,threads,'test')
        test_suite(root,'edge',d,NUM,threads)
        from .boundary import main as checks
        checks(root,d,NUM,min(5,threads))
    checks(root,'match',NUM,threads)
    for tag in SENS:test_suite(root,tag,'SRAM',NUM,threads)
    wide.go(root,threads,(4,10,16,20))
    burst.run_bursts(root,threads)
    low.run_low(root,threads)
    from . import confirm as validation
    validation.run(root,threads)
    validation.draw(root)
    audit(root)
    from .report import document
    document(root)
def run_locked(source,root,threads,selection):
    # Replay the exact profiled layouts on the published traces without optimizing again.
    modes=['primary']
    if selection=='all':modes.extend(SENS)
    for tag in modes:
        prepare(root,tag);env,z=get(root,'both',tag)
        for d in sorted((source/'runs').iterdir()):
            if not (d/'design.json').exists() or not (d/'candidates.csv').exists():continue
            name=d.name
            if (name.split('_')[0] if name.split('_')[0]in SENS else 'primary')!=tag:continue
            if selection=='selected' and not (name.startswith('wide_')and name.endswith('_test')):continue
            design=js(d/'design.json')
            jobs=[Job.of(r)for r in rows(d/'candidates.csv')]
            actual=replay(root,name,env,z,jobs,design['clock'],threads)
            target=list(rows(d/'runs.csv'))
            require(len(actual)==len(target),'row count')
            for x,y in zip(actual,target):
                for k in ('total','qps','p','d','seed','profile','ok','trace_n','arrivals','all_tokens'):
                    require(x[k]==y[k],'exact replay '+k)
                for k in ('tps','user','ttft','tpot','e2e','ttft95','max_live'):
                    require(math.isclose(x[k],y[k],rel_tol=1e-9,abs_tol=1e-6),name+' '+k)
            print('MATCH',name,len(actual))
def review(source,root,threads):
    """Recompute model curves, candidate selections and summaries with the archived event logs."""
    if (root/'runs').exists():raise ValueError('review needs a clean output directory')
    shutil.copytree(source/'runs',root/'runs')
    os.environ['FRONTIER_PD3B_VERIFY_CACHE']='1'
    try:run_all(root,threads)
    finally:os.environ.pop('FRONTIER_PD3B_VERIFY_CACHE',None)
    for sub,pattern in [('profiles','*'),('summary','*.csv'),('selection','*.csv'),('deliverables','*.csv')]:
        for f in sorted((source/sub).glob(pattern)):
            if not f.is_file():continue
            require(sha(f)==sha(root/sub/f.name),'regenerated '+f.name)
    require(js(source/'checks/verified.json')==js(root/'checks/verified.json'),'conservation checks')
    print('VERIFIED: service curves, all candidate sets, objective selections, reports and audit totals')
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('mode',choices=['check','selected','all','search','review'])
    ap.add_argument('--source',type=Path,default=ROOT/'evidence')
    ap.add_argument('--output',type=Path,default=ROOT/'rerun')
    ap.add_argument('--threads',type=int,default=6)
    a=ap.parse_args()
    if a.source.resolve()==a.output.resolve():raise ValueError('choose a new output folder')
    root=init(a.source,a.output)
    if a.mode=='check':walkthrough(root,a.threads)
    elif a.mode=='search':run_all(root,a.threads)
    elif a.mode=='review':review(a.source,root,a.threads)
    else:run_locked(a.source,root,a.threads,a.mode)
