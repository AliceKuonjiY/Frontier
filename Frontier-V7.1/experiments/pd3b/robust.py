"""Narrow load-grid refinement, risk tests, and a fixed wiring reference.
Always preserve the prior stage, including all failed blind measurements.
"""
from .design import *
PEAK=tuple(range(1000,1106,5))+tuple(range(1500,1641,5))+tuple(range(1700,1821,5))
ALT=Clock(10,120,5,(5021,5051,5081,5113,5147,5189,5227,5273,5303,5351))
NEAR={'DDR':range(1000,1101,5),'GPU':range(1500,1641,5),'HBM':range(1700,1821,5)}
TEST_QPS=(100,300,500,900,1400,1550,1750)

def edge(m,threads):
    # Search every physically plausible candidate near each endpoint. Full
    # runs cover the boundary too, even when the training stage rejects it.
    jobs=[]
    for c,u in cases(caps=CAPS):
        lim=bounds(m,c,u)['upper']
        jobs+=[(c,u,q,'boundary')for q in NEAR[c.device] if q<=1.025*lim]
    rs=report(m,'edgecheck',run(m,'edgecheck',jobs,CHECK,threads))
    by=defaultdict(list)
    for r in rs:by[r['device'],r['qps']].append(r)
    selected=[]
    for k,group in sorted(by.items()):
        for track in ('packed','best'):
            vs=[r for r in group if track=='best' or r['policy'].startswith('packed_')]
            if not vs:continue
            # If none passed all three tuning seeds, retain the best pass
            # count and smallest worst delay as a failure/upper check.
            choose=max(vs,key=lambda r:(r['passed'],speed(r)if r['valid']else (-r['worst95'],r['user'])))
            selected.append(dict(track=track,**choose))
    write(m.folder/'selection'/'edge.csv',selected)
    report(m,'edge',run(m,'edge',[make(x) for x in selected],FULL,threads))

def reference(m,threads):
    # Single fixed P8/D8 hardware comparison, plus a second D replica
    # for HPP2. TP8 and TP16 are both checked against the same 4 GPU replicas.
    # Include round-robin and least-loaded on all devices and use a common cap.
    pts=[]
    for dev,t in [('GPU',2),('HBM',16),('DDR',16),('HBM',8),('DDR',8),('HBM',4),('DDR',4),('HBM',2),('DDR',2)]:
        for b in (32,128):
            c=Layout(8,t,dev,b)
            for routing in ('round','least'):
                u=Policy(balance=routing)
                top=bounds(m,c,u)['upper']
                for q in RATES:
                    if q<=top*1.025:
                        pts.append((c,u,q,'fixed8'))
    report(m,'fixed8',run(m,'fixed8',pts,FULL,threads))

def alternative(m,threads):
    # Mechanical alternative chosen solely on the old 45 s tuning sample:
    # end-to-end instead of TPOT. Tested only on NEW arrivals.
    rows=data(m.folder/'summary'/'tune.csv');groups0=defaultdict(list)
    for r in rows:
        if r['valid'] and r['policy'].startswith('packed_'):groups0[r['device'],r['qps']].append(r)
    choices=[min(v,key=lambda r:(r['e2e'],r['worst95'],r['config'])) for _,v in sorted(groups0.items())]
    write(m.folder/'selection'/'latency.csv',choices)
    report(m,'latency',run(m,'latency',[(*make(a)[:3],'latency')for a in choices],ALT,threads))

def stress(m,threads):
    # Freeze the tuned packed mapping and change a single quantity at a time.
    # In slow-proxy tests we intentionally retain impossible offered loads.
    chosen=data(m.folder/'selection'/'frozen.csv')
    jobs=[]
    for v in chosen:
        if v['track']!='packed' or v['qps']not in TEST_QPS:continue
        c,u,q,_=make(v)
        opt={'nominal':u,'rx_half':replace(u,overlap='half'),'rx_serial':replace(u,overlap='serial'),
             'copy_2x':replace(u,dma=2.),'fence_50us':replace(u,fence_us=50.),
             'scatter':replace(u,wire='scatter'),'scatter_no_premium':replace(u,wire='scatter',frag=0.),
             'no_ctx_correction':replace(u,context=0.)}
        if c.device!='GPU':
            opt.update({'bw50':replace(u,bw=.5),'bw100':replace(u,bw=1.),
                        'proxy_p95':replace(u,proxy='p95'),'dispatch_2x':replace(u,host=2.),
                        'fp8_vocab':replace(u,tied_bytes=1),
                        'strict':replace(u,bw=.5,overlap='half',dma=2.,proxy='p95',penalty_us=20.)})
            if q in (100,300):
                opt.update(proxy_all_mean=replace(u,proxy='mean'),host_bounce=replace(u,proxy='host'))
            for j in (5,10,20,30,40,50,60,70):
                opt['extra_us_'+str(j)]=replace(u,penalty_us=j)
        else:
            opt['strict']=replace(u,overlap='half',dma=2.)
        for tag,w in opt.items():jobs.append((c,w,q,tag))
    report(m,'stress',run(m,'stress',jobs,FULL,threads))

def main():
    m=Model(Path(sys.argv[1]));threads=int(sys.argv[3]) if len(sys.argv)>3 else 10
    for mode in sys.argv[2].split(','):
        {'edge':edge,'reference':reference,'stress':stress,'latency':alternative}[mode](m,threads)
if __name__=='__main__':main()
