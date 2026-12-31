"""Slow Python reference using Frontier V7.1's original event queue, not the C++ runner."""
from .runner import *
from frontier.engine.engine import Engine
from frontier.performance.kv_policy import KVPolicy
from frontier.performance.pd_steps import PDSteps

def pd_engine(tab,c,x,local=False):
    layout=Layout.parse('PD-P4TP2-D4TP2') if local else Layout('PD16',16,c.np,c.nd,2,c.tp,placement='cross')
    policy=KVPolicy(link=layout.kv_link,sender=x.sender,blocking=x.block,dispatch=x.dispatch)
    kv=tab.kv(c,x);curve,extra=tab.curve(c,x)
    if local:
        check(c.memory=='GPU' and c.tp==2 and tab.model=='3B','local H02')
        wire=tab.s['local_wire_latency_ms']+tab.m.payload()/2/(tab.s['local_wire_gbps']*125000.)
        service,source=tab.local,'Q25-local-TP2'
    else:
        wire,service,source=kv['sender_ms'],kv['service_ms'],kv['key']
        if x.sender=='serial':wire=kv['serialized_ms']
    table=PDSteps(c.memory,c.cap,tuple(tab.P),tuple(curve),extra,wire,service,source)
    return Engine(layout,kv=policy,pd_steps=table)

def verify(tab,threads=5):
    clock=Clock(0,1,1,(79,));pairs=[]
    for k,t,p in [('GPU',2,8),('DDR',16,8),('HBM',16,8),('GPU',2,6),('DDR',8,4)]:
        for a in [Param(),Param('legacy',dispatch='reserve',sender='serial'),Param('fraction',block=.3)]:
            for q in [63,505]:
                pairs.append((LayoutPD(p,t,k,32),a,q))
    rows=execute(tab,'reference',pairs,clock,min(5,threads));check(len(pairs)==len(rows),'reference plan')
    errors=[]
    u=array.array('d');u.frombytes(unit(79,1011))
    if sys.byteorder!='little':u.byteswap()
    for r,(c,x,q) in zip(rows,pairs):
        times=[t*1000/q for t in u if t*1000/q<2000];ref=pd_engine(tab,c,x)
        z=ref.run_arrival_trace([(t,i%c.np,i%c.nd)for i,t in enumerate(times)]);req=z['requests']
        digest=sum(v['first_ms']+v['last_ms']+v['kv_end_ms']+v['kv_start_ms']for v in req)
        close(r['digest'],digest,c.key)
        sub=[v for v in req if v['arrival_ms']<1.e3]
        tokens=sum(0<=s<1.e3 for v in req for s in v['tokens_ms'])
        check(tokens==r['tokens'] and len(req)==r['trace_n'],'output count')
        for k in ['ttft','tpot','e2e']:
            close(avg(sub,k),r[k],k)
            close(quantile([v[k]for v in sub],.95),r[k+'95'],k)
        if c.memory=='GPU'and tab.model=='4B'and c.tp==2 and q==63 and x.label=='base':
            svc,sig=read_services(tab.inp/'04_replica_service.csv')
            legacy=Engine(ref.layout,kv=KVPolicy('profile','cross',1.,'wire',svc,sig,'ready'))
            v=legacy._run([(t,i%c.np,i%c.nd)for i,t in enumerate(times)],arrival_trace=True)
            close(v['metrics']['tps'],z['metrics']['tps'],'stock check')
            close(v['metrics']['ttft'],z['metrics']['ttft'],'stock TTFT')
        errors.append(dict(config=c.key,mode=x.label,qps=q,requests=len(req),window_tokens=tokens,abs_tpot_error=abs(avg(sub,'tpot')-r['tpot']),abs_ttft_error=abs(avg(sub,'ttft')-r['ttft']),match=1))
    write(tab.d/'results'/tab.model/'reference/parity.csv',errors)
    print('V7 reference parity',len(errors),'max gap',max(t['abs_ttft_error']for t in errors),flush=True)
def holdout3(tab):
    # Local H02 is not used to fit the GPU graph, the dispatch residual, or KV.
    test=[r for r in data(tab.inp/'q25_service.csv')if r['run_id'].startswith('H02')and r['mode']=='baseline'and r['status']=='ok']
    check(len(test)==5 and all(r['deployment']=='PD-P4TP2-D4TP2'and r['C']==48 for r in test),'holdout')
    c=LayoutPD(8,2,'GPU',128)
    ref=pd_engine(tab,c,Param(),True)
    pred=ref.run(ref.layout.burst(48))['metrics']
    out=[]
    for raw,sim in [('output_tps','tps'),('mean_ttft_ms','ttft'),('mean_tpot_ms','tpot'),('mean_e2e_ms','e2e')]:
        y=median(test,raw)
        out.append(dict(k=sim,measured=y,predicted=pred[sim],relative_error=100*(pred[sim]/y-1)))
    print('H02 local 4P4D',out)
    write(tab.d/'results/kv/3B_holdout_local.csv',out)
if __name__=='__main__':
    tab=Tables(Path(sys.argv[1]),sys.argv[2]);verify(tab)
    if tab.model=='3B':holdout3(tab)

