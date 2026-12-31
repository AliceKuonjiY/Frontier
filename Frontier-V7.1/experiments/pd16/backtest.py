"""A local test of 4B KV calibration, never a 16 GPU or HPP2 validation."""
from .io_tools import *
from frontier.performance.kv_policy import KVPolicy,read_services
from frontier.engine.engine import Layout,Engine
def run(d):
    inp=d/'inputs';out=d/'results/kv'
    svc,sig=read_services(inp/'04_replica_service.csv')
    rlist=data(inp/'02_service_runs.csv')
    box=[]
    for r in rlist:
        if r['trace_level']!='baseline' or r['status']!='ok':continue
        assert r['case_id'] in ('K01','K02','K03','K04','K05')
        l=Layout.parse(f"PD-P4TP{r['p_tp']}-D4TP{r['d_tp']}")
        for cfg in ('legacy','profile_reserved','ready_wire','ready_no_block'):
            new=cfg!='legacy'
            mode=KVPolicy('profile' if new else 'trace',r['link'],float(cfg!='ready_no_block'),
                     'wire' if 'ready' in cfg else 'serial',svc if new else (),sig if new else '',
                     'ready' if 'ready' in cfg else 'reserve')
            e=Engine(l,kv=mode,keep_details=True)
            y=e.run(l.burst(r['batch']));pr=e.performance.kv_report()
            row=dict(case=r['case_id'],env=r['env_id'],batch=r['batch'],model=cfg,service=pr['effective_service_ms'],sender=pr['sender_ms'])
            for k,u in [('tps','tps'),('ttft','ttft_ms'),('tpot','tpot_ms')]:
                row[k+'_ref']=r[u];row[k+'_pred']=y['metrics'][k];row[k+'_error_pct']=100*(y['metrics'][k]/r[u]-1)
            box.append(row)
    check(len(box)==20,'calibration set incomplete')
    write(out/'4B_backtest.csv',box)
    for x in box:
        if x['model']in ('legacy','ready_wire'):print(x['case'],x['model'],*[round(x[k+'_error_pct'],2) for k in ['tps','ttft','tpot']])
    avgs=[]
    for model in sorted(set(x['model']for x in box)):
        rows=[x for x in box if x['model']==model]
        avgs.append(dict(model=model,**{k+'_mape':stats.fmean(abs(x[k+'_error_pct'])for x in rows) for k in ['tps','ttft','tpot']}))
    write(out/'4B_errors.csv',avgs);print(avgs)
    # Cross-check all rank records again using interval coverage from a sweep of signed endpoints.
    alltimes=defaultdict(lambda:defaultdict(list))
    for x in data(inp/'trace_by_rank.csv'):
        alltimes[x['run'],x['rep']][x['request']].append((x['start_ns'],x['end_ns']))
    cnt=0
    for r in data(inp/'kv_rebuilt.csv'):
        v=alltimes[r['run'],r['rep']];edges=[]
        for g in v.values():edges.extend([(min(y[0]for y in g),1),(max(y[1]for y in g),-1)])
        prev=0;s=0;total=0
        for t,delta in sorted(edges):
            if s:total+=t-prev
            s+=delta;prev=t
        check(not s and len(v)==r['requests'],'replica union')
        close(total/1e6/len(v),r['service_ms'],r['run']);cnt+=1
    print('Sweep matched all',cnt,'rows')
if __name__=='__main__':run(Path(sys.argv[1]))

