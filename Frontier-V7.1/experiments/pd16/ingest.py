"""Import only named data entries. No code or instructions in the input zip are run."""
from .io_tools import *
import io,zipfile
from frontier.performance.kv_policy import read_services

K='01_KV通信专项/'
Q='02_Qwen2.5-3B换模/'
X='delta_kv_proxy/qwen3-4b-pd-{}rank-delta/'
KV='network/h200_prefill_to_hpp2_decode/kv_cache_transfer_lut.csv'
ATT='compute/hpp2/Qwen3-4B/attention_kernel_only.csv'
LIN='compute/hpp2/Qwen3-4B/linear_op_kernel_only.csv'
def duration_union(v):
    total=0;end=0
    for a,b in sorted(v):
        check(0<a<b,'clock order')
        total+=max(0,b-max(a,end));end=max(b,end)
    return total*1.e-6
def rebuild(blob,run,nr,batch,payload,model):
    arrivals,ends,derived={},{},{}
    for l in blob.splitlines():
        if not l:continue
        x=json.loads(l)
        if x.get('role')!='d':continue
        check(x['run_id']==run and x['clock_domain']=='node_local_monotonic',run)
        if x['event']=='kv_pull_start':
            for item in x['items']:
                key=x['replica_id'],item['request_id'],x['tp_rank']
                check(key not in arrivals,('duplicate submit',key))
                check(item['kv_bytes_per_rank_derived']==payload//nr,(run,'wire bytes'))
                arrivals[key]=(x['ts_ns'],x['node_id'])
        if x['event']=='kv_finished':
            for item in x.get('finished_recving') or []:
                key=x['replica_id'],item,x['tp_rank']
                check(key not in ends,('duplicate completion',key))
                ends[key]=(x['ts_ns'],x['node_id'])
        if x['event']=='kv_handoff_derived':
            key=x['replica_id'],x['request_id']
            check(key not in derived and len(x['per_rank'])==nr,(run,key))
            derived[key]=x
    check(len(derived)==batch and len(arrivals)==len(ends)==batch*nr and set(arrivals)==set(ends),(run,batch,nr,len(derived),len(arrivals),len(ends)))
    spans=defaultdict(list);clocks=defaultdict(set);raw_rows=[]
    for (rep,req),e in derived.items():
        check(sorted(v['tp_rank']for v in e['per_rank'])==list(range(nr)),(run,req,'ranks'))
        rec=[]
        for v in e['per_rank']:
            k=rep,req,v['tp_rank'];a,m=arrivals[k];b,n=ends[k]
            check(m==n==v['node_id']==e['node_id'] and a==v['pull_submit_ns'] and b==v['recv_done_ns'],(run,req,'derived mismatch'))
            check(v['clock_synced'] and v['clock_aligned'] and b>a,(run,req,'clock'))
            clocks[rep].add((m,v['clock_id']));rec.append((a,b))
            raw_rows.append(dict(model=model,run=run,rep=rep,request=req,rank=k[-1],bytes_per_rank=payload//nr,start_ns=a,end_ns=b))
        a=min(r[0]for r in rec);b=max(r[1]for r in rec)
        check(a==e['pull_submit_ns'] and b==e['recv_done_ns'],(run,req,'union'))
        spans[rep].append((a,b))
    out=[]
    for rep,v in sorted(spans.items()):
        check(len(clocks[rep])==1,(rep,'different clocks'))
        u=duration_union(v);out.append(dict(model=model,run=run,batch=batch,rep=rep,requests=len(v),ranks=nr,union_ms=u,service_ms=u/len(v)))
    return out,raw_rows

def import_package(archive,dest):
    dest=Path(dest);dest.mkdir(exist_ok=True,parents=True)
    z=zipfile.ZipFile(archive);check(z.testzip() is None,'archive integrity')
    check(len(set(z.namelist()))==len(z.namelist()),'ambiguous archive')
    manifest={}
    def get(k):
        b=z.read(k);manifest[k]=hashlib.sha256(b).hexdigest();return b
    def take(k,n):
        target=dest/n;target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes(get(k));return read(target)if str(n).endswith('.csv') else None
    for name in ['02_service_runs.csv','03_microbench.csv','04_derived.csv','04_replica_service.csv']:
        take(K+name,name)
    for name,alias in [('01_模型与环境.csv','q25_models.csv'),('03_H200算子与整图.csv','q25_gpu.csv'),
                       ('04_服务校准计划.csv','q25_service.csv'),('probes/attention_kernel_only.csv','q25_attn.csv'),
                       ('probes/linear_op_kernel_only.csv','q25_linear.csv'),('probes/extra/hf_config.json','q25_config.json')]:
        take(Q+name,alias)
    services,sig=read_services(dest/'04_replica_service.csv')
    check(len(services)==3 and sum(s.replicas_observed for s in services)==30,'04 completeness')
    backfill=data(dest/'04_replica_service.csv')
    base={(x['run_id'],x['replica_id']):x for x in backfill if x['status']=='ok'}
    other={(x['run_id'],x['replica_id']):x for x in data(dest/'04_derived.csv')}
    check(len(base)==len(other)==30,'04 rows')
    rounded=[];spans=[]
    for r in data(dest/'02_service_runs.csv'):
        if (r['split'],r['trace_level'],r['status'])!=('calibration','light','ok'):continue
        run=r['run_id']
        obs,raw=rebuild(get(K+'runs/'+run+'/kv_transfer_events.jsonl'),run,r['d_tp'],r['batch'],75497472,'4B')
        for y in obs:
            for a in [base,other]:
                row=a[run,y['rep']]
                check(y['requests']==row['requests'] and row['blocked_ms']==row['overlap_ms']=='',run)
                close(y['service_ms'],row['service_ms'],run,1.e-8)
                close(y['union_ms'],row['kv_union_ms'],run,1.e-8)
        rounded.extend(obs);spans.extend(raw)
    check(len(rounded)==30,'roundtrip')
    for r in data(dest/'q25_service.csv'):
        if not (r['purpose']=='cal_local' and r['mode']=='light' and r['status']=='ok'and r['deployment']=='PD-P4TP2-D4TP2'):continue
        run=r['run_id'];check(run[:3] in ['A01','A02','A03','A04'],'holdout leakage')
        obs,raw=rebuild(get(Q+'Q25/'+run+'/kv_transfer_events.jsonl'),run,2,r['C'],18874368,'3B')
        rounded.extend(obs);spans.extend(raw)
    check(len(rounded)==51,'3B light coverage')
    write(dest/'trace_by_rank.csv',spans);write(dest/'kv_rebuilt.csv',rounded)
    proxy=[];samp=[];coverage=[]
    for tp in [16,32]:
        pref=X.format(tp)
        nest=zipfile.ZipFile(io.BytesIO(get(pref[:-1]+'_kv_proxy_filled.zip')))
        for f in (ATT,LIN,KV):
            check(get(pref+f)==nest.read(pref.split('/',1)[1]+f),'inner/outer mismatch')
        ar=take(pref+ATT,f'lpu4_attn_tp{tp}.csv')
        li=take(pref+LIN,f'lpu4_linear_tp{tp}.csv')
        nt=take(pref+KV,f'proxy_tp{tp}.csv')
        for rows,ops in [(ar,['attn_decode','attn_kv_cache_save']),(li,['attn_pre_proj','attn_post_proj','attn_rope','mlp_up_proj','mlp_down_proj'])]:
            for op in ops:
                vals=[r['time_stats.'+op+'.median']for r in rows if r['time_stats.'+op+'.median'].strip()]
                coverage.append(dict(tp_pack=tp,operator=op,rows=len(rows),filled=len(vals),estimated_sol=sum(r.get(op+'_median_source')=='estimated_sol'for r in rows)))
        for route in ('Direct','HostBounce'):
            y=json.loads(get('delta_kv_proxy/raw/kvproxy_%drank_%s.json'%(tp,route)))
            check(y['meta']['repeats']==20 and not y['meta']['smoke'],route)
            for r in nt:
                if not r['link_type'].endswith('_'+route):continue
                n=int(r['num_tokens']);v=[s for s in y['per_sample']if s['num_tokens']==n and not s['warmup']]
                check(len(v)==20 and all(s['checksum_all_ok'] and s['kv_cache_bytes']==147456*n for s in v),route)
                for s in v:
                    close(s['elapsed_ms'],max(s['elapsed_ms_sender0'],s['elapsed_ms_sender1']))
                    samp.append(dict(tp=tp,route=route,tokens=n,repeat=s['repeat'],ms=s['elapsed_ms'],barrier_ms=s['baseline_ms'],replication_ms=s['replicate_ms_max']))
                md=median(v,'elapsed_ms')
                close(md,float(r['time_stats.kv_cache_transfer.median']),route,5.1e-7)
                proxy.append(dict(tp=tp,route=route,tokens=n,logical_B=147456*n,median_ms=md,min_ms=min(s['elapsed_ms']for s in v),max_ms=max(s['elapsed_ms']for s in v),replication_ms=median(v,'replicate_ms_max'),samples=len(v)))
    check(len(proxy)==40 and len(samp)==800,'proxy completeness')
    write(dest/'proxy_rebuilt.csv',proxy);write(dest/'proxy_samples.csv',samp);write(dest/'operator_coverage.csv',coverage)
    audit=dict(archive_sha256=sha(archive),sources=manifest,services=[asdict(v)for v in services],service_fingerprint=sig,derived_records=len(rounded),rank_records=len(spans),proxy_samples=len(samp))
    dump(dest/'input_audit.json',audit)
    print('Verified',len(spans),'rank intervals,',len(rounded),'replica rows,',len(samp),'proxy measurements',flush=True)
    print(audit['services']);print('3B local',stats.median([y['service_ms']for y in rounded if y['model']=='3B']))
if __name__=='__main__':import_package(sys.argv[1],sys.argv[2])

