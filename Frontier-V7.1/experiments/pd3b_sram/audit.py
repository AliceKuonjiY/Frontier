"""Independent arithmetic, capacity, deterministic timing and workload checks."""
from .results import *
from .cost import stages
from .capacity import budget
from itertools import chain

def engines(root,z):
    env=js(root/'profiles/env.json')
    # Replay the old PD16 GPU targets with the new engine. This is never a scaled point.
    ref=list(rows(root/'checks/reference_gpu16.csv'))
    jobs=[Job(16,'GPU',r['p'],r['d']//2,r['cap'],1,int('least'in r['policy']),r['qps'])for r in ref]
    v=replay(root,'parity_PD16',env,z,jobs,(10,120,5,(601,)),4)
    errors=[]
    for row in v:
        x=next(r for r in ref if r['qps']==row['qps']and r['p']==row['p']and r['cap']==row['cap'] and row['least']==int('least'in r['policy']))
        for k in ('tokens','arrivals','tps','user','e2e','ttft','tpot'):
            errors.append(abs(row[k]-x[k]))
    require(max(errors)<.00001,'PD16 regression')
    # A one-request trace isolates the critical path. There is no batch sharing
    # or queueing, hence an independent sum over 64 traversals is exact.
    env,curves=get(root,'SRAM');curves['GPU']=z['GPU']
    targets=['GPU']
    for size in (14,16,22,24,26,28,32,48,64,128,254):
        subset=[r for r in curves.values() if r['group']==size]
        if subset:targets+=list(dict.fromkeys([subset[0]['profile'],subset[-1]['profile']]))
    test=root/'checks/single';test.mkdir(parents=True,exist_ok=True)
    exe=build(root)
    lines=[f'1 {len(targets)} {len(targets)}',textrow([env[k]for k in ('ingress','tail','close','post')]+[x for pair in zip(env['prefill'],env['handoff'])for x in pair]),'2 trace.bin']
    (test/'trace.bin').write_bytes(struct.pack('<dd',.1,5.))
    for k in targets:lines.append(profile_line(curves[k]))
    for j,k in enumerate(targets):
        g=curves[k]['group'];n=next(n for n in NUM if n>g)
        lines.append(textrow([j,j,0,n,n-g,1,1,1,0,1,0,1,1]))
    save(test/'jobs.txt','\n'.join(lines)+'\n')
    subprocess.run([str(exe),'jobs.txt','measured.csv','2'],check=True,cwd=test)
    audits=[]
    for k,v in zip(targets,rows(test/'measured.csv')):
        a=curves[k]
        step=sum(x[0] for x in a['times'][0]);extra=sum(x[1]for x in a['times'][0])
        pref=env['ingress']+env['prefill'][0]+env['handoff'][0]+a['pack']+a['read']+a['receive']+a['unpack']+env['post']
        tt=pref+step+env['tail'];end=tt+63*step+2016*extra+env['close']
        error=max(abs(tt-v['ttft']),abs(end-v['e2e']),abs(v['tpot']-step-32*extra))
        require(v['all_tokens']==64 and v['transfers']==1 and error<1e-6,'isolated service')
        audits.append(dict(profile=k,ttft_expected=tt,ttft_seen=v['ttft'],e2e_expected=end,e2e_seen=v['e2e'],max_error=error))
    require(len(audits)==len(targets),'test count');emit(root/'checks/one_request.csv',audits)
    # Deliberate burst on the smallest available GP4/8 HPP layout. Reservations
    # must stop at its hard limit. With no spill service still drains all requests.
    k=next(k for k in targets if curves[k]['group']==14)
    a=curves[k];j=Job(32,k,18,1,a['width'],1,0,120)
    burst=replay(root,'check_backpressure',env,curves,[j],(1,3,1,(8129,)),1)[0]
    require(burst['max_live']==a['slots'] and burst['max_pending']>1 and not burst['ok'],'pressure')
    return dict(gpu16_cases=len(ref),gpu16_max_error=max(errors),isolated=len(audits),
            isolated_error=max(x['max_error']for x in audits),pressure_limit=a['slots'],pressure_max=burst['max_live'],
            pressure_queued=burst['max_pending'],pressure_pass=burst['ok'])
def allocations(root,z):
    count=pages=0;profiles=set();expected={}
    for f in sorted((root/'profiles').glob('memory_*.csv')):
        import re
        for k,maps in grouped(rows(f),lambda r:r['profile']).items():
            s=z[k];require(s['external']=='none' and s['peak_mib']<=160,'external access')
            require(sum(r['cards']for r in maps)==s['group'] and sum(r['packed_mib'] for r in maps)==9,'stage sum')
            require(sum(r['kv_mib'] for r in maps)==10.125*s['slots'],'GQA history')
            require(sum(r['role']=='head'for r in maps)==1 and sum(r['role']=='input'for r in maps)==int(s['vocab']=='both'),'vocabulary')
            require([i for r in maps for i in range(r['first_layer'],r['last_layer']+1)]==list(range(1,37)),'layer allocation')
            for row in maps:
                charge=0;count+=1
                segments=list(map(int,str(row['regions_kib']).split('/')))
                require(len(segments)<=5 and all(x>0 and x<=256 and (x&(x-1))==0 for x in segments),'DM region')
                for item in row['logical_kib'].split():
                    code,bank,low,high=re.fullmatch(r'(\w+):B(\d+)\[(\d+),(\d+)\)',item).groups()
                    j=int(bank)-1;start=int(low);end=int(high)
                    require(start%4==end%4==0 and 0<=j<5 and start<end<=segments[j],'range')
                    require(j*256+start==charge,'gap or overlap')
                    charge+=end-start;pages+=(end-start)//4
                require(charge==row['used_kib_ape'] and sum(segments)/8==row['allocated_mib_die']<=160,'peak')
                require(row['overflow_bytes']==0 and row['live']==s['slots'],'overflow')
                L=row['last_layer']-row['first_layer']+1;tp=row['tp']
                require(row['kv_mib']*M==s['slots']*576*L*512,'kv')
                require(row['cards']-1+1<=8,'SL port count')
                expect=2048*(2*2048//tp+256+3*math.ceil(11008/tp/32)*32)*s['bits']//8*L
                expect+=(2048*math.ceil(151936/tp/32)*32*2 if row['role']!='body'else 0)
                expect+=L*(2*(4096+2048//tp+256)+16)+4096*(row['role']=='head')
                require(row['weight_mib']*M==expect,'weight check')
            profiles.add(k)
    require(profiles==set(z)-{'GPU'},'profile memory coverage')
    return dict(allocations=count,pages=pages,profiles=len(profiles),spill_bytes=0)
def trials(root,z):
    import re
    counts=Counter();max_live=0;cfg=set();stat=[]
    env=js(root/'profiles/env.json')
    for f in sorted((root/'runs').glob('*/stamp.json')):
        name=f.parent.name
        if not re.fullmatch(r'(?:primary|edge|match|bf16|guard|stagehost|slack|proxymean|wide\d*)_(GPU|SRAM)_\d+_(train|tune|rank|test)|(?:recheck|lower|burst|low|replica|deep|repeat|final)_(GPU|SRAM)_\d+',name):continue
        doc=js(f);logs=f.parent/'runs.csv';require(sha(logs)==doc['sha256'],'mutated log')
        design=js(f.parent/'design.json')
        require(design['source']==sha(ENGINE)and design['plan']==sha(f.parent/'jobs.txt'),'engine digest')
        require(len(design['clock'][3])==len(design['seed_hashes']),'trace count')
        num=0
        for r in rows(logs):
            x=Job.of(r);meta=z[x.profile];num+=1
            validate(r,x,meta,r['window'],env)
            if r['device']=='SRAM':
                require(meta['external']=='none'and meta['peak_mib']<=160 and r['max_live']<=meta['slots'],'SRAM job')
                cfg.add(x.profile);max_live=max(max_live,r['max_live'])
        require(num==doc['count'],'trials');counts[name.split('_')[0]]+=num
        stat.append(dict(stage=name,tests=num,seconds=doc['seconds'],log_sha256=doc['sha256'],source_sha256=design['source']))
    emit(root/'checks/replays.csv',stat)
    return dict(replays=sum(counts.values()),launches=len(stat),breakdown=counts,sram_profiles_used=len(cfg),largest_live=max_live)
def audit(root):
    z=read_meta(root)
    z0=engines(root,z);a=allocations(root,z);b=trials(root,z)
    result=dict(**a,**b,**z0)
    dump(root/'checks/verified.json',result);print(result,flush=True)
if __name__=='__main__':audit(Path(sys.argv[1]))
