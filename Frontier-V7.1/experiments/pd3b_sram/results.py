"""Frozen objectives and paired event-replay results. Units: ms, requests/s, generated tokens/s."""
from .boundary import *
from statistics import mean,stdev
WIDES=('wide','wide4','wide16','wide20')
TEST_TAGS=('primary','edge','match','bf16','guard','stagehost','slack','proxymean',*WIDES)
SENS=('bf16','guard','stagehost','slack','proxymean')
def gain(a,b):return 100*(b/a-1)
def saving(a,b):return 100*(1-b/a)
def band(v):
    require(len(v)==10,'ten seeds')
    return 2.262157*stdev(v)/math.sqrt(10)
def read_meta(root):
    z={'GPU':js(root/'profiles/GPU.json')}
    for f in (root/'profiles').glob('candidates_*.csv'):
        z.update({r['profile']:r for r in rows(f)})
    return z
def extras(z,r):
    a=z[r['profile']]
    return dict(group=a['group'],slots=a['slots'],peak_mib=a['peak_mib'],pp=a['nstage']-(a['device']=='SRAM'),
        tp=a['tp'],layers=a['layers'],vocab=a['vocab'],external=a['external'],weight_bits=a['bits'],
        wire=a['send'],rx=a['receive'],unpack=a['unpack'],pack=a['pack'],fanout=a['stop'],rate_per_card=r['qps']/r['total'])
def join(root,z):
    info=[];selected=[];trials={}
    for tag in TEST_TAGS:
        for n in NUM:
            for dev in ('GPU','SRAM'):
                label=f'{tag}_{dev}_{n}'
                loc=root/'selection';path=loc/(label+'_test.csv')
                if not path.exists():continue
                plan=list(rows(loc/(label+'_frozen.csv')))
                data={Job.of(r):r for r in rows(path)}
                seed_rows=grouped(rows(root/'runs'/(label+'_test')/'runs.csv'),Job.of)
                for x,v in data.items():
                    require(v['n']==10 and v['valid']==(v['passed']==10),'held out')
                    tr=seed_rows[x];trials[label,x]=sorted(tr,key=lambda r:r['seed'])
                    require(len(tr)==10 and round(mean(y['user']for y in tr)-v['user'],6)==0,'trial link')
                    names=[r['goal']for r in plan if Job.of(r)==x]
                    info.append(dict(tag=tag,objective='+'.join(sorted(names)) or 'anchor',**v,**extras(z,v)))
                for r in plan:
                    x=Job.of(r)
                    if x not in data:
                        require(r['goal']=='slack','missing frozen ID')
                        continue
                    v=data[x];selected.append(dict(tag=tag,label=label,goal=r['goal'],**v,**extras(z,v)))
    return info,selected,trials
def compare(tag,goal,a,b,trial):
    u,v=trial[a['label'],Job.of(a)],trial[b['label'],Job.of(b)]
    require(len(u)==len(v)==10,'paired')
    gaps=[]
    for x,y in zip(u,v):
        require(all(x[k]==y[k] for k in ('total','qps','trace_n','arrivals','seed','window')),'not common arrivals')
        gaps.append(abs(gain(x['tps'],y['tps'])))
    ok=bool(a['valid'] and b['valid'] and max(gaps)<=1)
    d=dict(tag=tag,goal=goal,total=a['total'],qps=a['qps'],per_card=a['rate_per_card'],paired=int(ok),max_gap_pct=max(gaps))
    for k in ('user','e2e','ttft','tps','e2e95'):
        fn=gain if k in ('user','tps') else saving
        delta=[fn(x[k],y[k])for x,y in zip(u,v)]
        d[k+'_pct']=mean(delta);d[k+'_ci']=band(delta)
    for name,v0 in [('gpu',a),('sram',b)]:
        for k in ('p','d','profile','replicas','cap','lanes','least','pp','group','tp','layers','slots','peak_live','peak_mib','passed',
            'user','ttft','tpot','e2e','tps','worst95','e2e95','kvqueue','admit','avg_batch','p_busy','rx_busy','base_step','pipe_wait'):
            d[name+'_'+k]=v0[k]
    return d
def pairs(selected,trial):
    gpu={}
    for a in selected:
        if a['device']=='GPU' and a['goal']!='slack':
            key=('wide' if a['tag']in WIDES else 'main',a['goal'],a['total'],a['qps'])
            require(key not in gpu,'GPU row duplicate')
            gpu[key]=a
    res=[]
    for b in selected:
        if b['device']!='SRAM' or b['goal']=='slack':continue
        tag='primary' if b['tag']=='edge' else b['tag']
        key=('wide' if tag in WIDES else 'main',b['goal'],b['total'],b['qps'])
        if key in gpu:res.append(compare(tag,b['goal'],gpu[key],b,trial))
        else:require(b['tag']=='edge' and not b['valid'],'unpaired valid points')
    return sorted(res,key=lambda a:(a['tag'],a['goal'],a['total'],a['qps']))
def peaks(root,z,need=True):
    table=[];checks=[];best={}
    for n in NUM:
        for dev in ('GPU','SRAM'):
            tests=valid_sets(root,dev,n)
            k,high,prev=choose_peak(tests)
            file=root/'selection'/f'recheck_{dev}_{n}.csv'
            if not file.exists() and not need:continue
            conf={Job.of(r):r for r in rows(file)}
            if (root/'selection'/f'lower_{dev}_{n}.csv').exists():
                conf.update({Job.of(r):r for r in rows(root/'selection'/f'lower_{dev}_{n}.csv')})
            for r in tests:
                x=Job.of(r)
                if x not in conf:continue
                c=conf[x]
                checks.append(dict(total=n,device=dev,qps=x.qps,role='peak' if x.qps==k['qps'] else 'next' if x.qps>k['qps'] else 'lower',
                    profile=x.profile,p=x.p,d=n-x.p,replicas=x.replicas,lanes=x.lanes,cap=x.cap,least=x.least,
                    main_pass=r['passed'],long_pass=c['passed'],main_tps=r['tps'],long_tps=c['tps'],
                    main_worst=r['worst95'],long_worst=c['worst95'],ok=int(c['valid']and r['valid'])))
            common=[r for r in tests if Job.of(r) in conf and conf[Job.of(r)]['valid'] and r['valid']]
            require(common,'no common peak: '+str((n,dev)))
            v=max(common,key=lambda r:r['qps'])
            for kind,r in [('short',k),('robust',v)]:
                c=conf[Job.of(r)]
                table.append(dict(kind=kind,**r,**extras(z,r),long_pass=c['passed'],long_tps=c['tps'],long_worst=c['worst95'],long_user=c['user'],long_e2e=c['e2e']))
                best[n,dev,kind]=table[-1]
    return table,checks,best
def frontier(info):
    result=[]
    for _,a in grouped([r for r in info if r['tag']in('primary','match','edge') and r['valid']],lambda r:(r['total'],r['device'])).items():
        for k in ('user','e2e'):
            best=-float('inf')
            for v in sorted(a,key=lambda y:(-y['tps'],-y['user'] if k=='user'else y['e2e'])):
                z=v['user'] if k=='user' else -v['e2e']
                if z<=best:continue
                best=z;result.append(dict(measure=k,**v))
    return result
def system_rows(peak):
    a=[]
    for n in NUM:
        for mode in ('short','robust'):
            u,v=peak[n,'GPU',mode],peak[n,'SRAM',mode]
            out=dict(total=n,mode=mode,delta=gain(u['tps'],v['tps']),long_delta=gain(u['long_tps'],v['long_tps']))
            for label,x in [('gpu',u),('sram',v)]:
                for k in ('p','d','profile','group','replicas','cap','lanes','qps','tps','user','e2e','ttft','p_busy','rx_busy','avg_batch','kvqueue','admit','worst95','peak_live','slots','peak_mib','pp','layers','tp','long_pass','long_tps','long_worst'):
                    out[label+'_'+k]=x[k]
            a.append(out)
    return a
def report_coverage(root):
    result=[];replays=0
    for f in sorted((root/'selection').glob('*_coverage.csv')):
        tag,dev,n,_=f.stem.split('_')
        if tag not in TEST_TAGS:continue
        n=int(n);label=f.stem.replace('_coverage','')
        tab=list(rows(f));pred=grouped(tab,lambda v:(v['p'],v['qps']))
        require(len(pred)==len(tab)==(n//2-1)*len(set(v['qps']for v in tab)),'every split')
        fit='structures' if tag in WIDES else 'layouts'
        count='screened' if tag in WIDES else 'simulated'
        ni=sum(r[count]for r in tab)
        passes=[]
        for stage in ('train','tune','rank','test'):
            stamp=root/'runs'/(label+'_'+stage)/'stamp.json'
            if stamp.exists():
                stamp=js(stamp);passes.append(stamp['count'])
                if stage=='train':require(ni*len(stamp['clock'][-1])==stamp['count'],'train count')
            else:passes.append(0)
        replays+=sum(passes)
        result.append(dict(tag=tag,device=dev,total=n,qps_points=len(set(v['qps']for v in tab)),splits=n//2-1,
            feasible=len(set(v['p']for v in tab if v[fit])),screened=len(set(v['p']for v in tab if v[count])),
            configs=ni,train=passes[0],tune=passes[1],rank=passes[2],test=passes[3],replays=sum(passes)))
    return result,replays
