"""Join paired arrivals AFTER freezing configurations. Output rates are measured
in the simulation window, not inferred by multiplying offered QPS by 64."""
from .design import *
from itertools import product
from statistics import fmean
from .audit_inputs import check_frozen

def mean_ci(x):
    check(len(x)==10,'ten independent replay seeds required')
    return fmean(x),2.26215716*statistics.stdev(x)/(len(x)**.5)

def paired(gpu,lpu):
    x={r['seed']:r for r in gpu};y={r['seed']:r for r in lpu}
    check(len(x)==10 and set(x)==set(y),'cohort')
    check(all(all(x[i][k]==y[i][k] for k in ('qps','arrivals','trace_n','window')) for i in x),'different workloads')
    gap=max(abs(y[i]['tps']/x[i]['tps']-1.)for i in x)*100
    ok=all(v['ok'] for v in gpu+lpu) and gap<=1.
    ret=dict(paired=int(ok),gap_max_pct=gap)
    for idx,sign in [('user',1),('e2e',-1),('ttft',-1),('tps',1)]:
        v,ci=mean_ci([100*sign*(y[i][idx]/x[i][idx]-1.) for i in x])
        ret.update({idx+'_pct':v if ok else '',idx+'_ci':ci if ok else ''})
    return ret

def pareto(rows):
    out=[]
    for dev in DEVICES:
        best=-1.
        for r in sorted([r for r in rows if r['device']==dev and r['valid']],key=lambda r:(r['tps'],r['user']),reverse=True):
            if r['user']>best:
                out.append(r);best=r['user']
    return sorted(out,key=lambda r:(DEVICES.index(r['device']),r['tps']))

def join(root,stage,selection,field):
    raw=groups(data(root/'runs'/stage/'runs.csv'))
    idx={key(r):r for r in data(root/'summary'/(stage+'.csv'))}
    result={}
    for t in data(root/'selection'/(selection+'.csv')):
        k=key(t);row=idx[k].copy();row.update(stage=stage)
        check(row['n']==len(raw[k])==10,'validation count')
        result[t[field],row['device'],row['qps']]=(row,raw[k])
    return result

def compare(rows):
    pairs=[]
    fields=('config','p','d','tp','replicas','cap','policy','passed','tps','user','ttft','tpot','e2e','worst95','min_user')
    for (tr,dev,q),(l,x)in sorted(rows.items()):
        if dev=='GPU' or (tr,'GPU',q)not in rows:continue
        h,y=rows[tr,'GPU',q]
        obj=dict(track=tr,device=dev,qps=q,**paired(y,x))
        for name,r in (('gpu_',h),('hetero_',l)):
            obj.update({name+k:r[k] for k in fields})
        pairs.append(obj)
    return pairs

def maxima(rows):
    chosen=[]
    for tr,dev in sorted(set((t,d)for t,d,q in rows)):
        for rate in [0,100,250,300,400,500,800,1000]:
            valid=[r for (t,d,q),(r,x)in rows.items() if t==tr and d==dev and r['valid'] and r['min_user']>=rate]
            if valid:chosen.append(dict(track=tr,user_minimum=rate,**max(valid,key=lambda r:r['tps'])))
    return chosen

def fmtlayout(r):
    return f"{r['p']}+{r['d']}"

def output(root):
    root=Path(root);check_frozen(root/'inputs')
    target=root/'deliverables';summ=root/'summary'
    rows=join(root,'main','frozen','track')
    # The narrow capacity sweep has priority only at its new loads. Never
    # replace a failed common-grid validation by searching on the same seeds.
    edge=join(root,'edge','edge','track')
    for k,v in edge.items():rows.setdefault(k,v)
    extra=join(root,'common','common','track')
    check(not set(rows).intersection(extra),'load reassignment')
    rows.update(extra)
    rmap=join(root,'scenarios','scenarios','scenario')
    write(summ/'grid_all.csv',[dict(track=tr,**r)for (tr,d,q),(r,x)in sorted(rows.items())])
    write(summ/'scenario_all.csv',[dict(track=tr,**r)for (tr,d,q),(r,x)in sorted(rmap.items())])
    write(summ/'grid_pair.csv',pairs:=compare(rows))
    write(summ/'scenario_pair.csv',otherpairs:=compare(rmap))
    write(summ/'peaks.csv',top:=maxima(rows))
    write(summ/'scenario_peaks.csv',risk:=maxima(rmap))
    main=sorted([r for (t,d,q),(r,x)in rows.items()if t=='packed'],key=lambda r:(DEVICES.index(r['device']),r['qps']))
    front=pareto(main)
    write(summ/'frontier.csv',front)
    diagnostics=[]
    for dev in DEVICES:
        pts=[r for r in main if r['device']==dev and r['valid']]
        for a in pts:
            check(any(b['tps']>=a['tps'] and b['user']>=a['user']for b in front if b['device']==dev),'uncovered frontier')
        for a in front:
            if a['device']==dev:
                check(not any((b['user']>a['user'] and b['tps']>=a['tps']) or
                  (b['user']>=a['user'] and b['tps']>a['tps'])for b in pts),'dominated point')
        win=[p for p in pairs if p['track']=='packed' and p['device']==dev and p['paired']]
        print(dev,'pass',len(pts),'peak',[(x['qps'],round(x['tps'],1),x['config'])for x in top if x['track']=='packed' and x['user_minimum']==0 and x['device']==dev])
        if win:print('  faster,slower,tied',sum(x['user_pct']>x['user_ci']for x in win),sum(x['user_pct']<-x['user_ci']for x in win),sum(abs(x['user_pct'])<=x['user_ci']for x in win))
    def user_row(r):
        return {'设备':r['device'] if r['device']!='GPU'else '全H200','总QPS':r['qps'],'预填充卡数':r['p'],
           '解码卡数':r['d'],'每副本TP':r['tp'],'解码副本数':r['replicas'],'每副本批上限':r['cap'],
           '调度':'轮询' if r['policy'].endswith('round')else '最少未完成请求',
           '合格轮数':r['passed'],'整机输出_token每秒':round(r['tps'],4),
           '单用户速度_token每秒':round(r['user'],4),'平均首字_ms':round(r['ttft'],5),'最差轮首字P95_ms':round(r['worst95'],5),
           '平均逐token间隔_ms':round(r['tpot'],6),'平均端到端_ms':round(r['e2e'],5)}
    write(target/'帕累托前沿.csv',map(user_row,front))
    write(target/'所有负载含未通过点.csv',map(user_row,main))
    write(target/'同负载配对.csv',[{
        '总QPS':a['qps'],'预填充H200加解码H200':f"{a['gpu_p']}+{a['gpu_d']}",
        '同构TP':a['gpu_tp'],'同构副本数':a['gpu_replicas'],'同构批上限':a['gpu_cap'],
        '异构存储':a['device'],'预填充H200加解码HPP2':f"{a['hetero_p']}+{a['hetero_d']}",
        '异构TP':a['hetero_tp'],'异构副本数':a['hetero_replicas'],'异构批上限':a['hetero_cap'],
        '同构合格轮数':a['gpu_passed'],'异构合格轮数':a['hetero_passed'],'配对通过':a['paired'],
        '全H200整机输出':a['gpu_tps'],'异构整机输出':a['hetero_tps'],'每轮最大整机差百分比':a['gap_max_pct'],
        '全H200单用户速度':a['gpu_user'],'异构单用户速度':a['hetero_user'],'单用户提速百分比':a['user_pct'],
        '95区间半宽_百分点':a['user_ci'],'全H200端到端_ms':a['gpu_e2e'],'异构端到端_ms':a['hetero_e2e'],
        '端到端节省百分比':a['e2e_pct'],'端到端节省95区间半宽_百分点':a['e2e_ci']
        }for a in sorted(pairs,key=lambda o:(o['qps'],o['device']))if a['track']=='packed'])
    write(target/'同体验吞吐.csv',[{'每轮平均单用户速度下限':a['user_minimum'],**user_row(a)}for a in top if a['track']=='packed'])
    write(target/'重新选配敏感性.csv',[{'情形':{'standard':'独立复核','min_two_cards':'每副本至少2张HPP2',
        'min_four_cards':'每副本至少4张HPP2','balanced_budget':'固定8加8','plus20':'HPP2每层额外20微秒',
        'guard':'保守组合','serial':'接收全程限制解码启动和提交'}[a['track']],**user_row(a)}for a in risk if a['user_minimum']==0])
    write(target/'逐项对照.csv',[{'传输方式':'打包'if r['policy'].startswith('packed')else '分散',
         '接收策略':'异步' if 'async'in r['policy']else '接收期限制启动和提交',
         **user_row(r),'平均KV排队_ms':r['kvqueue'],'平均接收含解包_ms':r['service'],'打包_ms':r['pack'],
         '其中解包_ms':r['unpack'],'逐token带宽等待_ms':r['mem_stall'],'逐token启动与提交等待_ms':r['preblock']+r['postblock']}
         for r in data(summ/'ablation.csv')])
    counts={p.parent.name:js(p)['n'] for p in sorted((root/'runs').glob('*/stamp.json'))}
    dump(summ/'checks.json',dict(counts=counts,total=sum(counts.values()),num_paired=len([x for x in pairs if x['track']=='packed'and x['paired']]),
        main_failed=[(r['device'],r['qps'],r['passed'])for r in main if not r['valid']],
        nondominated=Counter(r['device'] for r in front),paired_seed_check=True,frontier_checked=True))
    return rows,top,pairs,rmap,risk,otherpairs

if __name__=='__main__':output(sys.argv[1])
