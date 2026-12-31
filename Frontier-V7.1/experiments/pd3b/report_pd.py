"""Analyze only the free-split experiments. Locked policy and held-out arrival pairs."""
from .allpd import *
from statistics import fmean,stdev
from .audit_inputs import check_frozen

NAMES={'GPU':'全 H200','HBM':'H200 + HPP2 HBM','DDR':'H200 + HPP2 DDR'}
TRACK={PRIMARY:'打包、异步、多副本可选','scatter_serial':'分散、接收期限制解码','scatter_async':'分散、异步',
 'packed_serial':'打包、接收期限制解码','one_replica':'只允许单副本','two_cards':'每副本至少 2 张 HPP2',
 'four_cards':'每副本至少 4 张 HPP2','e2e':'最小化端到端耗时',
 'half':'接收后半程限制解码','copy_2x':'打包和解包耗时翻倍','fence_50us':'同步 50 微秒',
 'scatter_no_premium':'分散、异步且免除额外开销','bw50':'片外带宽利用率 50%','bw100':'片外带宽利用率 100%',
 'proxy_p95':'传输取代理 P95','proxy_mean':'传输取含离群点均值','host_bounce':'经主机中转',
 'extra10':'HPP2 每层多 10 微秒','extra20':'HPP2 每层多 20 微秒','dispatch_2x':'HPP2 调度时间翻倍',
 'fp8_vocab':'词表改用 FP8','no_ctx_correction':'H200 固定 512 历史','guard':'保守组合'}
def paired(gpu,lpu):
    a={r['seed']:r for r in gpu};b={r['seed']:r for r in lpu}
    check(len(a)==10 and set(a)==set(b),'unmatched seeds')
    check(all(all(a[i][k]==b[i][k] for k in ('qps','arrivals','trace_n','window'))for i in a),'unmatched arrivals')
    gap=100*max(abs(b[i]['tps']/a[i]['tps']-1) for i in a)
    ok=all(r['ok'] for r in gpu+lpu) and gap<=1
    out=dict(paired=int(ok),gap_max_pct=gap)
    for k,direction in [('user',1),('e2e',-1),('ttft',-1),('tps',1)]:
        values=[100*direction*(b[i][k]/a[i][k]-1) for i in a]
        out[k+'_pct']=fmean(values) if ok else ''
        out[k+'_ci']=2.26215716*stdev(values)/math.sqrt(10)if ok else ''
    return out

def frontier(rows):
    chosen=[]
    for dev in DEVICES:
        vals=sorted([r for r in rows if r['device']==dev and r['valid']],key=lambda r:(r['tps'],r['user']),reverse=True)
        peak=-1.
        for r in vals:
            if r['user']>peak:chosen.append(r);peak=r['user']
    for v in rows:
        if not v['valid']:continue
        check(any(a['device']==v['device'] and a['tps']>=v['tps'] and a['user']>=v['user'] for a in chosen),'missing point')
    for a in chosen:
        check(not any(v['valid'] and v['device']==a['device'] and
        ((v['tps']>a['tps'] and v['user']>=a['user'])or(v['user']>a['user']and v['tps']>=a['tps']))for v in rows),'dominated point')
    return sorted(chosen,key=lambda r:(DEVICES.index(r['device']),r['tps']))

def peaks(rows):
    out=[]
    for (track,d),v in sorted(by(rows,lambda r:(r['track'],r['device'])).items()):
        for floor in (0,100,200,250,300,400,500,800,1000):
            eligible=[r for r in v if r['valid']and r['min_user']>=floor]
            if eligible:out.append(dict(user_minimum=floor,**max(eligible,key=lambda r:r['tps'])))
    return out

def fallback(d,obj):
    if d=='GPU':
        if obj in SAME_GPU or obj in ('one_replica','two_cards','four_cards'):return PRIMARY
        if obj=='scatter_no_premium':return 'scatter_async'
    elif obj=='no_ctx_correction':return PRIMARY
    return obj

def fmtrow(a):
    return {'方案':NAMES[a['device']],'总QPS':a['qps'],'预填充卡数':a['p'],'解码卡数':a['d'],
      '每解码副本卡数':a['d']//a['replicas'],'解码副本数':a['replicas'],'解码TP':a['tp'],'解码批上限':a['cap'],
      '调度':'轮询'if a['policy'].endswith('round')else '未完成数最少','通过轮数':a['passed'],'验证轮数':a['n'],
      '整机输出_token每秒':round(a['tps'],4),'单用户速度_token每秒':round(a['user'],4),
      '平均首字_ms':round(a['ttft'],5),'最差轮首字P95_ms':round(a['worst95'],5),
      '平均逐token间隔_ms':round(a['tpot'],6),'平均端到端_ms':round(a['e2e'],5),
      '平均KV等待_ms':round(a['kvqueue'],5),'平均接收含解包_ms':round(a['service'],6)}
def userpair(a):
    return {'条件':TRACK[a['track']],'总QPS':a['qps'],'异构存储':a['device'],
       '全H200预填充加解码':f"{a['gpu_p']}+{a['gpu_d']}",'同构副本数':a['gpu_replicas'],'同构批上限':a['gpu_cap'],
       '异构预填充H200加解码HPP2':f"{a['hetero_p']}+{a['hetero_d']}",'异构单副本卡数':a['hetero_d']//a['hetero_replicas'],
       '异构副本数':a['hetero_replicas'],'异构批上限':a['hetero_cap'],
       '同构合格轮数':a['gpu_passed'],'异构合格轮数':a['hetero_passed'],'配对通过':a['paired'],
       '全H200整机输出':a['gpu_tps'],'异构整机输出':a['hetero_tps'],'最大整机差百分比':a['gap_max_pct'],
       '全H200单用户速度':a['gpu_user'],'异构单用户速度':a['hetero_user'],'单用户提速百分比':a['user_pct'],
       '提速95区间半宽_百分点':a['user_ci'],'全H200端到端_ms':a['gpu_e2e'],'异构端到端_ms':a['hetero_e2e'],
       '端到端节省百分比':a['e2e_pct'],'节省95区间半宽_百分点':a['e2e_ci']}
def create(m,labels=('grid','controls','risk')):
    root=m.folder; summary=root/'summary';target=root/'deliverables'
    tests={};raw={};byname={}
    for label in labels:
        vals=selected(m,label);tests.update(vals)
        raw.update(by(data(root/'runs'/(label+'_test')/'runs.csv'),key))
        for t,d,q in vals:byname.setdefault(t,set()).add(q)
    pairs=[]
    fields=('config','p','d','tp','replicas','cap','policy','passed','tps','user','ttft','tpot','e2e','worst95','min_user')
    for tag,qs in byname.items():
        for q in sorted(qs):
            for dev in ('DDR','HBM'):
                if tag=='one_replica':continue
                g=tests.get((fallback('GPU',tag),'GPU',q))
                l=tests.get((fallback(dev,tag),dev,q))
                if not g or not l:continue
                r=dict(track=tag,device=dev,qps=q,**paired(raw[key(g)],raw[key(l)]))
                for name,s in (('gpu_',g),('hetero_',l)):r.update({name+u:s[u]for u in fields})
                pairs.append(r)
    table=sorted(tests.values(),key=lambda r:(r['track'],DEVICES.index(r['device']),r['qps']))
    nominal=[a for a in table if a['track']==PRIMARY]
    matches=[p for p in pairs if p['track']==PRIMARY]
    top=peaks(table)
    pareto=frontier(nominal)
    write(summary/'all_selected.csv',table)
    write(summary/'all_pairs.csv',pairs)
    write(summary/'peaks.csv',top)
    write(summary/'frontier.csv',pareto)
    write(target/'帕累托前沿.csv',map(fmtrow,pareto))
    write(target/'主实验含未通过点.csv',map(fmtrow,nominal))
    write(target/'同负载配对.csv',map(userpair,matches))
    write(target/'同体验吞吐.csv',[{'每轮平均单用户速度下限':a['user_minimum'],**fmtrow(a)}for a in top if a['track']==PRIMARY])
    write(target/'端到端优先配对.csv',[userpair(p)for p in pairs if p['track']=='e2e'])
    write(target/'每副本卡数限制.csv',[{'搜索条件':TRACK[a['track']],**fmtrow(a)}for a in table
        if a['track']in ('two_cards','four_cards','one_replica')])
    if 'controls'in labels:
        write(target/'逐项对照.csv',[{'搜索条件':TRACK[a['track']],**fmtrow(a)}for a in sorted(table,key=lambda p:(p['qps'],p['device'],p['track']))
          if a['qps']in CONTROL and a['track']in (PRIMARY,'one_replica',*ABL)])
    if 'risk'in labels:
        write(target/'重选配比敏感性.csv',[userpair(r)for r in pairs if r['track']in (PRIMARY,*PERT)and r['qps'] in RISK])
        write(target/'敏感性全部验证点.csv',[{'搜索条件':TRACK[a['track']],**fmtrow(a)}for a in table
          if a['track']in (PRIMARY,*PERT) and a['qps']in RISK])
    if (summary/'grid_long.csv').exists():
        write(target/'长窗口复核.csv',[fmtrow(a)for a in data(summary/'grid_long.csv')])
    for dev in DEVICES:
        p=next(r for r in top if r['track']==PRIMARY and r['device']==dev and not r['user_minimum'])
        print(dev,'pass',sum(r['valid']for r in nominal if r['device']==dev),'front',sum(r['device']==dev for r in pareto),
            'peak',p['qps'],round(p['tps'],2),p['config'],p['policy'])
        if dev!='GPU':
            match=[r for r in matches if r['device']==dev and r['paired']]
            print('paired',len(match),'wins',sum(r['user_pct']>r['user_ci']for r in match),
                'losses',sum(r['user_pct']<-r['user_ci']for r in match))
    return tests,top,pairs

def split_evidence(m,label):
    # One row for EVERY P/D. Distinguish model-bound witnesses, failed trials,
    # viable alternatives, and the choice selected before the ten final seeds.
    root=m.folder
    groups=[by(readstage(m,label,k),allocid)for k in ('train','tune','rank')]
    tests=selected(m,label)
    rows=[]
    for p in data(root/'profiles'/(label+'_coverage.csv')):
        q,d,tag=p['qps'],p['device'],p['scenario']
        a=tag,d,q,p['p']
        v=[i.get(a,[]) for i in groups]
        check(v[0],'split missing')
        last=max(k for k in range(3) if v[k])
        rep=best(v[last])
        win=tests.get((tag,d,q))
        picked=bool(win and win['p']==p['p'])
        if picked:reason='选中并通过' if win['valid'] else '选中但未通过十轮'
        elif p['witness'] and not rep['valid']:reason='超过乐观上限，已回放核查'
        elif rep['valid'] and last==2:reason='合格但排序靠后'
        elif rep['memory_pass']<rep['n']:reason='容量不足'
        elif rep['stable']<rep['n']:reason='队列或输出不稳定'
        elif rep['worst95']>200:reason='首字 P95 超时'
        else:reason='未进入下一轮'
        rows.append({'条件':TRACK[tag],'设备':NAMES[d],'总QPS':q,'预填充卡数':p['p'],'解码卡数':p['d'],
          '可枚举配置数':p['enumerated'],'实际初筛配置数':len(v[0]),'复筛配置数':len(v[1]),'排序配置数':len(v[2]),
          '不计排队的乐观上限_QPS':round(p['upper'],3),'最远筛选阶段':('初筛','复筛','排序')[last],
          '该阶段通过轮数':rep['passed'],'该阶段总轮数':rep['n'],'代表配置':rep['config'],
          '该阶段合格速度':round(rep['user'],4)if rep['valid'] else '',
          '该阶段最差P95_ms':round(rep['worst95'],4),'是否选中':int(picked),'结果':reason,
          '入选后通过轮数':win['passed']if picked else '','入选后单用户速度':round(win['user'],4)if picked and win['valid']else ''})
    write(root/'deliverables'/({'grid':'主实验七种配比逐项记录','controls':'逐项对照七种配比记录','risk':'敏感性七种配比记录'}[label]+'.csv'),rows)
    return rows

if __name__=='__main__':
    m=Model(Path(sys.argv[1]).resolve())
    target=sys.argv[2].split(',') if len(sys.argv)>2 else ('grid','controls','risk')
    create(m,target)
    for label in target:split_evidence(m,label)
