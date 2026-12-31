from .results import *
LABELS={'primary':'主实验','wide':'扩大搜索','wide4':'扩大搜索','wide16':'扩大搜索','wide20':'扩大搜索',
        'guard':'保守组合','bf16':'16位权重','stagehost':'每段调度','slack':'额外16MiB工作区','proxymean':'交接代理取均值'}
OBJ={'fast':'每用户速度优先','lat':'端到端优先'}
DEV={'GPU':'全H200','SRAM':'H200+HPP2'}
def en(x):return f'{x:,}'
def pd(x,k=''):return str(x[k+'p'])+'P+'+str(x[k+'d'])+'D'
def row_pair(r):
    a={'场景':LABELS[r['tag']],'优化目标':OBJ[r['goal']],'总卡数':r['total'],'整机QPS':r['qps'],'每张预算卡QPS':r['per_card'],
       '合格配对':r['paired'],'逐轮最大吞吐差%':round(r['max_gap_pct'],5)}
    for lab,prefix in [('同构','gpu_'),('异构','sram_')]:
        for cn,en0 in [('P卡','p'),('D卡','d'),('每副本卡数','group'),('副本数','replicas'),('批上限','cap'),
                        ('并行微批','lanes'),('生成速度_token每秒','user'),('端到端_ms','e2e'),('整机_token每秒','tps'),
                        ('逐token_ms','tpot'),('首字_ms','ttft'),('最差轮首字P95_ms','worst95'),('端到端P95均值_ms','e2e95'),
                        ('KV队列_ms','kvqueue'),('合格轮数','passed')]:
            a[lab+cn]=round(r[prefix+en0],6)
        a[lab+'调度']='最少在途'if r[prefix+'least'] else '轮询'
    for k,name in [('user','每用户提速'),('e2e','端到端节省'),('tps','整机吞吐变化')]:
        a[name+'%']=round(r[k+'_pct'],5) if r['paired']else ''
        a[name+'95%区间半宽_百分点']=round(r[k+'_ci'],5)if r['paired']else ''
    a.update({'异构每段芯粒TP':str(r['sram_tp']).replace('/','、'),'异构分层':str(r['sram_layers']).replace('/','、'),
        '异构每副本常驻槽':r['sram_slots'],'异构最大占槽':r['sram_peak_live'],'异构最大单芯粒分配MiB':r['sram_peak_mib'],
        '异构布局ID':r['sram_profile']})
    return a
def peak_cn(r):
    d={'总卡数':r['total'],'选取规则':'双窗口均10轮合格'if r['mode']=='robust'else '120秒10轮合格'}
    for name,tag in [('同构','gpu_'),('异构','sram_')]:
        for k,cn in [('p','P卡'),('d','D卡'),('replicas','副本数'),('group','每副本卡数'),('qps','QPS'),('tps','整机_token每秒'),
             ('user','每用户_token每秒'),('e2e','端到端_ms'),('ttft','首字_ms'),('worst95','最差轮首字P95_ms'),
             ('avg_batch','平均批大小'),('peak_live','最大占槽'),('long_pass','360秒通过轮数'),('long_tps','360秒整机_token每秒'),('long_worst','360秒最差轮首字P95_ms')]:
            d[name+cn]=round(r[tag+k],6)
    d.update({'主窗口吞吐增益%':round(r['delta'],5),'分层':str(r['sram_layers']).replace('/','、'),'每段TP':str(r['sram_tp']).replace('/','、'),
         '异构常驻槽':r['sram_slots'],'异构单芯粒最高分配MiB':r['sram_peak_mib'],'异构布局ID':r['sram_profile']})
    return d
def floor_rows(info):
    result=[]
    for n in NUM:
        for speed in (0,250,300,320,325,330,335,340,350,400,500,800,1000,1200):
            row=dict(total=n,floor=speed)
            for dev,k in (('GPU','gpu_'),('SRAM','sram_')):
                group=[x for x in info if x['tag']in ('primary','edge','match') and x['total']==n and x['valid'] and x['device']==dev and x['min_user']>=speed]
                x=max(group,key=lambda r:r['tps'])if group else {}
                for col in ('qps','tps','user','min_user','e2e','p','d','profile','replicas'):row[k+col]=x.get(col,'')
            row['gain_pct']=gain(row['gpu_tps'],row['sram_tps']) if row['gpu_tps']and row['sram_tps']else ''
            result.append(row)
    return result
def spread(f,cols):
    return [{k:r[k]for k in cols.split()}for r in f]
def summarize(root):
    z=read_meta(root);data,selected,tests=join(root,z)
    paired=pairs(selected,tests)
    base=[x for x in paired if x['tag']=='primary']
    wide=[x for x in paired if x['tag']in WIDES]
    sens=[x for x in paired if x['tag']in SENS]
    peak,recheck,best=peaks(root,z)
    grid=system_rows(best);points=frontier(data);coverage,total=report_coverage(root)
    exp=floor_rows(data)
    out=root/'summary';dst=root/'deliverables'
    for fname,arr in [('tested',data),('frozen_validation',selected),('pairs',paired),('frontier',points),
                      ('peak',peak),('peak_comparison',grid),('long',recheck),('same_speed',exp),('coverage',coverage)]:
        emit(out/(fname+'.csv'),arr)
    emit(dst/'01_代表负载扩大搜索.csv',map(row_pair,wide))
    emit(dst/'02_同负载全量配对.csv',map(row_pair,base))
    emit(dst/'03_整机吞吐与最优配比.csv',map(peak_cn,grid))
    emit(dst/'04_边界复核.csv',[{'总卡数':r['total'],'设备':DEV[r['device']],'QPS':r['qps'],'P卡':r['p'],'D卡':r['d'],
       '副本数':r['replicas'],'批上限':r['cap'],'120秒合格轮数':r['main_pass'],'360秒合格轮数':r['long_pass'],
       '120秒整机token每秒':round(r['main_tps'],4),'360秒整机token每秒':round(r['long_tps'],4),
       '最差轮首字P95_ms_120秒':round(r['main_worst'],4),'最差轮首字P95_ms_360秒':round(r['long_worst'],4),
       '双窗口合格':r['ok'],'配置':r['profile']}for r in sorted(recheck,key=lambda x:(x['total'],x['device'],x['qps']))])
    emit(dst/'05_同体验吞吐.csv',[{'卡数':r['total'],'每轮平均生成速度下限_token每秒':r['floor'],
        '同构每秒token':r['gpu_tps'],'同构P':r['gpu_p'],'同构D':r['gpu_d'],'异构每秒token':r['sram_tps'],
        '异构P':r['sram_p'],'异构D':r['sram_d'],'异构吞吐收益%':r['gain_pct']}for r in exp])
    emit(dst/'06_模型假设敏感性.csv',map(row_pair,sens))
    emit(dst/'07_解码帕累托前沿.csv',[{'卡数':r['total'],'系统':DEV[r['device']],'QPS':r['qps'],'P卡':r['p'],'D卡':r['d'],
       '副本卡数':r['group'],'副本数':r['replicas'],'平均每用户token每秒':r['user'],'整机token每秒':r['tps'],'平均端到端ms':r['e2e'],
       '布局ID':r['profile']}for r in points if r['measure']=='user'])
    detail=sorted([r for r in data if r['tag']in ('primary','edge','match')],key=lambda x:(x['total'],x['device'],x['qps']))
    emit(dst/'08_全部主实验含未通过点.csv',[{'总卡数':r['total'],'系统':DEV[r['device']],'QPS':r['qps'],'P卡':r['p'],'D卡':r['d'],
        '合格轮数':r['passed'],'稳定轮数':r['stable'],'容量合格轮数':r['mem_pass'],'最差轮首字P95_ms':r['worst95'],
        '解码副本数':r['replicas'],'每副本卡数':r['group'],'每用户token每秒':r['user'],'端到端ms':r['e2e'],
        '整机token每秒':r['tps'],'平均KV排队ms':r['kvqueue'],'单芯粒最大分配MiB':r['peak_mib'],'最大占槽':r['peak_live'],
        '布局ID':r['profile'],'有效':r['valid']}for r in detail])
    ids={r['sram_profile'] for r in wide}|{r['sram_profile']for r in grid}|{r['profile']for r in rows(root/'selection/replica_SRAM_64.csv')}
    mem=[x for x in rows(root/'profiles/memory_primary.csv')if x['profile']in ids]
    emit(dst/'09_入选布局逐段SRAM.csv',[{'布局ID':r['profile'],'阶段':r['stage'],'HPP2卡数':r['cards'],'芯粒TP':r['tp'],
         '起始层':r['first_layer'],'末层':r['last_layer'],'常驻请求上限':r['live'],'原始权重MiB':r['weight_mib'],
         '原始KV_MiB':r['kv_mib'],'额外接收槽MiB':r['spare_mib'],'接收暂存MiB':r['packed_mib'],
         '单APE占用KiB':r['used_kib_ape'],'单APE取整KiB':r['allocated_kib_ape'],'单芯粒取整后MiB':r['allocated_mib_die'],
         '片外溢出字节':r['overflow_bytes']}for r in mem])
    emit(dst/'10_同卡数配比搜索覆盖.csv',[{'场景':r['tag'],'系统':DEV[r['device']],'卡数':r['total'],'QPS档数':r['qps_points'],
         '枚举PD组数':r['splits'],'结构可行PD组数':r['feasible'],'至少回放一档的PD组数':r['screened'],'初筛候选数':r['configs'],
         '初筛回放次数':r['train'],'复筛回放次数':r['tune'],'排序回放次数':r['rank'],'独立验证次数':r['test']}for r in coverage])
    d=dict(grid=grid,base=base,wide=wide,sens=sens,exp=exp,peak=peak,recheck=recheck,points=points,coverage=coverage,
                total=total,info=detail,mem=mem)
    from .supplement import additional
    d.update(additional(root,d,z))
    return d
if __name__=='__main__':
    d=summarize(Path(sys.argv[1]))
    print(d['total'],len(d['wide']),[(x['total'],x['gpu_qps'],x['sram_qps'])for x in d['grid']if x['mode']=='robust'])
