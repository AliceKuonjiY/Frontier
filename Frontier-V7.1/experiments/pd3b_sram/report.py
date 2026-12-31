"""Render the Chinese report from auditable Frontier event logs."""
from .products import *
from . import confirm as verification
def fmt(v,n=0):return f'{v:,.{n}f}'
def config(r,side):return f"{r[side+'_p']}P+{r[side+'_d']}D"
def document(root,d=None):
    if d is None:d=summarize(root)
    records,best=verification.draw(root)
    audit=js(root/'checks/verified.json')
    target=root/'deliverables'
    runs=d['wide'];grid=[r for r in d['grid']if r['mode']=='robust']
    find=lambda n,goal,rate=10:next(r for r in runs if (r['total'],r['goal'],r['per_card'])==(n,goal,rate))
    lock=lambda n,dev,count=60:best[n,dev,count]
    f=find(256,'fast');l=find(256,'lat')
    pairs={g:[x for x in d['base']if x['goal']==g and x['paired']]for g in ('fast','lat')}
    out=[]
    def p(s):out.extend([s.strip(),''])
    def table(h,items):
        a=h.split('|');out.append('| '+' | '.join(a)+' |');out.append('|'+'|'.join(['---']+['---:']*(len(a)-1))+'|')
        for v in items:
            require(len(v)==len(a),str(v));out.append('| '+' | '.join(map(str,v))+' |')
        out.append('')
    p('# Qwen2.5-3B 在 32 至 256 卡集群上的纯 PD 分离仿真')
    p('Frontier V7.1　·　2026 年 12 月 31 日　·　固定物理总卡数　·　512 个输入 token，64 个输出 token')
    p(f"""**在两边都能接住的相同负载下，HPP2 片上解码更快。追求整机最大吞吐时，全 H200 更高。** 例如，256 卡、每秒 2,560 个请求时，速度优先的异构配置是 {config(f,'sram')}，每用户 {f['sram_user']:,.1f} token/s，是全 H200 的 {1+f['user_pct']/100:.2f} 倍。若更看重从请求到完成的时间，异构改用 {config(l,'sram')}，平均 {l['sram_e2e']:.2f} ms，全 H200 的独立最优值为 {l['gpu_e2e']:.2f} ms。两种目标对应不同配置。""")
    p('**硬件口径。** 两侧的预填充 P 都由 H200 执行。同构的解码 D 用正常显存工作的 H200 TP2 作基线。异构的解码 D 全部交给 HPP2，权重、Attention、FFN、KV 缓存、激活、工作区、收发暂存都只用片上 SRAM，整个生成过程中没有 HBM 或 DDR 回退。H200 端尚未交接的提示词状态可以等待，时间和内存均计入。未模拟 H200 自身也禁用 HBM 的系统，AI Lab 数据不支持该口径。')
    p('**证据边界。** H200 的整图时间来自 AI Lab 的 TP2 测试。HPP2 的时间、SRAM 编排与直达通信来自模型。所有集群性能均为仿真值。结果取决于 HPP2 可以让权重持续驻留、把 KV 直接写入本地存储并且每个解码步只调度一次。这些假设和模型精度还需在真机上验证。')
    p('## 1. 同负载下该如何分卡')
    p('用每张预算卡 10 QPS 展示，整机到达率等于总卡数乘以 10。这个点在四档规模和两种目标下都通过验证，距离异构饱和区还有余量。配比中的数字是物理卡数，P 负责处理提示词，D 负责逐个生成输出 token。两边独立选配。')
    for goal,title in [('fast','优先让用户看到的文字更新更快'),('lat','优先让整条请求更早完成')]:
        p('### '+title)
        tab=[]
        for n in NUM:
            r=find(n,goal);assert r['paired']
            a=[n,fmt(r['qps']),config(r,'gpu'),config(r,'sram')]
            if goal=='fast':
                a += [fmt(r['gpu_user'],1),fmt(r['sram_user'],1),f"{1+r['user_pct']/100:.2f} 倍",fmt(r['gpu_e2e'],2),fmt(r['sram_e2e'],2)]
            else:
                a += [fmt(r['gpu_e2e'],2),fmt(r['sram_e2e'],2),fmt(r['e2e_pct'],2)+'%',fmt(r['gpu_user'],1),fmt(r['sram_user'],1)]
            tab.append(a)
        table('卡数|整机 QPS|全 H200|异构|'+('同构速度|异构速度|速度比|同构耗时|异构耗时'if goal=='fast'else'同构耗时|异构耗时|节省|同构速度|异构速度'),tab)
    p('每用户解码速度单位为 token/s，耗时为平均端到端毫秒。同一行的速度和耗时来自同一套配置。采用多轮均值，增益先在相同随机种子内计算，再求平均。')
    p(f"""以 256 卡为例，异构将预填充卡从 {f['sram_p']} 张增至 {l['sram_p']} 张，首个 token 的平均等待从 {f['sram_ttft']:.2f} ms 降到 {l['sram_ttft']:.2f} ms。后面 63 个间隔多花 {(l['sram_tpot']-f['sram_tpot'])*63:.2f} ms，整条请求仍节省 {f['sram_e2e']-l['sram_e2e']:.2f} ms。分解见 [表 15](15_代表负载端到端分解.csv)。""")
    p('### 同样的请求量下，整机每秒输出多少')
    table('卡数|整机 QPS|按请求量推算|速度优先·同构|速度优先·异构|耗时优先·同构|耗时优先·异构',
        [[n,fmt(10*n),fmt(n*640),*[fmt(find(n,g)[s+'_tps'],1)for g in ('fast','lat')for s in ('gpu','sram')]] for n in NUM])
    p('上表单位为输出 token/s。每条请求固定生成 64 个 token，如果没有积压，两边长期输出都接近 QPS × 64。实际统计使用观测期内对外可见的输出数量，泊松波动和跨越观测期边界的请求会带来微小差异。能否多接请求，需要继续加压。')
    p('## 2. 追求整机吞吐时该如何分卡')
    p('两边各自提高请求量。先筛出 120 秒和 360 秒各 10 轮均合格的配置，再加 30 轮压力复核和 10 轮独立种子复核。下表取四批共 60 个不同种子全部通过的最高已测负载。配比、批上限、路由和布局在各批次之间锁定。为统一口径，主表吞吐、速度和耗时沿用 120 秒主窗口的十轮均值。')
    t=[]
    for n in NUM:
        a,b=lock(n,'GPU'),lock(n,'SRAM')
        t.append([n,pd(a),fmt(a['qps']),fmt(a['tps']),pd(b),fmt(b['qps']),fmt(b['tps']),f"{gain(a['tps'],b['tps']):.2f}%"])
    table('卡数|全 H200|同构 QPS|同构 token/s|异构|异构 QPS|异构 token/s|异构吞吐变化',t)
    table('卡数|同构速度|异构速度|同构耗时 ms|异构耗时 ms|同构 D 副本|异构 D 副本',
        [[n,fmt(lock(n,'GPU')['user'],1),fmt(lock(n,'SRAM')['user'],1),fmt(lock(n,'GPU')['e2e'],2),fmt(lock(n,'SRAM')['e2e'],2),
          *[str(lock(n,s)['replicas'])+' × '+str(lock(n,s)['d']//lock(n,s)['replicas'])+' 卡' for s in ('GPU','SRAM')]]for n in NUM])
    p('两边在各自最高负载处的请求量不同。上表只给出峰值工况，比较同样请求量下的体验应看第 1 节。')
    p('### 吞吐差距从哪里来')
    a=grid[-1]
    p(f"""256 卡时，全 H200 有 52 个两卡解码副本，平均每步每副本同时处理 {a['gpu_avg_batch']:.1f} 条请求。异构有 10 个 22 卡副本，每副本只容纳 {a['sram_slots']} 条常驻请求，实际平均批大小为 {a['sram_avg_batch']:.1f}，KV 接收端平均忙碌 {a['sram_rx_busy']:.1%}。单副本需要多张卡来分放权重和 KV，留给并发的空间有限。""")
    p(f"""粗略分解，整机输出约为副本数 × 平均批大小 × 每条序列的生成速度。异构相对同构约为 (10 ÷ 52) × ({a['sram_avg_batch']:.1f} ÷ {a['gpu_avg_batch']:.1f}) × ({a['sram_user']:.1f} ÷ {a['gpu_user']:.1f}) ≈ {a['sram_tps']/a['gpu_tps']:.1%}。这可以解释数量级。正式吞吐取事件计数，公式没有单独识别某一个算子是瓶颈。""")
    p('### 为什么最高合格点会变')
    t=[]
    for n in NUM:
        for dev in ('GPU','SRAM'):
            x=next(v for v in d['peak'] if v['device']==dev and v['total']==n and v['kind']=='short')
            vs=[v for v in records if v['device']==dev and v['total']==n];v=vs[0];s=lock(n,dev)
            t.append([n,DEV[dev],fmt(x['qps']),fmt(v['qps']),str(v['passed'])+'/60',fmt(lock(n,dev,50)['qps']),fmt(s['qps']),fmt(s['worst'],1)])
    table('卡数|系统|120 秒 QPS|双窗口 QPS|双窗口入选点追加后|50 轮 QPS|60 轮 QPS|60 轮入选点最差首字 P95 ms',t)
    p('64 卡同构的 6,824 QPS 在 360 秒复核中有 4 轮通过。32 卡异构的 640 QPS 前 50 轮通过，另一批有一轮首字 P95 达到 201.4 ms。保留 60 轮的结果可暴露边界波动。各批验证使用固定参数，若原候选失败，沿相同部署向低负载检查。通过这些离散点不构成线上可用性承诺。')
    p('## 3. 负载升高后，优势是否还在')
    p('下表给出扩大搜索的全部四档负载。每张预算卡的 QPS 仅用于跨规模设定整机请求量。速度列来自以速度为目标的配比，耗时列来自以耗时为目标的另一轮选配。未通过的行不计算相对增益。')
    tab=[]
    for n in NUM:
        for rate in (4,10,16,20):
            u,v=find(n,'fast',rate),find(n,'lat',rate)
            yes=u['paired'] and v['paired']
            tab.append([n,fmt(u['qps']),config(u,'gpu'),config(u,'sram'),f"{1+u['user_pct']/100:.2f} 倍"if yes else '未通过',
                config(v,'gpu'),config(v,'sram'),fmt(v['e2e_pct'],1)+'%'if yes else '未通过'])
    table('卡数|QPS|同构速度配比|异构速度配比|速度比|同构耗时配比|异构耗时配比|耗时节省',tab)
    p('在扩大搜索的 16 个负载场景中，32 卡、640 QPS 是唯一没有同时通过两种目标独立验证的场景。它的实际数据与通过数在表 01 中保留。')
    s=pairs['fast'];a=pairs['lat']
    p(f"""主搜索与边界加密独立统计。速度优先有 {len(s)} 组通过配对，异构每用户速度为同构的 {min(x['user_pct']for x in s)/100+1:.2f} 至 {max(x['user_pct']for x in s)/100+1:.2f} 倍。耗时优先有 {len(a)} 组通过配对，端到端时间降低 {min(x['e2e_pct']for x in a):.1f}% 至 {max(x['e2e_pct']for x in a):.1f}%。两个目标包含重叠负载，不将它们相加当作不同请求率。对异构承载不了的高负载，不做同吞吐提速比较。""")
    p('### 加上相同的用户体验要求')
    p('以 256 卡为例，对每个已验证部署要求 10 轮中的每轮平均生成速度都达到给定下限，再比较合格点的最大整机吞吐。沿用相同的首字和稳定性门槛。该表来自主实验的 120 秒集合，和上面的 60 轮容量复核分开。')
    table('每轮速度下限 token/s|全 H200 配比|同构 token/s|异构配比|异构 token/s|异构吞吐变化',
        [[x['floor'],config(x,'gpu') if x['gpu_p']else '—',fmt(x['gpu_tps'])if x['gpu_tps']else '—',config(x,'sram'),fmt(x['sram_tps']),
          f"{x['gain_pct']:+.1f}%"if x['gpu_tps']else '无同构点']for x in d['exp']if x['total']==256 and x['floor']in (300,320,325,330,335,340,400)])
    p('速度下限为 320 token/s 时全 H200 能处理更多请求。下限提高到 330 token/s 后，当前网格里异构整机输出更高。这个现象对批大小、图捕获档位、负载间距和平台假设敏感，不能据此推断一个精确转折点。速度下限约束的是每轮平均值，不是逐请求的最低速度保证。')
    p('## 4. 片上存储和通信如何实现')
    p('两边均使用连续批处理，每条请求只做一次 P 到 D 的 KV 交接。H200 按 TP2 执行，P 取 2 至总卡数减 2 的全部偶数。表中“回放”表示至少测过一个真实离散事件场景。附加的整机 16 QPS 核查为每个可行配比跑 3 个新种子，不参与性能排名。')
    table('总卡数|每侧枚举配比|同构可行并回放|异构可行并回放|异构 P 范围|异构 D 范围',[
        [n,n//2-1,*[sum(1 for x in d['low']if x['总卡数']==n and x['系统']==label and x['回放轮数']==3)for label in ('全H200','H200+HPP2')],
            f'2 至 {n-14}',f'14 至 {n-2}']for n in NUM])
    p('一个异构副本覆盖 36 层。各段用 2、4 或 8 张双芯粒卡，段内分别做 4、8、16 路张量并行，段间按层流水。每副本最多一个 2 卡段。每个系统的解码副本使用相同的分层、宽度和路由策略，副本数乘单副本卡数严格等于 D。搜索还包括词表驻留在末段或首尾各一份、轮询或选择在途最少的副本、1 或 2 个在途微批。每份请求从头至尾都在选定副本上解码。')
    p('每个 HPP2 芯粒有 128 个 APE，容量模型将物理 192 MiB 中的 Bank 0 全部留出。余下 5 个存储区各 256 KiB/APE，合计 160 MiB/芯粒、320 MiB/卡。每个 APE 在这 160 MiB 中另保留 80 KiB 工作空间。张量按 4 KiB 对齐，小张量逐 APE 复制，各区再按 2 的幂取整。每段按实际层数预留 576 个位置的历史、额外一份 KV、接收缓存、激活、规约缓冲及词表等空间，逐个核对地址边界。')
    p('### 示例一，256 卡吞吐配置的每个 22 卡解码副本')
    mem=[x for x in d['mem'] if x['profile']==grid[-1]['sram_profile']]
    table('流水段|层号|卡数|段内芯粒数|每芯粒原始权重 MiB|每芯粒原始 KV MiB|每 APE 用量 KiB|每芯粒取整后 MiB',
        [[x['stage'],f"{x['first_layer']}–{x['last_layer']}",x['cards'],x['tp'],fmt(x['weight_mib'],2),fmt(x['kv_mib'],2),fmt(x['used_kib_ape']),fmt(x['allocated_mib_die'])] for x in mem])
    p('该布局可容纳 31 条常驻请求。首段每个 APE 用满 1,280 KiB，余量很小。如果需要额外片上空间，必须重新分层或减小批量。权重和 KV 列为原始条带数据，最后一列同时包括对齐、工作区及其他张量。片上空间不够时，队列留在预填充侧，不能通过把正在解码的 KV 换出到片外获得更多槽位。')
    p('### 示例二，单独用 32 张 HPP2 存一个完整副本')
    p('这组额外核查使用整机 64 卡，其中 32 张 H200 做预填充、32 张 HPP2 组成单个解码副本。四段各 8 张卡，按不同层数分配。该固定配比只用于回答容量问题，主实验仍自由选择 P/D。')
    tab=[]
    for r in d['rep32']:
        if r['QPS']!=320:continue
        tab.append([r['四段层数'],r['词表'],r['每副本槽位']]+[str(next(v['合格轮数']for v in d['rep32']if v['布局']==r['布局'] and v['QPS']==q))+'/10'for q in (256,320,512,640)])
    table('逐段层数|词表放置|常驻槽位|256 QPS|320 QPS|512 QPS|640 QPS',tab)
    p('在 8 位线性权重的假设下，两种词表方案都能完整放下模型。把更多层移出含输出词表的末段，可以增加并发。容量通过仍须同时满足首字延迟和排队稳定性。')
    p('### 互联和排队模型')
    p('1. 每请求 KV 为 36 层 × 512 个位置 × K 和 V 两份 × 2 个 KV 头 × 128 维 × 2 字节 = 18 MiB。两个 TP2 源分别发送一个 9 MiB 连续分片。按 4 张源卡共享一对通道，34.05 GB/s 每通道，起始 50 μs。异构假定每路接入 26 GB/s，按流水段切片。发送端打包、读出、接收端解包都有耗时。')
    p('2. 每个异构副本一次接收一条请求。用实验包中同载荷 Direct 代理的中位 1.3865 ms 作为基础服务时间下限，与带宽耗时取较大值。两平面按头并行分发，接收可以与已有序列的 Decode 重叠。模型扣除 DMA 占用，分发及解包的同步区间会使该副本暂停。')
    p('3. 段内按双平面全连接模型，每个芯粒到每个同平面对端使用一条 32 GB/s、55 ns 的 SL 链路，卡内 SLCI 按 1,200 GB/s、12 ns。每芯粒预留一个 SL 口用于段间通信，假设交换网络不超订，每跳另计 65 ns。模型计入扇出、规约、跨段激活回传及排队。')
    p('4. H200 段内通信包含在 TP2 整图数据中。全 H200 交接按校准曲线处理。模型没有对 HPP2 的 SRAM 直达、共享交换机内部排队、每个 Tile 的依赖或包级拥塞做硬件级验证，没有把假想布线当作真机接线。')
    p('## 5. 哪些假设最影响结果')
    p('主情形以每芯粒 47.5136 TB/s 片上带宽的 70% 建模，1.45 GHz，矩阵计算天花板每芯粒 371 TFLOPS。线性矩阵按每权重 1 字节常驻，词表、KV 和主激活用 2 字节。GEMM 使用 A-X 的 32 行调度规划、计算和访存成本取大值，按历史长度增加 Attention 与 KV 开销。主模型给每个解码步一次 0.524 ms 调度开销。')
    p('AI Lab 记录的全 H200 线性层为 FP8 W8A8，KV 和主激活为 BF16，FlashInfer、TP2。计时直接来自 H200 整图测试。HPP2 使用 8 位权重存储、16 位计算路径估算，未在真机验证解量化、输出质量或逐位等效性。下面是仅修改 HPP2 建模条件后重新选配的结果。')
    spec=[('primary',10,'主搜索'),('guard',10,'带宽与额外开销取保守值'),('slack',10,'每芯粒多预留 16 MiB'),('bf16',10,'线性权重改为 16 位'),
          ('primary',4,'主搜索'),('stagehost',4,'每个流水段分别调度'),('primary',2,'主搜索'),('proxymean',2,'将交接代理设为样本均值')]
    def alt(tag,rate,k):
        return next((r for r in (d['base'] if tag=='primary' else d['sens']) if r['total']==256 and r['tag']==tag and r['per_card']==rate and r['goal']==k),{})
    t=[]
    for tag,q,lab in spec:
        u,v=[alt(tag,q,g)for g in ('fast','lat')]
        t.append([lab,fmt(q*256),fmt(u['sram_user'],1) if u.get('paired') else '未通过',
            config(u,'sram')if u.get('paired') else '—',fmt(v['sram_e2e'],2) if v.get('paired') else '未通过',config(v,'sram') if v.get('paired') else '—'])
    table('256 卡异构假设|QPS|速度优先 token/s|速度配比|耗时优先 ms|耗时配比',t)
    p('这里用相同的主搜索和排序规则进行对照。扩大搜索在 2,560 QPS 另找到了 76P+180D，优于主搜索的耗时配置。16 位权重的速度候选只有 7/10 轮合格，耗时候选仍合格。未通过的候选不做收益推断。')
    p('保守情形将片上带宽利用率降至 50%，SL 降至 24 GB/s，10% 的权重增加芯粒内重排，另加每层 20 μs、每 APE 多留 16 KiB，并使用交接代理 P95。交接均值实验将服务时间下限固定为 20.0161 ms，反映异常长尾的影响，未拟合真实长尾分布。每段都需要主机调度的情况下，256 卡、2,560 QPS 没有合格的异构配对，故采用 1,024 QPS 展示。')
    p('建议优先实测三个量。先在设备上确认权重、KV 和工作区能同时驻留，再测分阶段后每步的调度开销，最后测 H200 到 HPP2 的 18 MiB 直写、分发和解包时间分布。它们会影响速度优势和可持续吞吐。')
    p('## 6. 搜索、统计与核验')
    p('1. 数据来自 1230 AI Lab 回填包中的 02_Qwen2.5-3B换模。19 个 TP2 探针点含 5 个预填充形状和 14 个解码形状，使用 Attention 明细交叉核对整图输入。原始配置记录的 BF16 检查点加载时启用 FP8 量化。没有 HPP2 端到端或算子真机计时。')
    p('2. 每档 50 个主请求率，包含每张预算卡 0.5 至 108 QPS 范围内的离散点，以及整机 100、300、900 QPS。在两侧饱和区按每卡 0.125 QPS 加密。相同到达率和种子共享同一条泊松到达轨迹。')
    p('3. 主情形生成 2,631 种满足静态要求的分层候选。每个 56 卡及以下的副本保留所有已生成方案，较宽副本保留低延迟和高容量代表，共得到 413 组曲线。对明显无法承载目标速率的候选按宽松上界剪枝。按至少一次事件回放统计，四档共核查全部 236 种可行同构配比、212 种可行异构配比。没有把每个内部布局在每个负载下全部穷举，文中的最优指已搜索和复核的候选。')
    p('4. 主搜索用 2 个种子初筛、3 个复筛、5 个排序。按每用户生成速度最大、平均端到端耗时最小和最差首字 P95 最低选配，经排序锁定后独立验证。每卡 4、10、16、20 QPS 扩大搜索采用新的 3 轮初筛、5 轮排序和 10 轮验证。枚举 H200 批上限 8、16、32、64、128，异构在已保留布局中遍历可用的单微批和双微批策略。')
    p('5. 主验证每轮先预热 10 秒，统计 120 秒，再继续到达 5 秒并排空。长窗口为 20 秒预热、360 秒统计、10 秒后续到达并排空。吞吐按窗口内输出 token 数除以窗口秒数。延迟按窗口内到达的请求追踪到完成，包含排队。')
    p('6. 每条请求的 TPOT 为第 64 个与第 1 个 token 可见时刻之差除以 63。每轮每用户生成速度为 1,000 除以该轮平均 TPOT 毫秒数。平均端到端耗时等于平均首字时间加上 63 倍平均 TPOT，再加结束开销 0.02688 ms。速度不包含首字前等待。')
    p('7. 每轮要求首字 P95 ≤ 200 ms，容量合格，在途请求净增长不超过窗口到达数的 2%，生成量达到窗口到达请求预期输出的 98%。若窗口内在途数与分段首字时间持续上升且净增长比例超过 0.5%，也判为不稳定。配对须双方 10 轮全部通过且每轮实际吞吐相差不超过 1%。附表的 95% 置信区间半宽按 10 个配对增益的样本标准差乘 2.262157 再除以 √10，仅描述到达随机性。')
    p(f"""8. 共审计 {audit['replays']:,} 次事件回放，含筛选、搜索、对照和复核，不能看作同一实验的独立样本数。覆盖 {audit['profiles']:,} 种建模布局和 {audit['allocations']:,} 个流水段存储分配，片外溢出 {audit['spill_bytes']} 字节。新引擎对旧版 16 卡 GPU 的 {audit['gpu16_cases']} 个回归样例最大绝对差为 {audit['gpu16_max_error']:.2e}。另用 {audit['isolated']} 个单请求样例逐项计算关键路径。在强制过载时，两个槽位最多只占用两个，多余请求等待，配置未通过资格检查。""")
    p('## 7. 配套数据')
    p('表 01 是四档代表负载的扩大搜索结果，表 02 是主网格同负载配对。表 03 与 04 记录短、长窗口边界。表 05、07、14 分别给出统一速度门槛下的容量、速度前沿和耗时前沿。表 08 保留主搜索中未达标的验证点。表 16、17 提供 60 轮复核和最终推荐。')
    p('\n'.join('- ['+f.stem+']('+f.name+')'for f in sorted(target.glob('*.csv'))))
    save(target/'实验报告.md','\n'.join(out)+'\n')
    return records,best
if __name__=='__main__':document(Path(sys.argv[1]))
