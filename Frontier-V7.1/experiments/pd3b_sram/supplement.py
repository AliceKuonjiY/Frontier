"""Audit tables independent of the objective leaderboards."""
from .common import *

def additional(root,d,z):
    tar=root/'deliverables'
    translate={'GPU':'全H200','SRAM':'H200+HPP2'}
    peaks={(v['total'],v['device']):v for v in d['peak'] if v['kind']=='robust'}
    short={(v['total'],v['device']):v for v in d['peak'] if v['kind']=='short'}
    stress=[];low=[];rep=[]
    for n in NUM:
        for dev in ('GPU','SRAM'):
            high=Job.of(peaks[n,dev]);sh0=Job.of(short[n,dev])
            cases=list(rows(root/'selection'/f'burst_{dev}_{n}.csv'))
            require(len(cases)==4 and high in set(map(Job.of,cases)),'peak control')
            for r in sorted(cases,key=lambda v:v['qps']):
                x=Job.of(r)
                stress.append({'总卡数':n,'系统':translate[dev],'QPS':x.qps,'P卡':x.p,'D卡':n-x.p,
                    '双窗口入选':int(high==x),'120秒入选':int(sh0==x),'独立轮数':r['n'],'合格轮数':r['passed'],
                    '稳定轮数':r['stable'],'最差轮首字P95_ms':r['worst95'],'整机token每秒':r['tps'],
                    '每用户token每秒':r['user'],'端到端ms':r['e2e'],'副本数':r['replicas'],'布局':r['profile']})
            rows0=list(rows(root/'selection'/f'low_{dev}_{n}_all_splits.csv'))
            require([r['p']for r in rows0]==list(range(2,n,2)),'splits')
            require(all(r['replayed']==(3 if r['layouts'] else 0) for r in rows0),'every feasible split')
            for r in rows0:
                low.append({'总卡数':n,'系统':translate[dev],'P卡':r['p'],'D卡':r['d'],'有可行布局':int(r['layouts']>0),
                    '整机QPS':16,'回放轮数':r['replayed'],'合格轮数':r['passed'],'最差轮首字P95_ms':r['worst95'],
                    '示例布局':r['profile']or'无可行布局','用途':'仅核对配比覆盖'})
    for r in sorted(rows(root/'selection/replica_SRAM_64.csv'),key=lambda v:(v['qps'],v['profile'])):
        s=z[r['profile']]
        rep.append({'总卡数':64,'H200预填充卡':32,'HPP2解码卡':32,'解码副本数':1,'QPS':r['qps'],
            '四段层数':s['layers'].replace('/','、'),'词表':'末段'if s['vocab']=='end'else'首尾各一份','每副本槽位':s['slots'],
            '单芯粒分配上限MiB':s['peak_mib'],'合格轮数':r['passed'],'总轮数':r['n'],'最差轮首字P95_ms':r['worst95'],
            '每用户token每秒':r['user'],'端到端ms':r['e2e'],'整机token每秒':r['tps'],'布局':r['profile']})
    emit(tar/'11_额外30轮压力复核.csv',stress)
    emit(tar/'12_全部配比低负载核查.csv',low)
    emit(tar/'13_单副本使用32张HPP2.csv',rep)
    emit(tar/'14_端到端帕累托前沿.csv',[{'卡数':r['total'],'系统':translate[r['device']],'QPS':r['qps'],'P卡':r['p'],'D卡':r['d'],
       '副本卡数':r['group'],'副本数':r['replicas'],'平均端到端ms':r['e2e'],'整机token每秒':r['tps'],
       '平均每用户token每秒':r['user'],'布局ID':r['profile']}for r in d['points'] if r['measure']=='e2e'])
    parts=[]
    for item in d['wide']:
        if item['tag']!='wide':continue
        for dev,l in [('GPU','gpu_'),('SRAM','sram_')]:
            stage=root/'runs'/f'wide_{dev}_{item["total"]}_test'/'runs.csv'
            keys='p profile replicas cap lanes least'.split()
            a=[r for r in rows(stage) if all(r[k]==item[l+k]for k in keys)]
            require(len(a)==10,'ten independent repetitions')
            def avg(k):return sum(x[k]for x in a)/len(a)
            parts.append({'总卡数':item['total'],'系统':translate[dev],'QPS':item['qps'],'优化目标':'解码速度' if item['goal']=='fast' else '端到端',
                'P卡':item[l+'p'],'D卡':item[l+'d'],'进入服务ms':avg('entry'),'P排队ms':avg('pqueue'),'P计算ms':avg('pwork'),
                '交接准备含打包ms':avg('handoff'),'KV排队ms':avg('kvqueue'),'接收含解包ms':avg('service'),'接收后处理ms':avg('post'),
                'D准入等待ms':avg('admit'),'首步含返回ms':avg('firststep'),'首字ms':avg('ttft'),'后63个间隔ms':63*avg('tpot'),
                '结束开销ms':js(root/'profiles/env.json')['close'],'总耗时ms':avg('e2e'),'逐token间隔ms':avg('tpot'),'每用户token每秒':avg('user')})
    emit(tar/'15_代表负载端到端分解.csv',parts)
    return dict(stress=stress,low=low,rep32=rep,parts=parts)
