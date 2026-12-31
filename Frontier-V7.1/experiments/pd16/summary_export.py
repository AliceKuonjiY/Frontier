"""Plain CSV exports for the figures, the matched loads and speed thresholds."""
from .io_tools import *

def export(d,models=('4B','3B')):
    folder=Path(d)/'deliverables'
    runs=[];limits=[];samples=[];tests=[]
    for m in models:
        root=Path(d)/'results'/m/'summary'
        for mode,z in [('fixed','固定8+8'),('free','可调配比'),('b32','固定8+8且批上限32')]:
            for r in data(root/(mode+'_frontier.csv')):
                runs.append(dict(模型=m,范围=z,设备=r['memory'],配置=r['config'],总QPS=r['qps'],预填充卡数=r['p'],解码卡数=r['d'],并行度=r['tp'],解码副本=r['replicas'],每副本并发上限=r['cap'],整机每秒输出=r['tps'],单用户每秒生成=r['user'],平均首字_ms=r['ttft'],最差一轮首字P95_ms=r['worst_ttft95'],平均逐词间隔_ms=r['tpot'],平均端到端_ms=r['e2e'],合格轮数=r['passed']))
            for r in data(root/(mode+'_paired.csv')):
                if r['qps'] not in (25,50,80,100,120,130,140,145,150,155,160,180,190,200,240,250,300,350,375,380,390,395,400,500,600,700):continue
                samples.append(dict(模型=m,范围=z,异构设备=r['memory'],总QPS=r['qps'],全H200配置=r['h'],异构配置=r['l'],全H200整机每秒输出=r['h_tps'],异构整机每秒输出=r['l_tps'],最大吞吐差百分比=r['worst_tps_gap_pct'],通过配对=r['paired'],全H200单用户每秒生成=r['h_user'],异构单用户每秒生成=r['l_user'],单用户提速百分比=r['user_pct'],提速置信区间半宽_百分点=r['user_ci'],全H200端到端_ms=r['h_e2e'],异构端到端_ms=r['l_e2e'],端到端节省百分比=r['e2e_pct'],节省置信区间半宽_百分点=r['e2e_ci']))
            tt=data(root/(mode+'_thresholds.csv'))
            ref={r['at_least']:r for r in tt if r['memory']=='GPU'}
            for r in tt:
                h=ref[r['at_least']]
                limits.append(dict(模型=m,范围=z,设备=r['memory'],单用户速度下限=r['at_least'],有合格点=r['matched'],合格整机最高每秒输出=r['tps'],相对全H200增益百分比=100*(r['tps']/h['tps']-1)if h['matched']and r['matched']else '',总QPS=r['qps'],配置=r['config'],单用户每秒生成=r['user'],最差轮次单用户每秒生成=r['min_user'],最差轮次首字P95_ms=r['worst_ttft95']))
        for r in data(root/'stress_paired.csv'):
            tests.append(dict(模型=m,设备=r['memory'],总QPS=r['qps'],控制条件=r['scenario'],异构KV服务_ms=r['service'],全H200达标轮数=r['h_pass'],异构达标轮数=r['l_pass'],单用户提速百分比=r['user_pct'],端到端节省百分比=r['e2e_pct']))
    for key,rows in [('帕累托前沿数据',runs),('同负载配对收益',samples),('同体验吞吐对照',limits),('附加耗时与KV对照',tests)]:
        write(folder/(key+'.csv'),rows)

if __name__=='__main__':export(Path(sys.argv[1]))

