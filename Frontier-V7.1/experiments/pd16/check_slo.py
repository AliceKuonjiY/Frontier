"""Secondary gate. Quantile of request-level TPOT within every seed, no retuning of the time model."""
from .analysis import *

def alternatives(folder,models=('4B','3B')):
    results=[]
    for model in models:
        root=Path(folder)/'results'/model
        main=batches(root,('long','replicate'))
        allgrid=flex_groups(root,main)
        for tag,grid in [('固定8+8',main),('可调配比',allgrid)]:
            for floor in [150,200,250,300,350,400,500,600]:
                ref=None
                for mem in DEV:
                    possibilities=[v for v in grid.values()if v[0]['memory']==mem and all(y['stable'] and y['ttft_ok'] and y['tpot95']<=1000./floor for y in v)]
                    best=max(possibilities,key=lambda v:(avg(v,'tps'),avg(v,'user'),-v[0]['cap']),default=None)
                    if best and mem=='GPU':ref=avg(best,'tps')
                    results.append(dict(模型=model,范围=tag,设备=mem,速度门槛=floor,逐请求平均间隔P95上限_ms=1000./floor,
                        合格点数=len(possibilities),合格整机最高每秒输出=avg(best,'tps')if best else '',
                        相对全H200增益百分比=100*(avg(best,'tps')/ref-1)if best and ref else '',
                        最慢一轮间隔P95_ms=max(y['tpot95']for y in best)if best else '',
                        最慢一轮首字P95_ms=max(y['ttft95']for y in best)if best else '',
                        总QPS=best[0]['qps']if best else '',配置=best[0]['config']if best else ''))
    write(Path(folder)/'deliverables/请求P95体验约束.csv',results)
if __name__=='__main__':alternatives(Path(sys.argv[1]))
