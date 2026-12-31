"""Create a standalone offline data explorer. Embedded numeric data only."""
from pathlib import Path
import json,sys
from .report_pd import *
from experiments.pd16.io_tools import read
def make_dashboard(root):
    target=root/'deliverables'
    data_all=data(root/'summary'/'all_selected.csv')
    pairs=[p for p in data(root/'summary'/'all_pairs.csv') if p['track'] in (PRIMARY,'e2e') and p['paired']]
    values={}
    for index,tag in enumerate((PRIMARY,'e2e')):
        s=[a for a in data_all if a['track']==tag]
        good={(r['device'],r['qps']) for r in frontier(s)}
        y={(p['device'],p['qps']):p for p in pairs if p['track']==tag}
        data_by_q=defaultdict(dict)
        for r in s:
            k=r['device'],r['qps']; p=y.get(k)
            data_by_q[str(k[1])][k[0]]=dict(p=r['p'],d=r['d'],rep=r['replicas'],b=r['cap'],tp=r['tp'],
                ok=r['passed'],pareto=int(k in good),out=round(r['tps'],3),speed=round(r['user'],3),
                time=round(r['e2e'],3),first=round(r['worst95'],3),lag=round(r['tpot'],4),
                dv=round(p['user_pct'],3)if p else None,dt=round(p['e2e_pct'],3)if p else None,
                err=round(p['user_ci'],3) if p else None)
        values[str(index)]=data_by_q
    checks=defaultdict(dict);devices={v:k for k,v in NAMES.items()}
    for row in read(target/'主实验七种配比逐项记录.csv'):
        q=row['总QPS']; d=devices[row['设备']];p=row['预填充卡数']
        checks[q].setdefault(d,{})[p]=[row['结果'],row['实际初筛配置数'],row['该阶段合格速度']]
    check(len(checks)==165 and all(len(t)==7 for v in checks.values()for t in v.values()),'coverage')
    info=dict(data=values,checks=checks,loads=sorted(map(int,checks)))
    template=Path(__file__).with_name('dashboard.template.html').read_text(encoding='utf-8')
    payload=json.dumps(info,ensure_ascii=False,separators=(',',':')).replace('<',r'\u003c')
    output=template.replace('@@FRONTIER_DATA@@',payload)
    check('@@FRONTIER_DATA@@' not in output and len(output.encode())<1_000_000,'embedding')
    (target/'Frontier_PD16_交互查询.html').write_text(output,encoding='utf-8')
if __name__=='__main__':make_dashboard(Path(sys.argv[1]))
