"""Rebuild the numeric source for slide 9 (speed) and slide 12 (end-to-end)."""
from pathlib import Path
from collections import Counter
import argparse,csv

def read(f):
    with f.open(newline='',encoding='utf-8-sig') as g:
        return list(csv.DictReader(g))

def select(root):
    limits={int(r['总卡数']):float(r['异构QPS']) for r in read(next((root/'deliverables').glob('17_*.csv')))}
    raw=read(root/'summary/pairs.csv')
    for pg,goal,title in [(9,'fast','每用户解码速度最高'),(12,'lat','平均端到端耗时最低')]:
        rows=sorted((r for r in raw if r['goal']==goal and r['paired']=='1'
                     and (r['tag'] in ('wide4','wide','wide16','wide20') or
                          r['tag']=='primary' and float(r['qps'])==limits[int(r['total'])])),
                    key=lambda r:(int(r['total']),float(r['qps'])))
        assert Counter(int(r['total']) for r in rows)=={32:4,64:5,128:5,256:5}
        for r in rows:
            assert float(r['max_gap_pct'])<=1
            line={'PPT页码':pg,'优化目标':title,'总卡数':r['total'],'每卡QPS':r['per_card'],'总QPS':r['qps']}
            for label,dev in [('同构','gpu'),('异构','sram')]:
                assert int(r[dev+'_p'])+int(r[dev+'_d'])==int(r['total'])
                assert int(r[dev+'_passed'])==10
                for name,k in [('P卡数','p'),('D卡数','d'),('D副本数','replicas'),('每副本D卡数','group'),
                               ('每用户解码速度(token/s)','user'),('整机吞吐(token/s)','tps'),('TTFT(ms)','ttft'),
                               ('TPOT(ms)','tpot'),('平均端到端(ms)','e2e'),('端到端P95(ms)','e2e95'),
                               ('平均批大小','avg_batch'),('合格轮数','passed')]:
                    line[label+name]=r[dev+'_'+k]
            for name,k in [('速度增益(%)','user_pct'),('端到端耗时降幅(%)','e2e_pct'),('首字耗时降幅(%)','ttft_pct'),
                           ('吞吐增益(%)','tps_pct'),('逐轮最大吞吐差(%)','max_gap_pct'),
                           ('速度增益95%区间半宽(百分点)','user_ci'),('端到端降幅95%区间半宽(百分点)','e2e_ci'),
                           ('异构布局编号','sram_profile'),('来源批次','tag')]:
                line[name]=r[k]
            yield line
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--evidence',type=Path,default=Path('evidence'))
    ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args()
    rows=list(select(a.evidence))
    a.output.parent.mkdir(exist_ok=True,parents=True)
    with a.output.open('x',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print('Passing rows exported:',len(rows))
if __name__=='__main__':main()
