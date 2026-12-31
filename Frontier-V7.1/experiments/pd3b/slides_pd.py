"""Editable slide numbers, derived only from the validated PD16 tables."""
from pathlib import Path
from experiments.pd16.io_tools import data,dump,write,check
from .allpd import DEVICES, PRIMARY
import sys

def export(root):
    s=root/'summary'
    read=lambda name:data(s/(name+'.csv'))
    peaks=[a for a in read('peaks') if a['track']==PRIMARY]
    pp={(a['device'],a['user_minimum']):a for a in peaks}
    grid={(a['device'],a['qps']):a for a in read('all_selected') if a['track']==PRIMARY and a['valid']}
    pairs={(a['device'],a['qps']):a for a in read('all_pairs')if a['track']==PRIMARY and a['paired']}
    front=read('frontier')
    points=[]
    for d in DEVICES:
        rows=sorted([r for r in front if r['device']==d],key=lambda a:a['tps'])
        points.append(dict(x=[round(a['tps']/1000,6) for a in rows],y=[round(a['user'],6)for a in rows]))
    speeds=[[f'{q:,}']+[f"{grid[d,q]['user']:,.1f}" if (d,q)in grid else '—' for d in DEVICES]for q in (100,300,900,1575)]
    capacity=[['不限' if not rate else '≥ '+str(rate)]+[f"{pp[d,rate]['tps']/1000:.2f}" for d in DEVICES]for rate in (0,250,300)]
    names=dict(GPU='全 H200',DDR='HPP2 DDR',HBM='HPP2 HBM')
    def pname(r):return f"{r['p']} + {r['d']}"
    def pconf(r):return f"{r['d']//r['replicas']} 卡 × {r['replicas']}"
    summary=[];detail=[]
    for d in DEVICES:
        a=pp[d,0]
        summary.append([names[d],pname(a),pconf(a),str(a['cap']),f"{a['qps']:,}",f"{a['tps']:,.0f}",
          '基准' if d=='GPU' else f"{100*(a['tps']/pp['GPU',0]['tps']-1):+.1f}%",f"{a['user']:,.1f}"])
    for q in (100,300,900,1575):
        for d in ('DDR','HBM'):
            if (d,q)not in pairs:continue
            a=pairs[d,q]
            detail.append([f'{q:,}',names[d],pname(grid['GPU',q]),pname(grid[d,q]),
              f"{a['gpu_user']:,.1f}",f"{a['hetero_user']:,.1f}",f"{a['user_pct']:+.1f}%",f"{a['e2e_pct']:+.1f}%"])

    vals={(r['track'],r['device'],r['qps']):r for r in read('all_selected')}
    abla=[]
    for tag,wire,ov in (('scatter_serial','分散传输','受限'),('packed_serial','连续打包','受限'),('scatter_async','分散传输','异步'),(PRIMARY,'连续打包','异步')):
        a=vals[tag,'HBM',300];check(a['valid'],'ablation failed')
        abla.append([wire,ov,pname(a),pconf(a),f"{a['kvqueue']:.3f}",f"{a['user']:,.1f}",f"{a['e2e']:.1f}"])
    risk={(a['track'],a['device']):a for a in read('peaks')if a['user_minimum']==0}
    groups=[]
    for label,tag in [('只用一个副本','one_replica'),('每副本至少 4 张卡','four_cards'),('每副本至少 2 张卡','two_cards'),('自由选择副本数和卡数',PRIMARY)]:
        g,d,h=[risk[PRIMARY,'GPU'],risk[tag,'DDR'],risk[tag,'HBM']]
        groups.append([label,pname(d),f"{d['qps']:,}",pname(h),pconf(h),f"{h['qps']:,}",f"{(h['tps']/g['tps']-1)*100:+.1f}%"])
    pairs2={(a['track'],a['device']):a for a in read('all_pairs') if a['qps']==100 and a['paired']}
    sensitivity=[]
    for label,tag in [('默认假设',PRIMARY),('片外带宽利用率降至 50%','bw50'),('HPP2 每层多用 20 微秒','extra20'),('保守组合','guard')]:
        d,h=[pairs2[tag,k]for k in ('DDR','HBM')]
        sensitivity.append([label,f"{h['gpu_user']:.1f}",f"{d['hetero_user']:.1f}",f"{h['hetero_user']:,.1f}",
           f"{h['user_pct']:+.1f}%",f"{h['e2e_pct']:+.1f}%"])
    targets=[]
    for q in (300,1065,1425):
        for title,tag in (('生成速度',PRIMARY),('端到端耗时','e2e')):
            g,h=[vals[tag,k,q] for k in ('GPU','HBM')]
            targets.append([f"{q:,}",title,pname(g),f"{g['passed']} / 10",f"{g['e2e']:.1f}"if g['valid']else '—',
                pname(h),f"{h['passed']} / 10",f"{h['e2e']:.1f}" if h['valid']else '—'])
    choices=data(root/'selection'/'grid_splits.csv')
    split_table=[]
    for p in range(2,16,2):
        row=[f"{p} + {16-p}"]
        for dev in DEVICES:
            k=next((v for v in choices if v['track']==PRIMARY and v['device']==dev and v['qps']==300 and v['p']==p and v['valid']),None)
            if k:row.extend([pconf(k),f"{k['user']:,.1f}"])
            else:row.extend(['—','—'])
        split_table.append(row)
    dump(root/'slides'/'deck.json',dict(splits=split_table,speeds=speeds,capacity=capacity,points=points,summary=summary,
        detail=detail,abla=abla,groups=groups,sensitivity=sensitivity,targets=targets))
if __name__=='__main__':export(Path(sys.argv[1]))
