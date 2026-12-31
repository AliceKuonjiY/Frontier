"""Editable slide numbers, derived only from the validated PD16 tables."""
from pathlib import Path
from experiments.pd16.io_tools import data,dump,write,check
from .design import DEVICES
import sys

def export(root):
    s=root/'summary'
    read=lambda name:data(s/(name+'.csv'))
    peaks=[a for a in read('peaks') if a['track']=='packed']
    pp={(a['device'],a['user_minimum']):a for a in peaks}
    grid={(a['device'],a['qps']):a for a in read('grid_all') if a['track']=='packed' and a['valid']}
    pairs={(a['device'],a['qps']):a for a in read('grid_pair')if a['track']=='packed'and a['paired']}
    front=read('frontier')
    points=[]
    for d in DEVICES:
        rows=sorted([r for r in front if r['device']==d],key=lambda a:a['tps'])
        points.append(dict(x=[a['tps']/1000 for a in rows],y=[a['user']for a in rows]))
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
    abla=[]
    tests=read('ablation')
    for w,ov in (('scatter','serial'),('packed','serial'),('scatter','async'),('packed','async')):
        a,b=[next(r for r in tests if r['device']=='HBM' and r['tp']==16 and r['policy']==w+'_'+ov+'_round' and r['qps']==q)for q in (300,500)]
        abla.append(['连续打包'if w=='packed'else '分散传输','异步接收'if ov=='async'else '限制启动和提交',
          f"{a['kvqueue']:.3f}",f"{a['user']:,.1f}",f"{a['e2e']:.1f}",f"{b['passed']} / 10"])
    risk={(a['track'],a['device']):a for a in read('scenario_peaks') if a['user_minimum']==0}
    groups=[]
    for label,tag in [('自由分配卡数','standard'),('固定 8 卡预填充和 8 卡解码','balanced_budget'),
       ('每个解码副本至少用 2 张 HPP2','min_two_cards'),('每个解码副本至少用 4 张 HPP2','min_four_cards')]:
        g,d,h=[risk[tag,k]for k in DEVICES]
        groups.append([label]+[f"{a['qps']:,}"for a in (g,d,h)]+[pconf(h),f"{(h['qps']/g['qps']-1)*100:+.1f}%"])
    pairs2={(a['track'],a['device']):a for a in read('scenario_pair') if a['qps']==100 and a['paired']}
    sensitivity=[]
    for label,tag in [('默认假设','standard'),('接收期限制启动和提交','serial'),('HPP2 每层多用 20 微秒','plus20'),('保守组合','guard')]:
        d,h=[pairs2[tag,k]for k in ('DDR','HBM')]
        sensitivity.append([label,f"{h['gpu_user']:.1f}",f"{d['hetero_user']:.1f}",f"{h['hetero_user']:,.1f}",
           f"{h['user_pct']:+.1f}%",f"{h['e2e_pct']:+.1f}%"])
    dump(root/'slides'/'deck.json',dict(speeds=speeds,capacity=capacity,points=points,summary=summary,
        detail=detail,abla=abla,groups=groups,sensitivity=sensitivity))

if __name__=='__main__':export(Path(sys.argv[1]))
