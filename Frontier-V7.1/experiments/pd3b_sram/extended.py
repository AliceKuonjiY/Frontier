"""Predeclared near-knee points, precision sensitivity and independent controls."""
from .tune import *
from .cost import prepare
import argparse

def edge_qps(n,dev):
    if dev=='SRAM':
        # A grid with 1/8 QPS per baseline card near saturation.
        return [int(n*r/8) for r in range(157,177) if r%8]
    if n==32:return [int(n*k/8) for k in range(797,814) if k!=800]
    return [int(n*k/8) for k in range(844,860) if k!=848]
def alt_qps(n,tag):
    grid={'bf16':(1,4,6,8,9,10,11,12,13,14,15,16,17,18),
          'guard':(4,8,10,12,16,18,20),
          'stagehost':(2,4,6,8,10,12,16),
          'slack':(4,10,16,20),'proxymean':(1,2,4,10)}[tag]
    return [r*n for r in grid]
def test_suite(root,tag,dev,nums,threads):
    mode='primary' if tag=='edge' else tag
    if dev=='SRAM' and not (root/'profiles'/f'curves_{mode}.json').exists():
        prepare(root,mode)
    env,z=get(root,dev,mode)
    for n in nums:
        qlist=edge_qps(n,dev) if tag=='edge' else alt_qps(n,tag)
        label=f'{tag}_{dev}_{n}'
        screen(root,env,z,n,dev,qlist,threads,label)
        v=shortlist(root,label,env,z,threads)
        if not v:continue
        # Freeze all three objectives; every point uses held-out seeds.
        confirm(root,label,env,z,v,threads)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('root',type=Path)
    ap.add_argument('suite',nargs='+')
    ap.add_argument('--scale',type=int,nargs='+',default=NUM)
    ap.add_argument('--threads',type=int,default=12)
    a=ap.parse_args()
    for item in a.suite:
        test_suite(a.root,('edge' if item=='gpu-edge' else item),('GPU' if item=='gpu-edge' else 'SRAM'),a.scale,a.threads)
