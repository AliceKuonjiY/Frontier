"""Additional unseen independent arrival histories, same configuration, no reselection."""
from .boundary import *
SEEDS=tuple(12011+31*i for i in range(30))
def run_bursts(root,threads):
    for dev in ('SRAM','GPU'):
        env,z=get(root,dev)
        for n in NUM:
            a=valid_sets(root,dev,n)
            peak,higher,prior=choose_peak(a)
            control=next(r for r in a if r['qps']==16*n and 'fast'in r['objective'])
            cases={Job.of(x) for x in (peak,higher,prior,control) if x}
            batch(root,'burst_'+dev+'_'+str(n),env,z,cases,(10,120,5,SEEDS),threads)
if __name__=='__main__':run_bursts(Path(sys.argv[1]),int(sys.argv[2]))
