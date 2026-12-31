"""Complete cross-device load pairs, preserving all configurations already frozen."""
from .design import *
from .robust import NEAR
from .results import join
def fill(m,threads):
    old=join(m.folder,'main','frozen','track')
    old.update(join(m.folder,'edge','edge','track'))
    rates=sorted({q for (_,_,q) in old}|set(range(120,251,5))|{10,25,305,310,315,320,325,330,335,340,345,1190,1195,1205,1210,1215,1220,1225})
    missing=[(dev,q) for dev in DEVICES for q in rates if ('packed',dev,q) not in old and q<=NEAR[dev].stop]
    pts=[]
    for c,u in cases(caps=CAPS,policies=[Policy(balance=b) for b in ('round','least')]):
        bound=bounds(m,c,u)['upper']
        for dev,q in missing:
            if c.device==dev and q<=1.025*bound:pts.append((c,u,q,'complete'))
    # Long screening to avoid finite-window rounding at very low arrival rates.
    train=report(m,'complete_screen',run(m,'complete_screen',pts,Clock(5,28,3,SEARCH.seeds),threads))
    trial=report(m,'complete_tune',run(m,'complete_tune',shortlist(train),CHECK,threads))
    cand=preselect(trial)
    frozen=[x for x in cand if x['track']=='packed']
    write(m.folder/'selection'/'common.csv',frozen)
    report(m,'common',run(m,'common',[make(r) for r in frozen],FULL,threads))
if __name__=='__main__':fill(Model(Path(sys.argv[1])),int(sys.argv[2]))
