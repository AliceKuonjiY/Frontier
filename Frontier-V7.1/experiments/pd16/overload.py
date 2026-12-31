"""Check the DDR cases skipped by the necessary throughput bound at the 300 QPS exhibit."""
from .analysis import *
def assess(d,m):
    p=Path(d)/'results'/m
    v=batches(p,('overload','overload_confirm'))
    rows=summarize(v)
    check(len(rows)==4 and all(not r['passed']and r['qps']==300 for r in rows),'unexpected above-bound support')
    write(p/'summary/overload300.csv',rows)
    jf=p/'summary/counts.json';counts=js(jf)
    for s in ('overload','overload_confirm'):counts['stages'][s]=js(p/s/'stamp.json')['runs']
    counts['trials']=sum(counts['stages'].values());dump(jf,counts)
    print(m,[(r['cap'],r['qps'],r['passed'],round(r['tps']))for r in rows])
def run(d,m,threads):
    tab=Tables(d,m)
    v=[(c,BASE,300) for c in census(tab) if c.memory=='DDR']
    for st,clock in [('overload',CONFIRM),('overload_confirm',BLIND)]:
        execute(tab,st,v,clock,threads)
    assess(d,m)
if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2],8)
