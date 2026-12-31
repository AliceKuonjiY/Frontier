"""Deterministic workload generator and batch wrapper. Each sampled pair uses identical arrivals."""
from .profiles import *
import subprocess,random,array,shutil,time
from collections import OrderedDict

@dataclass(frozen=True)
class Clock:
    warm:int
    window:int
    guard:int
    seeds:tuple
    @property
    def end(self):return self.warm+self.window+self.guard

PILOT=Clock(1,3,1,(173,))
SCAN=Clock(5,30,2,(101,211,307,401,509))
EXTRA=Clock(5,30,2,(541,557,571))
CONFIRM=Clock(10,120,5,(601,701,809,907,1009))
BLIND=Clock(10,120,5,(4001,4021,4051,4091,4127))
SHORT=Clock(3,15,2,(19,29,43))
def unit(s,amount):
    rng=random.Random(s);v=array.array('d');t=0.
    while t<amount:
        t+=rng.expovariate(1.);v.append(t)
    if sys.byteorder!='little':v.byteswap()
    return v.tobytes()

def build(d):
    folder=Path(d)/'build';folder.mkdir(exist_ok=True,parents=True)
    f=ROOT/'frontier/engine/pd_replay.cpp'
    binary=folder/('pd_replay.exe' if sys.platform=='win32' else 'pd_replay')
    if binary.exists() and (folder/'compile.json').exists():
        stamp=js(folder/'compile.json')
        if sha(f)==stamp['source'] and sha(binary)==stamp['engine']:return binary
    cc=shutil.which('g++')
    if not cc:raise EnvironmentError('g++ with C++17 is required')
    flags=['-std=c++17','-O3','-Wall','-Wextra','-pthread','-fno-fast-math','-ffp-contract=off']
    if sys.platform=='win32':flags+=['-static']
    subprocess.run([cc,*flags,str(f),'-o',binary.name],cwd=folder,check=True)
    dump(folder/'compile.json',dict(source=sha(f),engine=sha(binary),args=flags,compiler=subprocess.check_output([cc,'--version'],text=True).splitlines()[0]))
    return binary

def serialize(tab,c,x):
    v,h=tab.curve(c,x);k=tab.kv(c,x)
    row=[c.np,c.nd,c.cap,int(x.dispatch=='ready'),tab.ingress,tab.close,tab.tail,h,k['service_ms'],k['sender_ms'],k['block_ms'],tab.ready]
    for i in range(1,9):row.extend([tab.P[i],tab.handoff[i]])
    row.extend(v[1:])
    check(len(row)==156 and all(math.isfinite(t)and t>=0 for t in row),'invalid table')
    return ' '.join(map(str,row))

def execute(tab,stage,points,clock,threads=8):
    binary=build(tab.d)
    folder=tab.d/'results'/tab.model/stage;folder.mkdir(parents=True,exist_ok=True)
    points=list(OrderedDict.fromkeys(points))
    check(points,'no points')
    profiles=OrderedDict.fromkeys((c,x) for c,x,q in points)
    lookup={p:j for j,p in enumerate(profiles)}
    profiles=list(profiles);n=len(points)*len(clock.seeds)
    lines=[f'{len(clock.seeds)} {len(profiles)} {n}'];stamps=[]
    maxrate=max(q for c,x,q in points)
    for s in clock.seeds:
        name='unit_'+str(s)+'.bin';t=folder/name
        trac=unit(s,clock.end*maxrate+1)
        t.write_bytes(trac)
        stamps.append(dict(seed=s,n=len(trac)//8,sha256=sha(t)));lines.append(f'{len(trac)//8} {name}')
    meta=[]
    for i,(c,x) in enumerate(profiles):
        lines.append(serialize(tab,c,x))
        meta.append(dict(index=i,config=c.key,**asdict(c),**asdict(x),**tab.kv(c,x)))
    write(folder/'profiles.csv',meta)
    labels=[]
    for c,x,q in points:
        check(q>0 and type(q)==int,'positive integer QPS')
        i=lookup[c,x]
        for j,s in enumerate(clock.seeds):
            u=len(labels)
            labels.append(dict(model=tab.model,stage=stage,profile=i,label=x.label,config=c.key,memory=c.memory,p=c.p,d=16-c.p,tp=c.tp,replicas=c.nd,cap=c.cap,qps=q,seed=s,window=clock.window))
            lines.append(f'{u} {i} {j} {q} {clock.warm} {clock.window} {clock.guard}')
    text='\n'.join(lines)+'\n';plan=folder/'jobs.txt';plan.write_text(text,encoding='ascii')
    info=dict(model=tab.model,stage=stage,clock=asdict(clock),profiles=len(meta),points=len(points),runs=n,source=sha(ROOT/'frontier/engine/pd_replay.cpp'),binary=sha(binary),plan=sha(plan),seeds=stamps)
    dump(folder/'design.json',info)
    started=time.monotonic()
    print('START',tab.model,stage,len(points),'points',n,'trials',threads,'workers',flush=True)
    subprocess.run([str(binary),'jobs.txt','metrics.csv',str(threads)],cwd=folder,check=True)
    rows=data(folder/'metrics.csv')
    check(len(rows)==n,'missing cases')
    for i,(r,l) in enumerate(zip(rows,labels)):
        check(r['id']==i and r['kv_count']==r['trace_n'] and r['all_tokens']==r['trace_n']*64,'request completeness')
        check(r['w0']+r['arrivals']==r['w3']+r['completions'],'conservation')
        check(max(r[k] for k in ('p_busy','kv_busy','d_busy'))<1.000001,'physical capacity')
        close(r['ttft']+63*r['tpot']+tab.close,r['e2e'])
        close(r['tpot'],r['decode']+r['preblock']+r['postblock'])
        close(r['ttft'],sum(r[k]for k in ['entry','pqueue','pwork','handoff','kvqueue','service','post','admit','firststep']))
        close(r['user']*r['tpot'],1000.)
        close(r['tps']*clock.window,r['tokens'])
        r.update(l)
    result=folder/'runs.csv';write(result,rows)
    dump(folder/'stamp.json',dict(**info,seconds=time.monotonic()-started,output=sha(result)))
    print('DONE',tab.model,stage,n,'in',round(time.monotonic()-started,2),'s',flush=True)
    return rows
if __name__=='__main__':
    d=Path(sys.argv[1]);tab=Tables(d,sys.argv[2])
    rows=execute(tab,'pilot',[(LayoutPD(8,t,k),Param(),q)for k,t in [('GPU',2),('DDR',16),('HBM',16)] for q in (25,100,160,300,500,800)],PILOT,6)
    for r in rows:print(r['memory'],r['qps'],*[round(r[k],2)for k in ('tps','user','e2e','ttft95','avg_batch','kv_busy','d_busy')])

