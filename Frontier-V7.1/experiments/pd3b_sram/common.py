"""Portable frozen curves and simulation harness. No dependencies beyond python and a C++17 compiler."""
import csv, io, os, hashlib, json, math, random, statistics, shutil, struct, subprocess, sys, time, array
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
ENGINE=ROOT/'frontier/engine/pd3b_sram.cpp'
NUM=(32,64,128,256)
CHECK=(601,701,809,907,1009,4001,4021,4051,4091,4127)
LONG=(6101,6131,6197,6211,6257,6271,6299,6311,6361,6397)
FIRST=(101,211)
SECOND=(401,509,547)
THIRD=(1601,1637,1663,1693,1723)
CLOCK_TEST=(10,120,5,CHECK)
EPS=1e-6
M=1024**2
def require(flag,message):
    if not flag:raise ValueError(message)
def sha(file):
    m=hashlib.sha256()
    with Path(file).open('rb')as f:
        for b in iter(lambda:f.read(1048576),b''):m.update(b)
    return m.hexdigest()
def save(path,text):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(text,encoding='utf8')
def dump(f,v):
    save(f,json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False))
def js(f):
    return json.loads(f.read_text(encoding='utf-8-sig'))
def emit(path,rows):
    rows=iter(rows)
    first=next(rows,None)
    if first is None:raise ValueError('no output '+str(path))
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(first),lineterminator='\n')
        w.writeheader();w.writerow(first);w.writerows(rows)
def number(v):
    if not v:return v
    try:return float(v) if any(k in v for k in '.eE') else int(v)
    except ValueError:return v
def rows(f):
    with f.open(encoding='utf-8-sig',newline='') as fp:
        for r in csv.DictReader(fp):yield {k:number(v)for k,v in r.items()}
def build(folder):
    sub=folder/'build';sub.mkdir(exist_ok=True,parents=True)
    sig=sha(ENGINE);exe=sub/('replay_'+sig[:10]+('.exe' if os.name=='nt'else ''))
    stamp=exe.with_suffix('.json')
    if exe.exists() and stamp.exists() and js(stamp)['binary']==sha(exe):return exe
    cc=shutil.which('g++');require(cc,'g++ (C++17)')
    flags=['-std=c++17','-O3','-Wall','-Wextra','-pthread','-fno-fast-math','-ffp-contract=off']
    if os.name=='nt':flags.append('-static')
    subprocess.run([cc,*flags,str(ENGINE),'-o',exe.name],cwd=sub,check=True)
    dump(stamp,dict(flags=flags,compiler=subprocess.check_output([cc,'--version'],text=True).splitlines()[0],
                    source=sig,binary=sha(exe)))
    return exe

def timing(folder):
    from experiments.pd3b.model import Model,Layout,Policy
    from experiments.pd3b.audit_inputs import check_frozen
    check_frozen(folder/'inputs')
    m=Model(folder);t=m.t
    link=m.comm('GPU',2,Policy())
    env=dict(ingress=t.ingress,tail=t.tail,close=t.close,post=t.ready,
             prefill=t.P[1:],handoff=t.handoff[1:],host=t.gap,proxy=m.proxy)
    assert min(t.P[1:])>0 and len(t.P)==9
    arr=[m.cost('GPU',2,b,Policy()) for b in range(1,129)]
    gpu=dict(profile='GPU',device='GPU',group=2,slots=m.maxlive(Layout(8,2,'GPU',128),Policy()),
        nstage=1,width=128,send=link['send_ms'],receive=link['rx_ms'],pack=link['pack_ms'],
        unpack=link['unpack_ms'],read=link['read_ms'],stop=0.,share=link['dma_share'],
        times=[[[r['step_ms'],r['extra_ms']]]for r in arr],
        tp='2',layers='36',vocab='gpu',peak_mib=0,external='H200_HBM',mode='primary',bits=8,
        linear='FP8 W8A8 per q25_models.csv',kv='BF16',activation='BF16')
    dump(folder/'profiles/env.json',env);dump(folder/'profiles/GPU.json',gpu)
    emit(folder/'profiles/calibrated_gpu.csv',[dict(batch=i+1,**a)for i,a in enumerate(arr)])
    return env,gpu

@dataclass(frozen=True,order=True)
class Job:
    total:int
    profile:str
    p:int
    replicas:int
    cap:int
    lanes:int
    least:int
    qps:int
    def meta(self):
        return dict(total=self.total,device='GPU' if self.profile=='GPU'else 'SRAM',qps=self.qps,
            p=self.p,d=self.total-self.p,profile=self.profile,replicas=self.replicas,cap=self.cap,
            lanes=self.lanes,least=self.least)
    @classmethod
    def of(cls,r):return cls(*(r[k] for k in cls.__annotations__))

def textrow(seq):return ' '.join(str(x)for x in seq)
def profile_line(z):
    a=[int(z['device']=='SRAM')]+[z[k]for k in 'group slots nstage width send receive pack unpack read stop share'.split()]
    require(len(z['times'])==z['width'] and all(len(x)==z['nstage'] for x in z['times']),'curve length')
    return textrow(a+[t for v in z['times']for w in v for t in w])
def bounds(env,z,cap,lanes):
    p=max(1000*j/(env['prefill'][j-1]+j*(z['pack']+z['read'])) for j in range(1,9))
    group_rate=min(1000/(z['receive']+z['unpack']),1000/z['send'])
    # Relax queuing, history growth, transfer interference and stage conflicts.
    # The full-token critical path limits reuse of the total number of slots.
    v=z['times'][:cap]
    best=min(sum(k[0]for k in r)for r in v)
    live=z['slots']*1000/(64*best)
    serial=max(1000*i/(64*sum(k[0]for k in r))for i,r in enumerate(v,1))*lanes
    stage=min(max(1000*i/(64*r[j][0]) for i,r in enumerate(v,1))for j in range(z['nstage']))
    return p,min(group_rate,stage,serial,live),1000/z['send']

def top(env,z,x):
    p,d,f=bounds(env,z,x.cap,x.lanes)
    return min(p*(x.p//2),d*x.replicas,f*math.ceil(x.p/4),f*(x.replicas if z['device']=='SRAM' else math.ceil(x.replicas/2)))

def poisson(path,end,seed):
    rng=random.Random(seed);u=array.array('d');at=0.
    while at<end:
        at+=rng.expovariate(1.);u.append(at)
    if sys.byteorder!='little':u.byteswap()
    with path.open('wb') as f:u.tofile(f)
    return len(u)
def validate(r,x,z,span,env):
    require(r['id']>=0 and r['transfers']==r['trace_n'] and r['all_tokens']==r['trace_n']*64,'token mass')
    require(r['w0']+r['arrivals']==r['completions']+r['w3'],'cohort')
    key=('entry','pqueue','pwork','handoff','kvqueue','service','post','admit','firststep')
    require(abs(r['ttft']-sum(r[a]for a in key))<EPS and min(r[a]for a in key)>=-EPS,'latency parts')
    require(abs(r['ttft']+63*r['tpot']+env['close']-r['e2e'])<EPS,'end to end')
    require(abs(r['tps']*span-r['tokens'])<.001 and abs(r['tpot']*r['user']-1000)<EPS,'units')
    require(r['max_live']<=z['slots'] and x.p+z['group']*x.replicas==x.total,'memory or cards')
    if z['device']=='SRAM':require(z['external']=='none' and z['peak_mib']<=160,'ineligible SRAM')
    require(max(r[k]for k in ('p_busy','rx_busy','fabric_busy'))<1+EPS,'busy')
    require(r['ok']==int(r['stable'] and r['memory_ok'] and r['ttft95']<=200),'qualification')
def replay(folder,name,env,profs,jobs,clock,threads=12):
    jobs=sorted(set(jobs),key=lambda x:(-x.qps,x))
    if not jobs:return []
    exe=build(folder)
    dest=folder/'runs'/name;dest.mkdir(exist_ok=True,parents=True)
    warm,span,guard,seeds=clock
    keys=sorted({x.profile for x in jobs});m={k:i for i,k in enumerate(keys)}
    encoded='\n'.join(profile_line(profs[k])for k in keys)
    common=textrow([env[k]for k in ('ingress','tail','close','post')]+[x for pair in zip(env['prefill'],env['handoff'])for x in pair])
    jobtext='\n'.join(textrow([i*len(seeds)+j,m[x.profile],j,x.total,x.p,x.replicas,x.cap,x.lanes,x.least,x.qps,warm,span,guard])
                        for i,x in enumerate(jobs)for j in range(len(seeds)))
    stamp=dest/'stamp.json';out=dest/'runs.csv'
    sig=hashlib.sha256(('\n'.join([sha(ENGINE),common,encoded,jobtext,str(tuple(seeds)),str(keys)])).encode()).hexdigest()
    if out.is_file() and stamp.is_file() and js(stamp)['sig']==sig and sha(out)==js(stamp)['sha256']:
        print('reuse',name,len(jobs),flush=True)
        return list(rows(out))
    if os.environ.get('FRONTIER_PD3B_VERIFY_CACHE')=='1' and name not in ('check_backpressure','parity_PD16'):
        raise ValueError('Evidence did not match regenerated plan: '+name)
    begin=time.monotonic()
    print('run',name,len(jobs),'configs',len(jobs)*len(seeds),'replays',clock[:3],flush=True)
    plan=[textrow([len(seeds),len(m),len(jobs)*len(seeds)]),common];traces=[]
    # Reuse identical unit-rate prefix streams over all scales and both architectures.
    td=folder/'traces';td.mkdir(exist_ok=True)
    limit=(warm+span+guard)*max(x.qps for x in jobs)+1
    # Power-of-two stream lengths permit prefix reuse. Never trim a seed based on scores.
    target=1<<math.ceil(math.log2(limit))
    for seed in seeds:
        path=td/f'{seed}_{target}.bin'
        if not path.exists():poisson(path,target,seed)
        tr=[seed,sha(path),path.stat().st_size//8]
        traces.append(tr);plan.append(textrow([tr[2],'../../traces/'+path.name]))
    plan.extend([encoded,jobtext])
    save(dest/'jobs.txt','\n'.join(plan)+'\n')
    emit(dest/'candidates.csv',(x.meta()for x in jobs))
    dump(dest/'design.json',dict(clock=clock,keys=keys,seed_hashes=traces,source=sha(ENGINE),plan=sha(dest/'jobs.txt'),sig=sig))
    subprocess.run([str(exe),'jobs.txt','raw.csv',str(threads)],cwd=dest,check=True)
    result=[]
    for i,r in enumerate(rows(dest/'raw.csv')):
        x=jobs[i//len(seeds)];require(i==r['id'],'row order');validate(r,x,profs[x.profile],span,env)
        result.append(dict(**x.meta(),seed=seeds[i%len(seeds)],window=span,**r))
    require(len(result)==len(jobs)*len(seeds),'row total');emit(out,result)
    dump(stamp,dict(sig=sig,sha256=sha(out),count=len(result),seconds=round(time.monotonic()-begin,3),clock=clock))
    print('done',name,len(result),sum(r['ok']for r in result),'ok, elapsed',round(time.monotonic()-begin,2),flush=True)
    return result
def grouped(R,fn):
    t=defaultdict(list)
    for r in R:t[fn(r)].append(r)
    return t
FIELDS='tps user tpot ttft e2e ttft95 e2e95 tpot95 slo_rate p_busy rx_busy fabric_busy avg_batch cap_rate pqueue pwork kvqueue service admit firststep base_step pipe_wait ratio growth'.split()
def summary(R):
    tab=[]
    for x,v in grouped(R,Job.of).items():
        n=len(v);require(len(set(r['seed']for r in v))==n,'duplicate seed')
        info=dict(n=n,passed=sum(t['ok']for t in v),valid=int(all(t['ok']for t in v)),stable=sum(t['stable']for t in v),
              worst95=max(t['ttft95']for t in v),mem_pass=sum(t['memory_ok']for t in v),
              peak_live=max(t['max_live']for t in v),peak_hold=max(t['max_p_held']for t in v),
              min_user=min(t['user']for t in v))
        tab.append(dict(**x.meta(),**info,**{k:sum(r[k] for r in v)/n for k in FIELDS}))
    return tab
def batch(root,name,env,profs,jobs,clock,threads):
    r=replay(root,name,env,profs,jobs,clock,threads)
    v=summary(r)
    if v:emit(root/'selection'/(name+'.csv'),v)
    return v
def get(root,dev='both',mode='primary'):
    env=js(root/'profiles/env.json');gpu=js(root/'profiles/GPU.json')
    z={} if dev=='SRAM' else {'GPU':gpu}
    if dev!='GPU':
        for a in js(root/'profiles'/('curves_'+mode+'.json')):z[a['profile']]=a
    return env,z
