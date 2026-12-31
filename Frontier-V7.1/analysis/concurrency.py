"""Replay pre-registered valid deployments and integrate occupancy in [lo,hi).
Only the output directory is written. Original engine, job definitions, and
all timing and admission logic are unchanged. Compatible with the full archive.
"""
import argparse, csv, hashlib, json, math, os, shutil, statistics, subprocess, sys, time
from pathlib import Path
def rows(f):
    with f.open(encoding='utf-8-sig',newline='') as fp:return list(csv.DictReader(fp))
def save(f,rr):
    with f.open('w',encoding='utf-8-sig',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
def sha(f):
    h=hashlib.sha256()
    with f.open("rb")as fp:
        for block in iter(lambda:fp.read(1<<20),b''): h.update(block)
    return h.hexdigest()
def change(src,a,b):
    if src.count(a)!=1: raise ValueError(a)
    return src.replace(a,b)
def instrument(base,out):
    file=base/'frontier/engine/pd3b_sram.cpp'
    src=file.read_text(encoding='utf-8-sig')
    src=change(src,'Kahan ttft,tpot,e2e,checksum;', 'Kahan ttft,tpot,e2e,checksum,occupancy,preocc,decodeocc;')
    src=change(src,'++served;for(int j=0;', '''// Including every wait, from issue to completion. The boundary
  // clip includes warm-up straddlers, and counts no drain outside [lo,hi).
  occupancy.add(overlap(r.at,end));
  preocc.add(overlap(r.at,r.first));
  decodeocc.add(overlap(r.first,end));
  ++served;for(int j=0;''')
    src=change(src,'put(checksum.s);','''put(checksum.s);
  put(occupancy.s/(hi-lo));put(preocc.s/(hi-lo));put(decodeocc.s/(hi-lo));''')
    src=change(src,',all_tokens,digest\\n"',',all_tokens,digest,concurrency,C_pre,C_decode\\n"')
    f=out/'occupancy.cpp';f.write_text(src,encoding='utf-8')
    cpp=shutil.which('g++')
    if not cpp:raise SystemExit('requires g++')
    exe=out/('occupancy.exe' if os.name=='nt'else'occupancy')
    flags=['-std=c++17','-O3','-Wall','-Wextra','-pthread','-fno-fast-math','-ffp-contract=off']
    if os.name=='nt':flags+=['-static']
    subprocess.run([cpp,*flags,str(f),'-o',str(exe)],check=True)
    (out/'engine.json').write_text(json.dumps({'sha256_original':sha(file),'sha256_counting':sha(f),'flags':flags,'version':subprocess.check_output([cpp,'--version']).decode().splitlines()[0]},indent=2),encoding='utf8')
    return exe
keys='total device qps p d profile replicas cap lanes least'.split()
def key(a):return tuple(a[i]for i in keys)
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--source',type=Path,default=Path.cwd())
    p.add_argument('--evidence',type=Path,default=Path('evidence'))
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--trace-cache',type=Path)
    p.add_argument('--threads',type=int,default=8)
    p.add_argument('--scales',nargs='+',type=int,default=[32,64,128,256])
    arg=p.parse_args()
    root,base,out=[x.resolve()for x in (arg.evidence,arg.source,arg.output)]
    sys.path.insert(0,str(base))
    from experiments.pd3b_sram.common import poisson
    out.mkdir(parents=True,exist_ok=True)
    exe=instrument(base,out)
    cache=out/'traces'; cache.mkdir(exist_ok=True)
    traces=arg.trace_cache.resolve() if arg.trace_cache else cache
    items=rows(root/'summary/tested.csv')
    front={(r['tag'],key(r)) for r in rows(root/'summary/frontier.csv')if r['measure']=='user'}
    comb=[]; per_seed=[]
    for n in arg.scales:
      for tag in ['edge','primary','match']:
       for device in ['SRAM','GPU']:
        name=f'{tag}_{device}_{n}_test'
        target=[r for r in items if int(r['total'])==n and r['device']==device and r['tag']==tag and int(r['valid'])]
        if not target:continue
        selects={key(r):r for r in target}
        assert len(selects)==len(target)
        src=root/'runs'/name
        rr=rows(src/'runs.csv')
        job=(src/'jobs.txt').read_text(encoding='utf-8-sig').splitlines()
        nt,nc,count=map(int,job[0].split())
        assert count==len(rr)
        good=[j for j,row in enumerate(rr) if key(row) in selects]
        assert len(good)==len(selects)*10 and all(int(rr[j]['ok']) for j in good)
        loc=out/'runs'/name;loc.mkdir(exist_ok=True,parents=True)
        meta=json.loads((src/'design.json').read_text(encoding='utf8'))
        assert sha(src/'jobs.txt')==meta['plan']
        for i,(seed,digest,k)in enumerate(meta['seed_hashes']):
            keep=Path(job[i+2].split()[1]).name
            f=traces/keep
            if not f.is_file():
                f=cache/keep
                if not f.is_file():poisson(f,int(keep.split('_')[1].split('.')[0]),seed)
            assert sha(f)==digest and f.stat().st_size==8*k
            job[i+2]=f'{k} '+Path(os.path.relpath(f,loc)).as_posix()
        plan=job[:-count]
        plan[0]=f'{nt} {nc} {len(good)}'
        for j,old in enumerate(good):
            line=job[old-count].split()
            assert int(line[0])==old==int(rr[old]['id'])
            plan.append(' '.join([str(j),*line[1:]]))
        txt=loc/'jobs.txt';txt.write_text('\n'.join(plan)+'\n',encoding='utf8')
        sig=sha(txt)+sha(out/'occupancy.cpp')+sha(src/'runs.csv')
        logged=loc/'ok.txt'
        if not logged.exists()or logged.read_text()!=sig:
            print(time.strftime('%H:%M:%S'),name,len(good),'running',flush=True)
            subprocess.run([str(exe),'jobs.txt','measured.csv',str(arg.threads)],cwd=loc,check=True)
        batch=rows(loc/'measured.csv')
        assert len(batch)==len(good)
        grouped={i:[]for i in selects}
        for old,val in zip(good,batch):
            origin=rr[old]
            for col in val:
                if col in ('id','concurrency','C_pre','C_decode'):continue
                assert math.isclose(float(origin[col]),float(val[col]),rel_tol=1e-10,abs_tol=1e-7),(name,old,col,origin[col],val[col])
            assert abs(float(val['concurrency'])-float(val['C_pre'])-float(val['C_decode']))<1e-7
            r={**{'tag':tag},**{k:origin[k]for k in keys+['seed','id','arrivals','tokens','digest','user','tps','ttft','e2e','tpot']},**{k:val[k]for k in ['concurrency','C_pre','C_decode']}}
            per_seed.append(r)
            grouped[key(origin)].append(r)
        for idx,ex in grouped.items():
            assert len(ex)==10 and len(set(r['seed']for r in ex))==10
            cur=selects[idx]
            for m in ['tps','user','ttft','e2e','tpot']:
                assert math.isclose(float(cur[m]),statistics.mean(float(r[m])for r in ex),rel_tol=1e-9,abs_tol=1e-7)
            z={**cur,'on_frontier':int((tag,idx)in front)}
            for k in ['concurrency','C_pre','C_decode']:z[k]=statistics.mean(float(r[k])for r in ex)
            z['C_Little_check']=statistics.mean(float(r['arrivals'])/120*float(r['e2e'])/1000 for r in ex)
            comb.append(z)
        logged.write_text(sig)
        save(out/'by_seed.csv',per_seed);save(out/'all_points.csv',comb)
        print(time.strftime('%H:%M:%S'),name,'checked',len(comb),'frontier',sum(r['on_frontier']for r in comb),flush=True)
      save(out/f'points_{n}.csv',[x for x in comb if int(x['total'])==n])
    assert sum(x['on_frontier'] for x in comb)==len([q for q in front if int(q[1][0]) in arg.scales])
    print('Verified',len(comb),'points',len(per_seed),'replays')
if __name__=='__main__':main()
