"""Rebuild the trace cache losslessly. The simulation can also regenerate it on demand."""
from array import array
import argparse, csv, hashlib, random, sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

def build(job):
    seed,parts,out=job
    rng=random.Random(seed)
    draw=rng.expovariate
    xs=array('d')
    append=xs.append
    at=0.
    for threshold,name,expected,digest in sorted(parts):
        if name != f'{seed}_{threshold}.bin':
            raise ValueError('Invalid trace key '+name)
        while at<threshold:
            at+=draw(1.)
            append(at)
        raw=xs if sys.byteorder=='little' else xs[:]
        if sys.byteorder!='little':
            raw.byteswap()
        if len(xs)!=expected or hashlib.sha256(raw).hexdigest()!=digest:
            raise ValueError('Trace verification failed: '+name)
        if out is not None:
            dest=out/name
            if dest.exists():
                with dest.open('rb') as f:
                    if hashlib.file_digest(f,'sha256').hexdigest()!=digest:
                        raise FileExistsError(f'Existing file differs: {dest}')
            else:
                with dest.open('xb') as f:
                    raw.tofile(f)
    return len(parts),sum(8*x[2] for x in parts)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--index',type=Path,default=Path(__file__).resolve().parents[1]/'evidence/trace_index.csv')
    p.add_argument('--workers',type=int,default=4)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--verify-only',action='store_true',help='Verify all streams without writing them')
    mode.add_argument('--output',type=Path,help='Directory for the reconstructed cache')
    args=p.parse_args()
    if args.workers<1:
        p.error('--workers must be positive')
    grouped=defaultdict(list)
    with args.index.open(encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            grouped[int(row['seed'])].append((int(row['threshold']),row['file'],int(row['ndoubles']),row['sha256']))
    if not grouped:
        raise ValueError('Empty index')
    if args.output:
        args.output.mkdir(exist_ok=True,parents=True)
    jobs=sorted(((s,parts,args.output) for s,parts in grouped.items()),key=lambda j:-max(j[1])[0])
    count=size=0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for n,b in pool.map(build,jobs):
            count+=n;size+=b
    print('Verified',count,'trace files,',len(grouped),'seeds,',size,'bytes.')
if __name__=='__main__':
    main()
