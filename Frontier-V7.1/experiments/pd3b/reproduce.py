"""Replay Qwen2.5-3B PD16 from frozen inputs in a separate new directory."""
from pathlib import Path
import argparse
import os
import shutil
import subprocess
import sys
from experiments.pd16.io_tools import ROOT,sha,check,js,dump
from .audit_inputs import check_frozen

def reproduce(reference, dest, threads=4, full=False, with_plot=True):
    reference,dest=Path(reference).resolve(), Path(dest).resolve()
    check(1<=threads<=128,'choose 1..128 worker threads')
    check_frozen(reference/'inputs')
    check(not dest.exists() and reference/'inputs' not in dest.parents,
          'use a NEW directory outside inputs')
    dest.mkdir(parents=True)
    shutil.copytree(reference/'inputs',dest/'inputs')
    (dest/'deliverables').mkdir()
    env=dict(os.environ, PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE='1',
             PYTHONUTF8='1',MPLCONFIGDIR=str(dest/'build'/'mpl'))
    def run(mod,*args):
        subprocess.run([sys.executable,'-B','-m','experiments.pd3b.'+mod,str(dest),*map(str,args)],
                       check=True,cwd=ROOT,env=env)
    run('audit_inputs')
    run('design','smoke,screen,tune,main,ablation' if full else 'smoke',threads)
    if full:
        run('robust','edge,stress,latency,reference',threads)
        run('safety_net',threads)
        run('common_grid',threads)
        run('confirm',min(5,threads))
        run('results')
        if with_plot:run('plot')
    else:
        run('confirm','test')
    targets=[p.relative_to(dest) for p in sorted((dest/'runs').glob('*/runs.csv'))]
    if full:
        targets+= [p.relative_to(dest) for p in sorted((dest/'summary').glob('*.csv'))]
        targets+= [p.relative_to(dest) for p in sorted((dest/'selection').glob('*.csv'))]
    checks=[]
    for name in targets:
        found=sha(dest/name)
        expected=sha(reference/name) if (reference/name).is_file() else None
        checks.append(dict(path=name.as_posix(),reference=expected,new=found,identical=(expected==found)))
    counts=sum(js(p)['n'] for p in (dest/'runs').glob('*/stamp.json'))
    result=dict(traces=counts,mode='full' if full else 'quick',files=checks,
                byte_identical=all(x['identical'] for x in checks))
    dump(dest/'reproduction.json',result)
    print('Replay count:',counts,'  byte-identical:',sum(r['identical'] for r in checks),'/',len(checks))
    if not result['byte_identical']:
        print('Review reproduction.json. Across platforms check compiler, floating point and newline differences.')
        return 2
    return 0

if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('dest',type=Path,help='fresh directory, must not already exist')
    a.add_argument('--reference',type=Path,default=ROOT,help='folder containing inputs, runs and summary')
    a.add_argument('--threads',type=int,default=4)
    a.add_argument('--full',action='store_true',help='run the 17 stages and compare all results')
    a.add_argument('--no-plot',action='store_true')
    args=a.parse_args()
    sys.exit(reproduce(args.reference,args.dest,args.threads,args.full,not args.no_plot))
