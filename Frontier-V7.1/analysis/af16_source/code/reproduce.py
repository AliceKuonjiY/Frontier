"""Entry point for the packaged comparison. Never overwrites an existing run."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

CODE=Path(__file__).resolve().parent
PY=[sys.executable,'-B','-u','-X','utf8']

def call(*args,cwd=CODE):
    cmd=PY+list(map(str,args))
    print('>',subprocess.list2cmdline(cmd),flush=True)
    subprocess.run(cmd,cwd=cwd,check=True)

def main():
    p=argparse.ArgumentParser(description='16 卡 AF 泊松前沿复现。未指定模式时只读校验随包数据。')
    p.add_argument('mode',nargs='?',default='verify',choices=('verify','smoke','redraw','full'))
    p.add_argument('--workers',type=int,default=min(8,max(1,(os.cpu_count() or 2)-2)))
    p.add_argument('--out',type=Path,help='一个尚不存在的新输出目录')
    p.add_argument('--data',type=Path,help='verify 或 redraw 的数据目录，默认为随包 data')
    a=p.parse_args()
    if not 1<=a.workers<=61:
        p.error('请使用 1 到 61 个工作进程')
    if a.mode in ('full','smoke') and a.data:
        p.error('--data 只用于校验与重绘')
    data=(a.data or CODE.parent/'data').resolve()
    os.environ.update(PYTHONDONTWRITEBYTECODE='1',PYTHONUTF8='1',OPENBLAS_NUM_THREADS='1',
                      OMP_NUM_THREADS='1',MPLBACKEND='Agg')
    if a.mode=='verify':
        if a.out:
            p.error('verify 模式只读，无需 --out')
        call('verify.py','--data',data)
        return
    if a.out is None:
        p.error('请用 --out 指定新目录')
    out=a.out.resolve()
    if out.exists():
        p.error('输出目录已经存在，请使用新的目录名')
    work=out/'work'
    work.mkdir(parents=True)
    os.environ['MPLCONFIGDIR']=str(work/'mpl')
    if a.mode in ('full','smoke'):
        data=out/'data'
        opts=['--out',data,'--work',work,'--workers',a.workers]
        call('replay.py','compile',*opts)
        call('replay.py','smoke',*opts)
        if a.mode=='smoke':
            print('Smoke passed')
            return
        call('-m','experiments.qps.online','--workers',a.workers,'--output',data/'Q3_original',
             '--no-plots',cwd=CODE/'v71')
        call('run_primary.py','--out',data,'--workers',a.workers)
        call('replay.py','dense',*opts)
        call('robustness.py','--stage','all',*opts)
        call('confirm.py',*opts)
        call('compare.py','--out',data)
        call('verify.py','--data',data,'--report',data/'verification.json')
    call('figures.py','--data',data,'--out',out)
    call('viewer.py','--data',data,'--out',out)
    print('Output',out)

if __name__=='__main__':
    main()
