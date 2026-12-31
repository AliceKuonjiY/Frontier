"""Run from the source root or the unpacked evidence archive. Never modify an existing run."""
import argparse
from pathlib import Path
import os
import shutil
from . import backtest, ingest, reference, study, analysis, robustness, summary_export, overload, check_slo
from .profiles import Tables
from .io_tools import ROOT,sha,js,check,dump

STAGES=('scan','extended','sensitivity','long','replicate','free','risk','free_replicate','risk_confirm','fine','fine_replicate')
def check_inputs(d):
    audit=js(d/'inputs/input_audit.json')
    check((audit['rank_records'],audit['derived_records'],audit['proxy_samples'])==(978,51,800),'different input coverage')
    manifest=d/'inputs/SHA256SUMS.txt'
    if manifest.is_file():
        for item in manifest.read_text(encoding='utf-8').splitlines():
            expected,filename=item.split('  ',1)
            check(Path(filename).name==filename and sha(d/'inputs'/filename)==expected,filename)
    return audit

def main(argv=None):
    parser=argparse.ArgumentParser(description='16 卡纯 PD 对比。先修复校准 KV，按 4B、3B 顺序运行，保留每轮结果。')
    src=parser.add_mutually_exclusive_group()
    src.add_argument('--archive',type=Path,help='AI Lab 原始回填 zip，仅读取数据文件')
    src.add_argument('--inputs',type=Path,help='回填包的已核对数据目录。默认使用复现包中的 inputs')
    src.add_argument('--saved',type=Path,help='已有记录目录，只重做回测、统计和绘图，不需要 C++')
    parser.add_argument('--output',type=Path,required=True,help='新建的输出目录')
    parser.add_argument('--model',choices=('4B','3B','both'),default='both')
    parser.add_argument('--threads',type=int,default=min(10,os.cpu_count()or 1))
    parser.add_argument('--no-plots',action='store_true')
    args=parser.parse_args(argv)
    if not 1<=args.threads<=128:parser.error('--threads 请用 1 至 128')
    d=args.output.resolve()
    if d.exists():parser.error('输出目录已存在。请使用新的目录以保存独立证据。')
    models=['4B','3B'] if args.model=='both' else [args.model]
    if args.archive:
        if not args.archive.is_file():parser.error('未找到原始回填包')
        ingest.import_package(args.archive,d/'inputs')
    else:
        inp=((args.saved/'inputs')if args.saved else (args.inputs or ROOT/'inputs')).resolve()
        if not (inp/'input_audit.json').is_file():parser.error('找不到 inputs。请指定 --inputs 或 --archive')
        if inp==d or inp in d.parents:parser.error('请在输入目录之外生成结果')
        (d/'inputs').mkdir(parents=True)
        for f in sorted(inp.glob('*')):
            if f.is_file()and (f.suffix in ('.csv','.json')or f.name=='SHA256SUMS.txt'):
                shutil.copyfile(f,d/'inputs'/f.name)
    audit=check_inputs(d)
    backtest.run(d)
    for m in models:
        tab=Tables(d,m);tab.export()
        if args.saved:
            folder=args.saved/'results'/m
            for stage in STAGES+('stress','stress_confirm','overload','overload_confirm','reference'):
                source=folder/stage
                target=d/'results'/m/stage;target.mkdir(parents=True)
                for n in ('stamp.json','profiles.csv','design.json','runs.csv','parity.csv'):
                    if (source/n).is_file():shutil.copyfile(source/n,target/n)
                check(sha(target/'runs.csv')==js(target/'stamp.json')['output'],'saved runs '+stage)
            study.sweep(tab)
        else:
            reference.verify(tab,args.threads)
            for stage in STAGES:
                jobs,clock=study.points(tab,stage)
                study.execute(tab,stage,jobs,clock,args.threads)
        if m=='3B':reference.holdout3(tab)
        analysis.analyze(d,m)
        if args.saved:robustness.assess(d,m)
        else:robustness.run(d,m,args.threads)
        if args.saved:overload.assess(d,m)
        else:overload.run(d,m,args.threads)
        if not args.no_plots:
            from .figures import fg
            for kind in ['fixed','free']:fg(d,m,kind)
    summary_export.export(d,models)
    check_slo.alternatives(d,models)
    dump(d/'run_info.json',dict(models=models,input_sha256=audit['archive_sha256'],mode='saved'if args.saved else 'run',
        cpp=sha(ROOT/'frontier/engine/pd_replay.cpp'),threads=args.threads,plots=not args.no_plots))
    print('完成',d,flush=True)

if __name__=='__main__':main()

