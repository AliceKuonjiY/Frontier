"""Portable reproduction entry. Only writes into a previously unused directory."""
from .allpd import *
from .report_pd import create,split_evidence
from .audit_pd import reference_test,validate
from .audit_inputs import check_frozen,validate as audit_shapes
FAMILIES=('grid','controls','risk')

def launch(ref,dest,threads,quick,plot):
    check(not dest.exists() and ref/'inputs' not in dest.parents,'a new output directory outside inputs is required')
    check(1<=threads<=128,'worker thread count')
    check_frozen(ref/'inputs')
    dest.mkdir(parents=True)
    shutil.copytree(ref/'inputs',dest/'inputs')
    audit_shapes(dest/'inputs')
    os.environ['MPLCONFIGDIR']=str(dest/'build'/'mpl')
    model=Model(dest)
    model.export()
    dump(dest/'profiles'/'roundtrip.json',roundtrip())
    reference_test(model)
    if quick:
        # Replay every P/D split for a subset of the original loads, with all
        # policies, and confirm the selected plans on untouched arrivals.
        from . import allpd as impl
        loads={100,300,900}
        if (ref/'summary'/'peaks.csv').exists():
            loads.update(a['qps']for a in data(ref/'summary'/'peaks.csv') if a['track']==PRIMARY and a['user_minimum']==0)
        impl.GRID=tuple(sorted(loads))
        impl.CONTROL=(100,300)
        impl.RISK=(100,)
    for label in FAMILIES:
        screen(model,label,threads)
        optimize(model,label,threads)
    if not quick:longcheck(model,min(6,threads))
    create(model,FAMILIES)
    for label in FAMILIES:split_evidence(model,label)
    integrity=validate(model)
    if plot and not quick:
        from .plot import figure
        figure(dest)
    return compare_existing(ref,dest,quick,integrity)

def compare_existing(ref,dest,quick=False,integrity=None):
    model=Model(dest)
    if integrity is None:
        integrity=validate(model)
    same=[]
    if quick:
        for label in FAMILIES:
            for phase in ('train','tune','rank','test'):
                name=label+'_'+phase
                a=data(dest/'summary'/(name+'.csv'))
                b={key(r):r for r in data(ref/'summary'/(name+'.csv'))}
                count=sum(r==b.get(key(r)) for r in a)
                same.append(dict(stage=name,rows=len(a),matching=count,identical=count==len(a)))
            rc=selected(model,label)
            orig=selected(Model(ref),label)
            hits=sum(r==orig.get(k)for k,r in rc.items())
            same.append(dict(stage=label+'_selected',rows=len(rc),matching=hits,identical=hits==len(rc)))
    else:
        for directory,pattern in [('runs','*/runs.csv'),('selection','*.csv'),('summary','*.csv')]:
            for file in sorted((dest/directory).glob(pattern)):
                name=file.relative_to(dest)
                actual=sha(file)
                expected=sha(ref/name)if (ref/name).exists() else None
                same.append(dict(stage=name.as_posix(),reference=expected,local=actual,identical=actual==expected))
    report=dict(mode='quick' if quick else 'full',total=integrity['total'],comparisons=same,match=all(a['identical']for a in same))
    dump(dest/'reproduction.json',report)
    print('Reproduction:',report['mode'],report['total'],'replays, all compared outputs identical:',report['match'])
    if not report['match']:
        print('Inspect reproduction.json. Compiler, floating point or file formatting may differ across platforms.')
        return 2
    return 0
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('dest',type=Path,help='New destination for generated evidence')
    ap.add_argument('--reference',type=Path,default=ROOT)
    ap.add_argument('--threads',type=int,default=8)
    ap.add_argument('--quick',action='store_true')
    ap.add_argument('--no-plot',action='store_true')
    ap.add_argument('--verify-existing',action='store_true',help='Recheck an already completed output directory')
    args=ap.parse_args()
    if args.verify_existing:
        sys.exit(compare_existing(args.reference.resolve(),args.dest.resolve(),args.quick))
    sys.exit(launch(args.reference.resolve(),args.dest.resolve(),args.threads,args.quick,not args.no_plot))
