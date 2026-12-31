"""Extra confirmation of fixed deployments; do not tune on confirmation results."""
from .results import *
from .wide import TEST2
from .burst import SEEDS
from .products import DEV
def selections(root):
    extra={(64,'GPU'):(6808,6800,6792),(32,'SRAM'):(640,636,632),(128,'SRAM'):(2640,2624),
           (64,'SRAM'):(1296,1288,1280)}
    for n in NUM:
        for dev in ('GPU','SRAM'):
            a=valid_sets(root,dev,n)
            long={Job.of(r):r for r in rows(root/'selection'/f'recheck_{dev}_{n}.csv')}
            peak=choose_peak(a)[0]
            ok={Job.of(r):r for r in a if r['valid'] and Job.of(r)in long and long[Job.of(r)]['valid']}
            x=max(ok,key=lambda t:t.qps)
            jobs=[x]
            for q in extra.get((n,dev),()):
                # Same P/D group, scheduler, batch cap and layout at each lower rate.
                y=replace(x,qps=q)
                require(any(Job.of(r)==y and r['valid'] for r in a),'missing lower point')
                jobs.append(y)
            yield dev,n,jobs
def run(root,threads):
    for dev,n,jobs in selections(root):
        env,z=get(root,dev)
        for tag,clock,reference in [('deep',(20,360,10,LONG),'recheck'),('repeat',(10,120,5,SEEDS),'burst'),('final',TEST2,None)]:
            planned=jobs
            if reference:
                used=set(map(Job.of,rows(root/'selection'/f'{reference}_{dev}_{n}.csv')))
                planned=[x for x in jobs if x not in used]
            if planned:batch(root,f'{tag}_{dev}_{n}',env,z,planned,clock,threads)
def draw(root):
    output=[];allrows=[];best={}
    for dev,n,jobs in selections(root):
        index={Job.of(v):v for v in valid_sets(root,dev,n)}
        def lookup(tags):
            return {Job.of(r):r for t in tags if (f:=root/'selection'/f'{t}_{dev}_{n}.csv').exists() for r in rows(f)}
        a,b,c=lookup(('recheck','deep')),lookup(('burst','repeat')),lookup(('final',))
        for x in jobs:
            v=[d[x]for d in (index,a,b,c)]
            require([r['n']for r in v]==[10,10,30,10],'60 trials')
            ref=v[0];counts=[r['passed'] for r in v]
            raw=dict(total=n,device=dev,**{k:v for k,v in x.meta().items()if k not in ('total','device')},main=counts[0],long=counts[1],extra=counts[2],independent=counts[3],
                     passed=sum(counts),worst=max(r['worst95']for r in v),tps=ref['tps'],user=ref['user'],e2e=ref['e2e'],
                     across_tps=sum(r['tps']*r['n']for r in v)/60)
            allrows.append(raw)
            for size in (50,60):
                if sum(counts[:3 if size==50 else 4])==size:
                    best.setdefault((n,dev,size),raw)
            primary=n,dev
            if n==32 and dev=='SRAM' and x.qps==640:
                u=next(r for r in rows(root/'selection/wide20_SRAM_32_test.csv')if Job.of(r)==x)
                require(u['passed']==c[x]['passed'] and u['worst95']==c[x]['worst95'],'identical replay must not be double counted')
    for r in allrows:
        n,dev=r['total'],r['device']
        output.append({'总卡数':n,'系统':DEV[dev],'P卡':r['p'],'D卡':r['d'],'QPS':r['qps'],
            '主窗口通过_10':r['main'],'长窗口通过_10':r['long'],'追加压力通过_30':r['extra'],'扩大搜索种子通过_10':r['independent'],
            '60轮通过数':r['passed'],'最差轮首字P95_ms':r['worst'],'主窗口整机token每秒':r['tps'],'60轮等权平均整机token每秒':r['across_tps'],
            '50轮入选':int(best[n,dev,50]==r),'60轮入选':int(best[n,dev,60]==r),'布局':r['profile']})
    require(len(set(CHECK+LONG+SEEDS+TEST2[-1]))==60,'60 different histories')
    emit(root/'summary/confirm.csv',allrows)
    emit(root/'deliverables/16_固定配置60轮复核.csv',output)
    selected=[]
    for n in NUM:
        line={'总卡数':n}
        for dev,label in (('GPU','同构'),('SRAM','异构')):
            a=best[n,dev,60]
            for cn,k in [('QPS','qps'),('P卡','p'),('D卡','d'),('副本数','replicas'),('主窗口吞吐token每秒','tps'),
                         ('每用户token每秒','user'),('平均端到端ms','e2e'),('60轮中最差首字P95_ms','worst'),
                         ('60轮平均吞吐token每秒','across_tps'),('解码批上限','cap'),('调度在途最少','least'),
                         ('流水微批数','lanes'),('合格轮数','passed'),('解码布局','profile')]:
                line[label+cn]=a[k]
            line[label+'每副本卡数']=a['d']//a['replicas']
        for k,t in [('主窗口','tps'),('60轮均值','across_tps')]:
            line[k+'异构吞吐增益%']=gain(best[n,'GPU',60][t],best[n,'SRAM',60][t])
        selected.append(line)
    emit(root/'deliverables/17_60轮通过的最高吞吐与配比.csv',selected)
    return allrows,best
if __name__=='__main__':
    root=Path(sys.argv[1])
    run(root,int(sys.argv[2]))
    a,b=draw(root);print([(k,v['qps'])for k,v in b.items()])
