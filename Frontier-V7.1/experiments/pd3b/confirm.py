"""Post-selection, longer replays. This script does not replace any selected configuration."""
from .design import *
from .results import join
import array

LONGER=Clock(20,360,10,(6101,6131,6197,6211,6257,6271,6299,6311,6361,6397))

def confirm(m,threads):
    selected=join(m.folder,'edge','edge','track')
    nom=join(m.folder,'main','frozen','track')
    selected.update(nom)
    pts=[]
    for dev in DEVICES:
        rows=[r for (track,d,q),(r,_) in selected.items() if track=='packed'and dev==d and r['valid']]
        peak=max(rows,key=lambda r:r['tps'])
        c,u,load,_=make(peak)
        for q in (load-25,load-10,load-5,load,load+5):
            pts.append((c,u,q,'frozen_peak'))
        for q in (100,300):
            c,u,_,_=make(selected['packed',dev,q][0])
            pts.append((c,u,q,'frozen_load'))
    rows=report(m,'longcheck',run(m,'longcheck',pts,LONGER,threads))
    write(m.folder/'deliverables'/'长窗口复核.csv',[{'设备':r['device'],'配置':r['config'],'QPS':r['qps'],
      '合格轮数':r['passed'],'统计窗口秒':LONGER.window,'最差轮P95首字_ms':r['worst95'],'单用户速度':r['user'],
      '整机吞吐':r['tps'],'端到端_ms':r['e2e']}for r in rows])

def single_request(m):
    # A deterministic independently calculated latency check without queuing.
    dst=m.folder/'checks';dst.mkdir(parents=True,exist_ok=True)
    v=array.array('d',[.010,5.])
    if sys.byteorder!='little':v.byteswap()
    (dst/'one.bin').write_bytes(v.tobytes())
    idx=[(Layout(8,t,dev,8),Policy(w,ov))for dev in DEVICES for t in ((2,)if dev=='GPU' else (2,4,8,16))
       for w in ('packed','scatter')for ov in ('serial','async')]
    text=[f'1 {len(idx)} {len(idx)}','2 one.bin']+[m.serialize(c,u) for c,u in idx]
    text.extend(f'{i} {i} 0 1 0 1 0' for i in range(len(idx)))
    (dst/'one.txt').write_text('\n'.join(text)+'\n',encoding='ascii')
    subprocess.run([str(build(m.folder)),'one.txt','one.csv','1'],cwd=dst,check=True)
    rows=data(dst/'one.csv')
    check(len(rows)==len(idx),'singleton test count')
    for r,(c,u) in zip(rows,idx):
        link=m.comm(c.device,c.tp,u);step=m.cost(c.device,c.tp,1,u)
        ttft=m.t.ingress+m.t.P[1]+m.t.handoff[1]+link['total_ms']+m.t.ready+step['step_ms']+m.t.tail
        tpot=step['step_ms']+32*step['extra_ms']
        close(r['ttft'],ttft,'singleton TTFT');close(r['tpot'],tpot,'singleton TPOT')
        close(r['e2e'],ttft+63*tpot+m.t.close,'singleton e2e')
        check(r['trace_n']==r['kv_count']==1 and r['tokens']==64 and r['arrivals']==1,'singleton trace')
    print('One request: 36 independent latency and payload checks passed.')
    return len(idx)

if __name__=='__main__':
    m=Model(Path(sys.argv[1]))
    single_request(m)
    if sys.argv[2]!='test':confirm(m,int(sys.argv[2]))
