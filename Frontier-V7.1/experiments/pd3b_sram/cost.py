"""Stage-specific timing from the A-X 32-row GEMM scheduler plus explicit SRAM, link and handoff costs."""
from .capacity import *
from experiments.pd16.gemm_plan import _projection
from experiments.pd16.profiles import collective

# Source for the SL/SLCI parameters: the Frontier A-expanded hardware snapshot.
# Direct host-to-DM and a nonblocking switched PP link are conditional modeling assumptions.
MODES={
 'primary':dict(wb=1,ws=80,bw=.70,sl=32.,extra=0.,dispatch='once',proxy='median',weight_route=0.),
 'guard':dict(wb=1,ws=96,bw=.50,sl=24.,extra=.020,dispatch='once',proxy='p95',weight_route=.10),
 'stagehost':dict(wb=1,ws=80,bw=.70,sl=32.,extra=0.,dispatch='each',proxy='median',weight_route=0.),
 'bf16':dict(wb=2,ws=80,bw=.70,sl=32.,extra=0.,dispatch='once',proxy='median',weight_route=0.),
 'slack':dict(wb=1,ws=208,bw=.7,sl=32.,extra=0.,dispatch='once',proxy='median',weight_route=0.),
 'proxymean':dict(wb=1,ws=80,bw=.7,sl=32.,extra=0.,dispatch='once',proxy='mean',weight_route=0.),
}
@lru_cache(None)
def gemm(c,w):
    # Activations/accumulators and 4 KiB double-buffered 32x32 BF16 weight tiles
    # must fit the audited 80 KiB/APE scratch. Resident panels are consumed in tiles.
    try:
        plans=_projection('dm',32,c,w,4)
        eligible=[p for p in plans if p.workspace_bytes_per_ape+4096<=80*1024]
        if eligible:return eligible[0].cycles/1.45e6
    except ValueError:pass
    require(c>32,'no GEMM plan '+str((c,w)))
    a=32*((c//32)//2)
    return gemm(a,w)+gemm(c-a,w)
@lru_cache(None)
def ar(n,h,cards,sl):
    if sl==32.:
        return collective(n,h,cards)
    half=n*h
    return (2*(12+half/1200)+half/1024+2*(55+half/cards/sl)+(cards-1)*half/cards/1024)/1.e6
@lru_cache(None)
def block(cards,n,mode):
    m=MODES[mode];tp=2*cards;q=H//tp;f=aligned(11008//tp);v=aligned(151936//tp)
    sl=m['sl'];dm=47.5136e9*m['bw'];wb=m['wb'];tiles=math.ceil(n/32)
    def mm(c,k,b):
        return max(gemm(c,k)*tiles,2*c*k*n/371e9,(b*c*k+2*n*(c+k))/dm)
    ffn=mm(2*f,H,wb)+6*n*f/dm+mm(H,f,wb)
    qkvo=mm(q+2*K,H,wb)+mm(H,q,wb)
    el=n*(2*4*H+4*(q+K)+4*H)/dm
    att=4*q/371e9+5*(q//K)/23e9
    kv=4*K/dm
    kv_base=kv*n*513 # 512 historical positions plus this step's write
    red=2*ar(n,H,cards,sl)
    # Optional transfer of a fraction of statically striped weights between APCs,
    # charged on a separate 1024 GB/s on-die service.
    redistribution=m['weight_route']*wb*H*(2*q+2*K+3*f)/1024e6
    comp=ffn+qkvo+el+att*n*512+kv_base+red+redistribution+m['extra']
    # Final norm, projection, local maximum and globally winning id.
    head=mm(v,H,2)+2*n*H/dm+n*v/23.e9+ar(n,4,cards,sl)
    head+=m['weight_route']*2*H*v/1024e6
    embed=2*H*n/dm+ar(n,H,cards,sl)
    return (comp,att+kv,head,embed,ffn,qkvo,el,att*n*512,kv_base,red,redistribution)
def edge(n,s,t,ids,mode):
    # Full hidden vectors on the receiving ranks. Fan-out >1 is serialized on a source port.
    copies=max(1,math.ceil(t/s))
    return (55+65+(4 if ids else 2*H)*n*copies/MODES[mode]['sl'])/1.e6
def stages(plan,n,mode,host):
    shape,vocab,layers,slots=plan
    first=0 if vocab=='both' else len(shape)-1
    result=[[host,0.]]
    for j,(cards,L)in enumerate(zip(shape,layers)):
        unit,inc,head,embed=block(cards,n,mode)[:4]
        final=j==len(shape)-1
        t=unit*L+embed*(j==first)+head*final
        if MODES[mode]['dispatch']=='each' and j>0:t+=host
        t+=edge(n,cards,shape[(j+1)%len(shape)],final and vocab=='both',mode)
        result.append([t,inc*L])
    return result
def wire(plan,env,mode):
    shape,vocab,layers,slots=plan;a=MODES[mode]
    shard=9*M;link=34.05;root=26.;dm=47.5136e9*a['bw']
    # Two 9 MiB heads on two rails; one aligned slice per stage per head.
    # One DMA descriptor per slice, 5 us per additional segment.
    send=max(.05+shard/(link*1e6),.05+shard/(root*1e6))+.005*(len(shape)-1)
    base=max(send,env['proxy'][a['proxy']])
    # Separate ingress roots for both heads and both planes. The second root
    # has to cross SLCI. The two meshes fan out at the same time. Different
    # stages use disjoint links. Block all stages during the longest fan-out.
    sliceB=max(layers)*512*4*K
    stop=(12+sliceB/1200+55+sliceB/a['sl'])/1e6
    return dict(send=send,receive=base+stop,stop=stop,share=sliceB/dm/base,
            unpack=.005+2*sliceB/dm,pack=.005*len(shape)+2*shard/3360.e6,read=shard/3360.e6)
def plan_tag(plan,mode):
    shape,vocab,layers,slots=plan
    code=hashlib.sha256(repr(plan).encode('ascii')).hexdigest()[:10]
    return f'{mode}_D{sum(shape)}_PP{len(layers)}_B{slots}_{code}'
def curve(plan,mode,env):
    shape,vocab,layers,slots=plan
    tag=plan_tag(plan,mode);args=MODES[mode]
    detail=mem_detail(tag,shape,vocab,layers,slots,args['wb'],args['ws'])
    nw=wire(plan,env,mode)
    a=[stages(plan,n,mode,env['host']) for n in range(1,slots+1)]
    cost=[sum(b+31.5*n*inc for b,inc in v)for n,v in enumerate(a,1)]
    hint=[]
    for rate in range(0,1+math.ceil(1000/(nw['receive']+nw['unpack'])),5):
        step=cost[0]
        for _ in range(4):
            b=max(1,min(slots,math.ceil(rate*.064*step)))
            step=cost[b-1]
        hint.append(step)
    m=dict(profile=tag,device='SRAM',mode=mode,group=sum(shape),slots=slots,nstage=1+len(shape),width=slots,
           tp='/'.join(str(k*2)for k in shape),layers='/'.join(map(str,layers)),vocab=vocab,
           peak_mib=max(t['allocated_mib_die']for t in detail),external='none',bits=args['wb']*8,**nw)
    return (dict(**m,times=a,costhint=hint),dict(**m,step1=cost[0],stepcap=cost[-1],
              estimated_capacity=min(1000/(nw['receive']+nw['unpack']),max(1000*n/(64*step)for n,step in enumerate(cost,1)))),
              detail)
def prepare(root,mode='primary'):
    env=js(root/'profiles/env.json');a=MODES[mode];p=root/'profiles'
    plans,summary=catalog(a['wb'],a['ws'])
    chosen=[];log=[]
    for d,items in grouped(plans,lambda x:sum(x[0])).items():
        # Above 56 cards per replica the single RX slot bounds useful capacity.
        # Prerank wider replicas by critical path, service ceiling and concurrency.
        def h(x,n):
            m=min(n,x[-1])
            return sum(b+inc*31.5*m for b,inc in stages(x,m,mode,env['host']))
        def cost(x):
            net=wire(x,env,mode)
            return min(1000/(net['receive']+net['unpack']),max(1000*min(b,x[-1])/(64*h(x,b))for b in (16,32,64,96,128)))
        if d<=56:
            keep=set(items)
        else:
            keep={min(items,key=lambda x:h(x,1)),max(items,key=lambda x:(cost(x),-h(x,1)))}
        for x in items:
            tag=plan_tag(x,mode)
            log.append(dict(profile=tag,cards=d,shape='/'.join(map(str,x[0])),layers='/'.join(map(str,x[2])),
                      vocab=x[1],slots=x[3],kept=int(x in keep)))
            if x in keep:chosen.append(x)
    assert len(log)==len(set(x['profile'] for x in log))
    emit(p/f'feasibility_{mode}.csv',summary);emit(p/f'layout_search_{mode}.csv',log)
    pool=[];details=[];curves=[]
    for x in chosen:
        prof,meta,rows0=curve(x,mode,env)
        pool.append(meta);details.extend(rows0);curves.append(prof)
    emit(p/f'candidates_{mode}.csv',pool)
    emit(p/f'memory_{mode}.csv',details)
    save(p/f'curves_{mode}.json',json.dumps(curves,separators=(',',':'),allow_nan=False))
    dump(p/f'params_{mode}.json',a)
    comp=[]
    for c in (2,4,8):
        for n in range(1,129):
            times=block(c,n,mode)
            comp.append(dict(cards=c,batch=n,**dict(zip('layer_ms add_per_history_ms head_ms embedding_ms ffn_ms qkvo_ms element_ms attention_ms kv_sram_ms ar_ms redistribution_ms'.split(),times))))
    emit(p/f'per_layer_{mode}.csv',comp)
    print(mode,'valid shapes',len(log),'curves',len(curves),'stage maps',len(details),'min cards',min(t['group']for t in pool),flush=True)
if __name__=='__main__':
    for tag in (sys.argv[2:] or ['primary']):prepare(Path(sys.argv[1]),tag)
