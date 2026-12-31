"""Service curves for Qwen2.5-3B pure PD. All timings use ms, all sizes use bytes.
GPU cycles include whole graph execution. HPP2 times are analytical; no H200
attention latency is ever used as an HPP2 attention kernel measurement.
"""
from dataclasses import dataclass
from functools import lru_cache
from math import ceil
from pathlib import Path
from statistics import median
from experiments.pd16.io_tools import check,close,data,dump,write,js
from experiments.pd16.profiles import Tables,align,matmul,collective,MIB
from .kv_layout import KVLayout,PAYLOAD,SHARD,MAX_SHARD
from .audit_inputs import check_frozen

GPU_BW=4800.0  # GB/s/card, https://www.nvidia.com/en-us/data-center/h200/
MEM_BW={'GPU':GPU_BW,'HBM':5000.0,'DDR':500.0}
SIZE={'GPU':141e9,'HBM':192e9,'DDR':32e9}
LAYERS=36
HIDDEN=2048
VOCAB=151936
HEAD=128

@dataclass(frozen=True)
class Layout:
    p: int
    tp: int
    device: str
    cap: int
    total: int=16
    def __post_init__(self):
        check(self.total==16, 'this phase only: 16 physical cards, no scale runs')
        check(2<=self.p<self.total and self.p%2==0,'prefill TP2')
        check(self.device in MEM_BW and self.cap in (8,16,32,64,128),'memory and batch')
        check(self.tp in ((2,) if self.device=='GPU' else (2,4,8,16)),'D parallelism')
        check(self.nd>=1 and self.np*2+self.nd*self.group==self.total,'physical card budget')
    @property
    def group(self):return self.tp if self.device=='GPU' else self.tp//2
    @property
    def np(self):return self.p//2
    @property
    def nd(self):return (self.total-self.p)//self.group
    @property
    def key(self):return f'{self.device}_P{self.p}D{self.total-self.p}_TP{self.tp}_R{self.nd}_B{self.cap}'

@dataclass(frozen=True)
class Policy:
    wire: str='packed'
    overlap: str='async'
    balance: str='round'
    bw: float=.70              # sustained fraction of peak memory bandwidth
    dma: float=1.0             # multiplier on pack/unpack cost
    penalty_us: float=0.0      # per-layer HPP2 residual, not in the lab package
    frag: float=1.0            # transferability of the scatter premium to HPP2
    proxy: str='median'
    host: float=1.
    fence_us: float=10.
    context: float=1.          # marginal H200 history correction, 0 for frozen 512
    tied_bytes: int=2
    def __post_init__(self):
        check(self.wire in ('scatter','packed') and self.overlap in ('serial','half','async'),'KV policy')
        check(self.balance in ('round','least') and .1<=self.bw<=1. and self.dma>0,'resource range')
        check(self.frag>=0 and self.tied_bytes in (1,2) and self.host>0 and self.penalty_us>=0,'cost bounds')
        check(self.proxy in ('median','mean','host','p95'),'receiver proxy statistic')
    @property
    def key(self):return self.wire+'_'+self.overlap+'_'+self.balance

@lru_cache(None)
def blocked_matmul(c,w):
    # If the output panel does not fit the A-X local matrix planner (e.g.
    # the TP2 vocabulary head), split the columns and pay each panel launch.
    try:return matmul(c,w)
    except ValueError:
        if c<=32:raise
        left=32*((c//32)//2)
        return blocked_matmul(left,w)+blocked_matmul(c-left,w)

@lru_cache(None)
def rank_memory(tp,emb_bytes):
    q=HIDDEN//tp;k=HEAD;sh=align(11008//tp)
    main=LAYERS*HIDDEN*(2*q+2*k+3*sh)
    embed=align(VOCAB//tp)*HIDDEN*emb_bytes
    # Tied vocabulary table stored once. Per-layer replicated input + post norms,
    # QKV bias, final norm and 4 FP32 matrix scaling parameters per layer.
    other=LAYERS*(2*(2*HIDDEN+q+2*k)+4*4)+HIDDEN*2
    total=main+embed+other
    return dict(matrix_B=main,embedding_B=embed,other_B=other,weights_B=total,
        physical_sram_B=192*MIB,bank_reserve_B=22*MIB,working_reserve_B=10*MIB,
        resident_B=min(160*MIB,total),stream_B=max(0,total-160*MIB),
        history_B=SHARD,max_kv_B=MAX_SHARD)

def allreduce(n,h,cards):
    if cards==1:
        half=n*h
        return (2*(12+half/1200)+half/1024)/1e6
    return collective(n,h,cards)

class Model:
    def __init__(self,folder):
        self.folder=Path(folder);self.inputs=self.folder/'inputs'
        check_frozen(self.inputs)
        self.t=Tables(self.folder,'3B')
        check(self.t.m.payload()==PAYLOAD==18874368,'GQA payload')
        self.micro={r['micro_id']:r for r in data(self.inputs/'03_microbench.csv')}
        self.frag=self.micro['M04']['e2e_p50_ms']-self.micro['M06']['e2e_p50_ms']
        assert self.frag>0
        self.gpu_scatter=self.t.x22-self.t.m06*.75
        self.samples={}
        for route in ['Direct','HostBounce']:
            self.samples[route]=[x['ms'] for x in data(self.inputs/'proxy_samples.csv')
                if x['tokens']==128 and x['tp']==16 and x['route']==route]
            check(len(self.samples[route])==20,'18 MiB proxy samples')
            close(median(self.samples[route]),self.t.proxies[route,128])
        self.proxy={'median':median(self.samples['Direct']),'mean':sum(self.samples['Direct'])/20,
                    'p95':sorted(self.samples['Direct'])[18], 'host':median(self.samples['HostBounce'])}
    @lru_cache(None)
    def comm(self,device,tp,u):
        shape=KVLayout(u.wire,tp); packed=u.wire=='packed'
        cards=tp if device=='GPU' else tp//2
        # Two P TP2 ranks send one 9 MiB shard each, paired rails on a 4-card
        # leaf shared by all its replicas. Each leaf has a single 2-rail slot.
        # One-card HPP2 has one x8 host entry, so both heads traverse it.
        net_ms=.050+SHARD/(34.05*1e6)
        pcie_ms=.050+PAYLOAD/(min(cards,2)*26.*1e6) if device!='GPU' else 0.
        send=max(net_ms,pcie_ms)
        sl=slci=0.
        if device=='GPU':
            input_ms=self.gpu_scatter-(self.frag if packed else 0.)
            anchor='H200_X22_M06_scaled'
            write_bw=GPU_BW*.7
        else:
            # Proxy is a measured prepared, nearly contiguous flow, with
            # receiver copies already included. Do not subtract M04-M06
            # from the proxy. A scattered layout may pay that premium in
            # addition, tested again with no premium at all.
            input_ms=self.proxy[u.proxy]+(0 if packed else u.frag*self.frag)
            anchor='H200_proxy_18MiB_'+u.proxy
            if cards>=4:
                # Each root fans its head to one plane of its same-head peers.
                # One 32 GB/s port per peer in parallel. The planes then sync.
                check(cards//2-1<=7,'SL port budget')
                sl=(55+SHARD/32)/1e6
            slci=(12+SHARD/1200)/1e6
            write_bw=MEM_BW[device]*u.bw/2
        # Preserve the whole proxy duration as connector+transport. The
        # topology-specific fanout is an explicit conservative surcharge.
        receive=max(send,input_ms,SHARD/(write_bw*1e6))+sl+slci
        # The two P ranks pack in parallel, every D rank unpacks in parallel.
        # Each materialization reads and writes the data exactly once.
        source_bw=GPU_BW*.7
        pack=u.dma*(.005+2*SHARD/(source_bw*1e6)) if packed else 0.
        unpack=u.dma*(.005+2*SHARD/(write_bw*1e6)) if packed else 0.
        read_cost=SHARD/(source_bw*1e6)
        fraction=SHARD/(receive*write_bw*1e6)
        check(0<fraction<1,'memory throughput bound')
        return dict(anchor=anchor,logical_B=PAYLOAD,dest_B=SHARD*tp,
             descriptors_per_rank=shape.descriptors,buffer_per_rank_B=shape.buffer_per_rank,
             input_ms=input_ms,send_ms=send,net_ms=net_ms,pcie_floor_ms=pcie_ms,
             sl_ms=sl,slci_ms=slci,rx_ms=receive,pack_ms=pack,unpack_ms=unpack,read_ms=read_cost,
             dma_share=fraction,visible_ms=min(receive,u.fence_us/1000),
             gate={'serial':1.,'half':.5,'async':0.}[u.overlap],write_GBs=write_bw,
             total_ms=read_cost+pack+receive+unpack)
    @lru_cache(None)
    def cost(self,device,tp,n,u):
        if device=='GPU':
            # 512 history already included in measured graph. For 0..63 newly
            # emitted tokens, prorate only the measured attention component.
            extra=u.context*self.t.gpuatt[2][n]/(512*n)
            return dict(step_ms=self.t.D[2][n],extra_ms=extra,attn_512_ms=self.t.gpuatt[2][n])
        phy=rank_memory(tp,u.tied_bytes)
        L=36;h=HIDDEN;sh=align(11008//tp);q=h//tp;k=HEAD
        # A 32-row A-X matrix schedule and SOL bound for the Qwen2.5-3B shapes.
        bps=MEM_BW[device]*1e6*u.bw/2
        weight=phy['stream_B']/bps
        per=4*k*L/bps
        history=per*n*512;save=per*n
        tiles=ceil(n/32)
        def mm(c,w):return blocked_matmul(c,w)*tiles
        def proj(c,w):return max(mm(c,w),2*c*w*n/371e9,(c*w+2*(c+w)*n)/47.5136e9)
        up,act,dn=self.t.ffn(tp,n)
        ffn=L*(max(up,mm(2*sh,h))+act+max(dn,mm(h,sh)))
        qkvo=L*(proj(q+2*k,h)+proj(h,q))
        logits=proj(align(VOCAB//tp),h)
        attn_per=L*(4*q/371e9+5*(q//HEAD)/23e9)
        math=attn_per*512*n
        element=L*n*(2*4*h+4*(q+k)+4*h)/47.5136e9+2*n*h/47.5136e9
        ar=2*L*allreduce(n,h,tp//2)+allreduce(n,4,tp//2)
        # Steady-state cost of routing selected ids, norms, launch gap and sensitivity.
        gap=self.t.gap*u.host
        residual=u.penalty_us*L/1000.
        step=sum([weight,history,save,ffn,qkvo,logits,math,element,ar,gap,residual])
        return dict(step_ms=step,extra_ms=per+attn_per,weight_ms=weight,history_ms=history,
          save_ms=save,ffn_ms=ffn,qkvo_ms=qkvo,logits_ms=logits,attention_math_ms=math,
          element_ms=element,collective_ms=ar,dispatch_ms=gap,residual_ms=residual)
    def maxlive(self,c,u):
        # 20% off-chip headroom; one packed buffer per rank is serialized by D.
        # An additional full 576-token slot covers the active incoming transfer.
        buf=KVLayout(u.wire,c.tp).buffer_per_rank
        if c.device=='GPU':
            free=SIZE['GPU']*.8-4*1024**3-buf
        else:
            free=SIZE[c.device]*.8/2-rank_memory(c.tp,u.tied_bytes)['stream_B']-buf
        return int(free//MAX_SHARD)-1
    @lru_cache(None)
    def curve(self,device,tp,bw,penalty,host,context,emb):
        u=Policy(bw=bw,penalty_us=penalty,host=host,context=context,tied_bytes=emb)
        return [self.cost(device,tp,n,u) for n in range(1,129)]
    def serialize(self,c,u):
        k=self.comm(c.device,c.tp,u)
        row=[c.np,c.nd,c.cap,c.group,int(u.balance=='least'),self.t.ingress,self.t.close,self.t.tail,
             k['rx_ms'],k['send_ms'],k['gate'],self.t.ready,k['pack_ms'],k['unpack_ms'],
             k['read_ms'],k['dma_share'],k['visible_ms']]
        for n in range(1,9):row.extend([self.t.P[n],self.t.handoff[n]])
        for r in self.curve(c.device,c.tp,u.bw,u.penalty_us,u.host,u.context,u.tied_bytes):
            row.extend([r['step_ms'],r['extra_ms']])
        check(len(row)==289 and min(row)>=0,'nonnegative profile')
        return ' '.join(map(str,row))
    def export(self):
        root=self.folder/'profiles'
        devices=[('GPU',2)]+[(m,t)for m in ('HBM','DDR')for t in (2,4,8,16)]
        write(root/'links.csv',[dict(device=m,tp=t,wire=mode,**self.comm(m,t,Policy(wire=mode))) for m,t in devices for mode in ('scatter','packed')])
        write(root/'memory.csv',[dict(tp=tp,card_count=tp//2,tied_weight_bytes=emb,**rank_memory(tp,emb)) for tp in (2,4,8,16) for emb in (1,2)])
        write(root/'decode_hpp2.csv',[dict(device=m,tp=t,batch=i+1,**r) for m,t in devices[1:] for i,r in enumerate(self.curve(m,t,.70,0,1,1,2))])
        write(root/'decode_h200.csv',[dict(device='GPU',tp=2,batch=i+1,capture=self.t.captures[2][i+1],**r) for i,r in enumerate(self.curve('GPU',2,.70,0,1,1,2))])
        write(root/'prefill_h200.csv',[dict(batch=i,tp=2,cycle_ms=self.t.P[i],submit_gap_ms=self.t.handoff[i])for i in range(1,9)])
        dump(root/'constants.json',dict(h200_bw_source='https://www.nvidia.com/en-us/data-center/h200/',
            external_GBps_per_card=MEM_BW,memory_bytes=SIZE,used_bw=.70,h200_model_gap_ms=self.t.gap,
            source='AI Lab 02 Qwen2.5-3B H200 TP2 + X22, M04/M06 and H200 transfer proxies',
            kv_ready_ms=self.t.ready,ingress_ms=self.t.ingress,tail_ms=self.t.tail,close_ms=self.t.close,
            h200_scattered_3b_estimate_ms=self.gpu_scatter,scatter_premium_ms=self.frag,
            proxy_ms=self.proxy,pack_launch_us=5,visibility_us=10,shard=SHARD,payload=PAYLOAD))
