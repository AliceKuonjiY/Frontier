"""Whole decoder costs and one-off KV hand-off. Time in ms, bytes before encoding."""
from .io_tools import *
from .gemm_plan import _projection
from frontier.performance.gpu import interpolate
from frontier.performance.kv_policy import read_services
from frontier.performance.performance import PerformanceModel
from frontier.engine.deployment import Layout
from functools import lru_cache
from math import ceil
MIB=2**20
TOP=128
def align(n,a=32):return ceil(n/a)*a

@dataclass(frozen=True)
class Model:
    name:str
    hidden:int
    ff:int
    q:int
    kv:int
    head:int=128
    layers:int=36
    vocab:int=151936
    def payload(self,ctx=512):return self.layers*2*self.kv*self.head*2*ctx

@dataclass(frozen=True)
class LayoutPD:
    p:int=8
    tp:int=2
    memory:str='GPU'
    cap:int=32
    def __post_init__(self):
        check(self.p%2==0 and self.p>=2 and self.p<=14,'physical prefill cards')
        check(self.memory in ('GPU','DDR','HBM'),'memory variant')
        check(self.tp in ((1,2,4,8)if self.memory=='GPU'else (8,16)),'TP shape support')
        check(self.cap in (8,16,32,64,128)and (16-self.p)%self.group==0,'PD layout')
        check(self.np*2+self.nd*self.group==16 and self.nd>=1,'physical budget')
    @property
    def group(self):return self.tp if self.memory=='GPU'else self.tp//2
    @property
    def np(self):return self.p//2
    @property
    def nd(self):return (16-self.p)//self.group
    @property
    def key(self):return f'{self.memory}_P{self.p}D{16-self.p}_TP{self.tp}_B{self.cap}'

@dataclass(frozen=True)
class Param:
    label:str='base'
    block:float=1.
    bw_util:float=.70
    route:str='Direct'
    sender:str='wire'
    dispatch:str='ready'
    factor:float=1.
    no_floor:bool=False
    gap_mult:float=1.
    variant:str='std'
    def __post_init__(self):
        check(0<=self.block<=1 and 0<self.bw_util<=1 and self.factor>=1 and self.gap_mult>=0,'scenario')
        check(self.sender in ('wire','serial')and self.dispatch in ('ready','reserve'),'queue')
        check(self.route in ('Direct','HostBounce'),'path')

def pw(x,y,n):
    """Piecewise-linear interpolation inside the supplied domain only."""
    axis=sorted(x);check(min(axis)<=n<=max(axis),'interpolation support')
    return interpolate(axis,[y[b]for b in axis],n)
def fwd3(inp):
    # Kernels check units and input geometry. Whole-graph measurements include those kernels.
    rows=data(inp/'q25_gpu.csv')
    check(len(rows)==19 and all(x['status']=='measured'and x['tp']==2 for x in rows),'3B GPU calibration')
    dec={x['batch']:x for x in rows if x['phase']=='decode'}
    pre={x['batch']:x for x in rows if x['phase']=='prefill'}
    probe={x['batch_size']:x for x in data(inp/'q25_attn.csv') if x['is_prefill']=='False' and x['kv_cache_size']==512}
    lin={x['num_tokens']:x for x in data(inp/'q25_linear.csv') if x['num_tensor_parallel_workers']==2}
    check(len(dec)==len(probe)==14 and len(pre)==5,'3B forward samples')
    for n,r in dec.items():
        item=probe[n];check(item['n_q_head']==16 and item['n_kv_head']==2 and item['num_tensor_parallel_workers']==2,'attention calibration')
        close(1000*item['time_stats.attn_decode.median'],r['attn_core_us'],'us vs ms',.0011)
        close(1000*item['time_stats.attn_kv_cache_save.median'],r['kv_save_us'],'us vs ms',.0011)
        # The linear projection uses the padded CUDA Graph width, attention uses actual requests.
        close(1000*lin[r['graph_tokens']]['time_stats.mlp_up_proj.median'],r['gate_up_us'],'GEMM us',.0011)
    a2=[x['mean_tpot_ms']for x in data(inp/'q25_service.csv') if x['purpose']=='cal_local' and x['run_id'].startswith('A02-') and x['mode']=='light' and x['C']==1]
    check(len(a2)==3,'decode dispatch calibration')
    gap=stats.median(a2)-dec[1]['forward_gpu_ms']
    check(.1<gap<1.5,'dispatch')
    # Retain distinct samples of the 32-token graph. Do not interpolate across a graph boundary.
    step=[0.];capture=[0];attn=[0.]
    for b in range(1,TOP+1):
        width=2**(b-1).bit_length()
        points={n:r for n,r in dec.items() if r['graph_tokens']==width}
        ix=max(b,min(points));fg={n:r['forward_gpu_ms'] for n,r in points.items()}
        cpu={n:sum(r[k]for k in ('schedule_ms','prepare_inputs_ms','sample_ms','process_outputs_ms'))for n,r in points.items()}
        step.append(max(pw(points,fg,ix)+gap,pw(points,cpu,ix)))
        capture.append(width)
        attn.append(36*pw(points,{n:probe[n]['time_stats.attn_decode.median']for n in points},ix))
    pms={b:max(r['forward_gpu_ms'],r['forward_launch_ms'])for b,r in pre.items()}
    return [0.]+[pw(pre,pms,n)+gap for n in range(1,9)],step,gap,capture,attn

@lru_cache(None)
def matmul(columns,k):
    """C4 SRAM execution floor from the archived A-X schedule, one row of 32 tokens."""
    return _projection('projection',32,align(columns),align(k),4)[0].cycles/1.45e6

def collective(n,hidden,devices):
    # Per all-reduce, reduce-scatter and all-gather over two die planes.
    # Intra-card exchanges split and assemble partial sums, inter-card uses one SL/peer.
    # ns = B / (dec. GB/s). Both directions use independent full duplex resources.
    v=2*n*hidden
    check(1<=devices-1<=7,'SL ports')
    half=v/2
    die=2*(12+half/1200)+half/1024
    mesh=2*(55+half/devices/32)+(devices-1)*half/devices/1024
    return (mesh+die)/1.e6

class Tables:
    def __init__(self,d,model):
        self.d=Path(d);self.inp=inp=self.d/'inputs';self.model=model
        check(model in ('4B','3B'),'model')
        self.s=js(ROOT/'data/profiles/service_profile.json')
        self.med=self.s['medians_ms']
        self.gpu=js(ROOT/'data/profiles/gpu_profile.json')
        self.services,self.digest=read_services(inp/'04_replica_service.csv')
        self.x22=next(x.service_ms for x in self.services if x.env_id=='X22')
        self.m06=next(x['device_p50_ms']for x in data(inp/'03_microbench.csv')if x['micro_id']=='M06')
        self.proxies={(r['route'],r['tokens']):r['median_ms'] for r in data(inp/'proxy_rebuilt.csv')if r['tp']==16}
        self.legacy=PerformanceModel(Layout.parse('PD-P8TP2-D8TP2','cross'),7)
        self.line={};self.shape={};self.D={};self.captures={};self.gpuatt={}
        if model=='4B':
            self.m=m=Model('Qwen3-4B',2560,9728,32,8)
            self.gap=self.med['dispatch_gap']
            self.P=[0.]+[self.legacy.cycle('2',n,self.legacy.forward('p',2,n*512,0)) for n in range(1,9)]
            for tp in [1,2,4,8]:
                self.D[tp]=[0.]+[self.legacy.cycle(str(tp),n,self.legacy.forward('d',tp,0,n)) for n in range(1,TOP+1)]
                self.captures[tp]=[0]+[2**(n-1).bit_length()for n in range(1,TOP+1)]
                self.gpuatt[tp]=[0.]+[self.gpu['by_tp'][str(tp)]['decode_attention_ms'][(n-1).bit_length()]for n in range(1,TOP+1)]
            self.line={(r['num_tensor_parallel_workers'],r['num_tokens']):r for r in data(inp/'lpu4_linear_tp16.csv')}
            self.shape={(r['num_tensor_parallel_workers'],r['batch_size'],r['kv_cache_size']):r for r in data(inp/'lpu4_attn_tp16.csv')}
            check(len(self.line)==60 and len(self.shape)==162,'operator mesh')
            for (t,b,k),r in self.shape.items():
                check((r['n_q_head'],r['n_kv_head'],r['n_embd'],r['block_size'])==(32,8,2560,16),'attention shape')
                check(not r['time_stats.attn_decode.median'] and not r['time_stats.attn_kv_cache_save.median'],'new measured rows require timing boundary review')
        else:
            cfg=js(inp/'q25_config.json')
            self.m=m=Model('Qwen2.5-3B-Instruct',cfg['hidden_size'],cfg['intermediate_size'],cfg['num_attention_heads'],cfg['num_key_value_heads'],cfg['hidden_size']//cfg['num_attention_heads'],cfg['num_hidden_layers'],cfg['vocab_size'])
            check((m.q,m.kv,m.layers,m.head,m.hidden,m.ff)==(16,2,36,128,2048,11008)and cfg['tie_word_embeddings'],'3B shape')
            self.P,self.D[2],self.gap,self.captures[2],self.gpuatt[2]=fwd3(inp)
        self.handoff=[0]+[self.legacy.prefill_overhead(b)for b in range(1,9)]
        self.tail=self.legacy.token_tail('d')
        self.ready=self.legacy.kv_ready_ms
        self.ingress=self.legacy.ingress_ms;self.close=self.legacy.close_ms
        self.local=stats.median(r['service_ms']for r in data(inp/'kv_rebuilt.csv')if r['model']==model and (r['run'].startswith(('K01','K03'))or model=='3B'))
    @lru_cache(None)
    def kv(self,c,x):
        # All PD16 comparisons use a separate P and D pool. Each P uses two independent rails.
        # Receiver service already includes transport. Never add wire to measured service.
        total=self.m.payload()
        per=total/min(2,c.tp)
        wire=.05+per/34.05e6
        if c.memory=='GPU':
            check(c.tp in self.D,'GPU TP not profiled')
            if x.variant=='legacy':service=self.med['cross_service'];tag='historic'
            elif self.model=='4B':
                service=self.x22;tag='X22' if c.tp==2 else 'X22-shape-extension'
                if x.variant=='busy':
                    service=stats.median(r['service_ms']for r in data(self.inp/'kv_rebuilt.csv')if r['run'].startswith('K04-'))
                    tag='K04'
            else:
                # Same block/descriptor count (2,304), smaller messages. M06 is the contiguous
                # device duration for a 36 MiB shard. Do not divide connector latency by four.
                service=self.x22-self.m06*(1.-total/75497472)
                tag='X22-fixed-M06-byte-adjusted'
                if x.variant=='same4':service=self.x22;tag='X22-unscaled'
            floor=wire
        else:
            check(c.tp in (8,16),'HPP2 decode ranks')
            cards=c.group
            # A single TP16 receiver fans the two TP2 shards out to 8 physical cards.
            # For 3B the two distinct KV heads must reach multiple cards. Model a
            # parallel scatter from two root cards (one SL per receiving peer).
            entries=min(self.m.kv,cards)
            chip_input=total/entries
            pcie=chip_input/(8*32/8*(128/130)*1e6)
            ext=(total*max(1,c.tp/self.m.kv))/cards/(.5e9 if c.memory=='DDR'else 5e9)/x.bw_util
            floor=max(wire,pcie,ext)
            if self.model=='4B' or x.variant=='same4':
                service=self.proxies[x.route,512];tag='proxy-512-'+x.route
            else:
                check(total==147456*128,'3B equivalence')
                fan=0. if x.variant=='nofan' else (55+chip_input/32)/1.e6
                service=self.proxies[x.route,128]+fan;tag='proxy-128+fanout-'+x.route
            if c.tp!=16:tag+='-shape-extension'
        if x.variant=='oldservice':service=1.607689;tag='historical-timing-counterfactual'
        svc=max(floor,service)
        send=svc if x.sender=='serial' or (x.route=='HostBounce' and c.memory!='GPU') else wire
        return dict(key=tag,logical_bytes=total,serialized_ms=wire,receiver_floor_ms=floor,input_ms=service,service_ms=svc,sender_ms=send,block_ms=x.block*svc)
    def physical(self,tp):
        m=self.m;h=m.hidden
        q=m.q*m.head//tp;k=max(1,m.kv//tp)*m.head
        check(m.q%tp==0 and (tp%m.kv==0 or m.kv%tp==0) and m.ff%tp==0,'head alignment')
        raw=m.layers*h*(2*q+2*k+3*(m.ff//tp))+m.vocab*h//tp
        padded=m.layers*h*(2*q+2*k+3*align(m.ff//tp))+align(m.vocab//tp)*h
        if self.model=='4B':
            close(raw/1.e6,self.line[tp,1]['rank_fp8_weight_mb'],'template rank weights',1e-6)
            check(self.line[tp,1]['weight_streaming_required']=='True','expected spill')
        return dict(tp=tp,groupsize=tp//2,q_per_rank=q//m.head,kv_per_rank=k//m.head,
                    weight_raw_B=raw,weight_padded_B=padded,physical_B=192*MIB,usable_B=170*MIB,
                    reserve_B=10*MIB,resident_B=min(160*MIB,padded),spill_B=max(padded-160*MIB,0),
                    KV_per_rank_B=m.layers*k*4*512,logical_KV_B=m.payload(),copies=max(1,tp//m.kv))
    @lru_cache(None)
    def ffn(self,tp,n):
        m=self.m;h=m.hidden;sh=m.ff//tp
        # A non-empty template cell is a SOL estimate, never a measured kernel sample.
        ops=['mlp_up_proj','mlp_act','mlp_down_proj']
        if self.model=='4B':
            lo=2**(n.bit_length()-1);hi=2**((n-1).bit_length())
            def get(op):
                axis={b:self.line[tp,b]['time_stats.'+op+'.median'] for b in (lo,hi)}
                check(all(self.line[tp,b][op+'_median_source']=='estimated_sol'for b in axis),'FFN provenance')
                return pw(axis,axis,n)
            return tuple(get(op)for op in ops)
        w=h*sh
        return (max(4*n*w/380.1088e9,(2*w+2*n*h+4*n*sh)/47.5136e9),6*n*sh/47.5136e9,
                max(2*n*w/380.1088e9,(w+2*n*sh+2*n*h)/47.5136e9))
    @lru_cache(None)
    def cost(self,tp,mem,n,util,factor,no_floor,gap_mult):
        # Base at a history of 512. The engine adds the exact number of tokens
        # already generated by each sequence to the KV and dot-product work.
        m=self.m;h=m.hidden;sh=align(m.ff//tp);L=m.layers
        if self.model=='4B':
            for ctx in (512,576):
                r=self.shape[tp,2**((n-1).bit_length()),ctx]
                check(r['attention_backend']=='HPP2' and r['profiling_precision']=='BF16','shape')
        phy=self.physical(tp);q=m.q*m.head//tp;k=max(1,m.kv//tp)*m.head
        # FP8 sharded weights, BF16 activations and KV. No lending of SRAM between dies.
        bps=(.5 if mem=='DDR' else 5.)*1e9*util/2
        ext=phy['spill_B']/bps
        perhist=4*k*L/bps
        kv=perhist*n*512
        kvsave=perhist*n
        up,act,dn=self.ffn(tp,n)
        tiles=ceil(n/32)
        def mm(c,w):return 0 if no_floor else matmul(c,w)*tiles
        ffn=L*(max(up,mm(2*sh,h))+act+max(dn,mm(h,sh)))
        def proj(c,w):
            return max(mm(c,w),2*c*w*n/371e9,(c*w+2*(c+w)*n)/47.5136e9)
        qkv=L*proj(q+2*k,h);out=L*proj(h,q)
        logits=proj(align(m.vocab//tp),h)
        # QK and PV contractions, approximate 5 vector ops per softmax element.
        attention_hist=L*(4*q/371e9+5*(q//m.head)/23e9)
        attention=attention_hist*512*n
        element=L*(n*(2*4*h+4*(q+k)+4*h)/47.5136e9)+2*n*h/47.5136e9
        ar=2*L*collective(n,h,tp//2)+collective(n,4,tp//2)
        # Program-independent host gap. No layer overlap, no GPU FFN path or AF traffic.
        chip=(qkv+out+ffn+attention+element+logits)*factor
        step=ext+kv+kvsave+chip+ar+self.gap*gap_mult
        return dict(n=n,tp=tp,memory=mem,util=util,weight_ms=ext,history_ms=kv,save_ms=kvsave,
                    attention_math_ms=attention*factor,ffn_ms=ffn*factor,projections_ms=(qkv+out)*factor,
                    element_ms=element*factor,logits_ms=logits*factor,collective_ms=ar,dispatch_ms=self.gap*gap_mult,
                    step_ms=step,extra_per_history_ms=perhist+attention_hist*factor)
    def curve(self,c,x):
        if c.memory=='GPU':return self.D[c.tp],0.
        costs=[self.cost(c.tp,c.memory,n,x.bw_util,x.factor,x.no_floor,x.gap_mult) for n in range(1,TOP+1)]
        return [0]+[z['step_ms']for z in costs],costs[0]['extra_per_history_ms']
    def export(self):
        path=self.d/'results'/self.model/'profiles'
        write(path/'gpu.csv',[dict(tp=t,n=i,captured=self.captures[t][i],service_ms=d[i],attention_probe_ms=self.gpuatt[t][i]) for t,d in self.D.items()for i in range(1,TOP+1)])
        write(path/'prefill.csv',[dict(batch=b,cycle_ms=self.P[b],to_submit_ms=self.handoff[b])for b in range(1,9)])
        write(path/'weight.csv',[self.physical(t)for t in (16,8)])
        write(path/'decode.csv',[self.cost(t,m,i,.70,1.,False,1.)for t in (16,8)for m in ['DDR','HBM']for i in range(1,TOP+1)])
        write(path/'kv.csv',[dict(device=m,tp=t,route=r,**self.kv(LayoutPD(8,t,m),Param(route=r))) for m in ['GPU','DDR','HBM']for t in (list(self.D) if m=='GPU'else [16,8])for r in (['Direct'] if m=='GPU'else ['Direct','HostBounce'])])
        dump(path/'timing.json',dict(name=self.m.name,gap_ms=self.gap,shape=asdict(self.m),local_tp2=self.local,wire_reference=self.m06,ready_ms=self.ready,close_ms=self.close,ingress_ms=self.ingress,tail_ms=self.tail,kv_digest=self.digest))
        print(self.m.name,'per die',self.physical(16))
        for mem,tp in [('GPU',2),('DDR',16),('HBM',16)]:
            c=LayoutPD(8,tp,mem);v,h=self.curve(c,Param())
            print(mem,'B1 8 32 128 (ms)',*[round(v[n],4)for n in (1,8,32,128)],'KV',self.kv(c,Param())['service_ms'])
if __name__=='__main__':Tables(Path(sys.argv[1]),sys.argv[2]).export()

