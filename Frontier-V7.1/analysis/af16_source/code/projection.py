"""Shape-dependent AF16 timings. All times in milliseconds.

The operator tables and calibration are measurements for Qwen3-4B only.
Qwen2.5-3B uses the TP2 residual, with per-operator deltas estimated from
same-family H200 probes. A probe's TP is not the deployment's TP.
"""
import csv
import hashlib
import json
import math
import sys
from bisect import bisect_left
from dataclasses import dataclass, asdict
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE / 'v71'
sys.path.insert(0, str(BASE))
from frontier.performance import hpp2_sol as sol
from frontier.performance.gpu import gpu_ms, interpolate
from frontier.performance.performance import PerformanceModel
from frontier.engine.engine import Engine, PROMPT, OUTPUT
from frontier.engine.deployment import SPLITS
from experiments.qps import online

PROFILES = BASE/'data/profiles'
CAL = BASE/'data/profiling/compute/h200/Qwen3-4B'
AR = BASE/'data/profiling/network/h200_dgx/all_reduce_vllm_custom_ar.csv'
def load(p):
    return json.loads(Path(p).read_bytes())

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def table(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def write_json(p, obj):
    Path(p).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n', encoding='utf8')

def write_csv(p, data):
    online.study.write_csv(Path(p), list(data))

GPU, DIRECT, SERVICE = [load(PROFILES/(s+'_profile.json')) for s in ('gpu','direct_m2n','service')]
DIMS = load(HERE/'model_dimensions.json')
LAYERS, TP, FTP = 36, 2, 16
GRAPHS = tuple(g for g in GPU['graph_sizes'] if g<=32)
EAGER = tuple(GPU['eager_sizes'])
TP_PROBES = (1,2,4,8)
SHORT = (5,30,2)
LONG = (10,120,5)
RATES = tuple(online.RATES)
SEEDS = tuple(online.SEEDS)
LAYOUTS = tuple(online.LAYOUTS)
VALIDATION_SEEDS = (101,211,307,401,509)
HOP_US = 0.
BANDWIDTH = 18.
MiB = 1<<20

@dataclass(frozen=True)
class Model:
    model: str
    hidden: int
    intermediate: int
    q_heads: int
    kv_heads: int
    head_dim: int
    layers: int

    @property
    def vector(self):
        return 2*self.hidden

    @property
    def kv(self):
        return 2*self.layers*PROMPT*self.kv_heads*self.head_dim*2

    @property
    def matrices(self):
        q, k = self.q_heads*self.head_dim, self.kv_heads*self.head_dim
        h, i = self.hidden, self.intermediate
        # Per rank, FP8 linear. Each entry is (K, N).
        return dict(attn_pre_proj=(h,(q+2*k)//TP), attn_post_proj=(q//TP,h),
                    mlp_up_proj=(h,2*i//TP), mlp_down_proj=(i//TP,h))

    def residency(self, group,p,a,f,c,*,max_active=32):
        if (p,a,f) not in SPLITS or group not in ('h200','hpp2') or not 1<=c<=128 or not 1<=max_active<=32:
            raise ValueError('bad AF16 layout or residency')
        host = group=='h200'
        if not host and (f!=8 or self.intermediate%FTP):
            raise ValueError('HPP2 TP16 requires eight cards and even FFN sharding')
        slots=0 if host else min(c,(a//TP)*max_active)
        shard = self.intermediate//FTP
        weights=0 if host else 3*self.layers*self.hidden*shard
        buffers=slots*(6*self.hidden+6*shard)
        available=0 if host else 170*MiB
        free=available-weights-buffers
        if free < 0:
            raise ValueError('not resident under the AF16 SOL contract')
        return dict(hpp2_activation_slots=slots,hpp2_fp8_weights_mib_per_die=weights/MiB,
                    hpp2_bf16_buffers_mib_per_die=buffers/MiB,
                    hpp2_sram_mib_per_die=(weights+buffers)/MiB,
                    hpp2_usable_mib_per_die=available/MiB,hpp2_free_mib_per_die=free/MiB,
                    hpp2_planning_mib_per_die=0,hpp2_resident_layers=0 if host else self.layers,
                    streamed_ffn_layers=0,fits_170=True)

def read_model(key):
    row=DIMS[key]
    m=Model(**{k:row[k] for k in Model.__dataclass_fields__})
    assert m.layers==LAYERS==sol.LAYERS and m.vector==row['vector_B'] and m.kv==row['kv_B']
    assert m.kv_heads%TP==0 and m.q_heads%TP==0 and m.intermediate%FTP==0
    assert row['fp8_ffn_B_per_die']==3*m.hidden*m.intermediate*m.layers//FTP
    assert row['activation_B_per_slot']==6*(m.hidden+m.intermediate//FTP)
    assert row['af_logical_B_per_request_both_directions']==2*m.vector*LAYERS*OUTPUT
    return m

Q3, Q25 = read_model('reference'),read_model('target_dimensions_only')

@dataclass(frozen=True)
class Case:
    name: str
    model: Model
    kv: str='floor'
    attn_probe: str='q'
    p_scale: float=1.
    a_scale: float=1.
    f_scale: float=1.
    sol_scale: float=1.
    bandwidth: float=BANDWIDTH
    launch: float=1.
    def __post_init__(self):
        if self.kv not in ('floor','fixed_plus_wire','wire') or self.attn_probe not in ('q','kv'):
            raise ValueError('invalid costing scenario')
        if min(self.p_scale,self.a_scale,self.f_scale,self.sol_scale,self.bandwidth,self.launch)<=0:
            raise ValueError('invalid scaling')

Q3_CASE, Q25_CASE=Case('Q3',Q3), Case('Q25',Q25)

def lookup(d,x):
    keys=sorted(d)
    return interpolate(keys,[d[k] for k in keys],x)

@lru_cache(None)
def probes():
    for p, expected in DIRECT['input_sha256'].items():
        if sha(BASE/p)!=expected:
            raise ValueError(f'V7.1 input mismatch: {p}')
    linear={}
    for r in table(CAL/'linear_op_kernel_only.csv'):
        if r['profiling_precision']!='FP8' or r['measurement_type']!='KERNEL_ONLY':
            raise ValueError('expected kernel-only FP8 input')
        if (int(r['n_embd']),int(r['n_expanded_embd']))!=(Q3.hidden,Q3.intermediate):
            raise ValueError('incompatible source linear dimensions')
        t,n=int(r['num_tensor_parallel_workers']),int(r['num_tokens'])
        for k,v in r.items():
            if k.endswith('.median'):
                linear.setdefault((t,k.split('.')[1]),{})[n]=float(v)
    att={}
    for r in table(CAL/'attention_kernel_only.csv'):
        # Upstream labels multi-request pure Prefill as mixed. Exclude only
        # records containing both Prefill and Decode tokens.
        if r['is_true_mixed_batch']!='False':
            continue
        t=int(r['num_tensor_parallel_workers'])
        kv,bs,p=int(r['kv_cache_size']),int(r['batch_size']),int(r['total_prefill_tokens'])
        if r['is_prefill']=='False' and kv==PROMPT:
            mode,n='decode',bs
        elif r['is_prefill']=='True' and kv==0 and p==bs*PROMPT and int(r['num_decode_seqs'])==0:
            mode,n='prefill',p
        else:
            continue
        for op in (mode,'kv_cache_save'):
            key=t,mode,op
            if n in att.get(key,{}):
                raise ValueError(f'duplicate attention sample {key} {n}')
            att.setdefault(key,{})[n]=float(r['time_stats.attn_'+op+'.median'])
    ar={int(r['size']):float(r['time_stats.all_reduce.median']) for r in table(AR) if r['num_workers']=='2'}
    gap={r['execution_mode']:float(r['kernel_gap_us'])/1000 for r in table(CAL/'kernel_gap.csv')
         if r['num_tensor_parallel_workers']=='2'}
    return linear,att,ar,gap

def rank_interpolate(get, ratio):
    # Value per rank at a fixed graph/eager size. Shape is interpolated
    # in local work units between neighboring Q3 microbenchmarks.
    if not .25<=ratio<=2.:
        raise ValueError('shape outside TP1..TP8 probes')
    return lookup({TP/t:get(t) for t in TP_PROBES},ratio)

def op_budget(m,mode,n,attn_probe='q'):
    """Measured Q3 components, or their shape projections, before adding residuals."""
    lin,att,ar,gap=probes()
    graph=mode=='decode'
    cal=GPU['calibration']
    scale=cal['decode_kernel_scales'] if graph else dict(gemm=1.,norm=1.,ar=1.)
    def op(k,ratio=1.):
        return rank_interpolate(lambda t:lookup(lin[t,k],n),ratio)
    def by_bytes(k):
        # Replicated hidden-vector operations have no TP sharding.
        return lookup(lin[TP,k],n*m.hidden/Q3.hidden)
    def attention(k,ratio):
        return rank_interpolate(lambda t:lookup(att[t,mode,k],n),ratio)
    qratio=m.q_heads*m.head_dim/(Q3.q_heads*Q3.head_dim)
    kratio=m.kv_heads*m.head_dim/(Q3.kv_heads*Q3.head_dim)
    qr=(m.q_heads+m.kv_heads)*m.head_dim/((Q3.q_heads+Q3.kv_heads)*Q3.head_dim)
    result={}
    for k,shape in m.matrices.items():
        ratio=math.prod(shape)/math.prod(Q3.matrices[k])
        result[k]=LAYERS*scale['gemm']*op(k,ratio)
    result['mlp_act']=LAYERS*op('mlp_act',m.intermediate/Q3.intermediate)
    result['emb']=by_bytes('emb')
    result['norm']=LAYERS*scale['norm']*sum(by_bytes(k) for k in ('input_layernorm','post_attention_layernorm'))
    result['rope']=LAYERS*op('attn_rope',qr)
    result['attn_core']=LAYERS*attention(mode,qratio if attn_probe=='q' else kratio)
    result['kv_save']=LAYERS*attention('kv_cache_save',kratio)
    result['attn_ar']=result['mlp_ar']=LAYERS*scale['ar']*lookup(ar,n*m.vector)
    dt=gap['cuda_graph' if graph else 'eager']
    result['mlp_gap']=LAYERS*DIRECT['removed_launches_per_layer']*dt
    result['other_gap']=(cal['graph_kernel_count']-1)*dt-result['mlp_gap']
    return result

def sol_cost(m,n,scale=1.):
    """V7.1 ideal TP16 FP8-resident FFN, BF16 activations, actual width."""
    k=m.intermediate//FTP
    weight=m.hidden*k
    hidden=m.vector*n
    inter=2*n*k
    up,act,down=[op.times(sol.DEFAULT_SOL)[2]*m.layers*scale for op in (
        sol._Operator('mlp_up_proj',4*n*weight,2*weight+hidden,2*inter),
        sol._Operator('mlp_act',0,2*inter,inter),
        sol._Operator('mlp_down_proj',2*n*weight,weight+inter,hidden))]
    ring=2*(FTP-1)*n*m.vector*m.layers/(FTP*sol.RING_GBPS*1e6)*scale
    compute=up+act+down
    d=dict(up_ms=up,act_ms=act,down_ms=down,compute_ms=compute,reduce_ms=ring,ffn_device_ms=compute+ring)
    if m==Q3 and scale==1:
        assert d==sol.device_cost(n)
    return d

def wire_ms(m):
    return SERVICE['cross_wire_latency_ms']+(m.kv/TP)/(SERVICE['cross_wire_gbps']*(1e9/(8*1000.)))

@lru_cache(None)
def profile(case):
    """Preserve Q3's graph residual; project only named operator deltas."""
    m=case.model
    breakdown=[]
    curve=dict(graph_ms=[],eager_ms=[],decode_attention_ms=[])
    fparts={}
    for mode,sizes in (('decode',GRAPHS),('prefill',EAGER)):
        key='graph_ms' if mode=='decode' else 'eager_ms'
        for j,n in enumerate(sizes):
            base=op_budget(Q3,mode,n)
            ops=op_budget(m,mode,n,case.attn_probe)
            original=GPU['by_tp']['2'][key][j]
            residual=original-sum(base.values())
            delta=math.fsum(ops[k]-base[k] for k in ops)
            estimate=original+delta
            parts=dict(mlp_projection_ms=ops['mlp_up_proj']+ops['mlp_down_proj'],
                       mlp_activation_ms=ops['mlp_act'],mlp_reduce_ms=ops['mlp_ar'],mlp_gap_ms=ops['mlp_gap'])
            if mode=='decode':
                if m==Q3:
                    for k,v in parts.items():
                        assert math.isclose(v,DIRECT['offloaded_ms'][str(n)][k],abs_tol=1.e-12)
                    parts=DIRECT['offloaded_ms'][str(n)].copy()
                before=sum(parts.values())
                parts={k:case.f_scale*x for k,x in parts.items()}
                fparts[n]=parts
                if case.a_scale!=1. or case.f_scale!=1.:
                    estimate=(estimate-before)*case.a_scale+sum(parts.values())
                curve['decode_attention_ms'].append(ops['attn_core']*case.a_scale)
                assert 0<sum(parts.values())<estimate
            else:
                estimate*=case.p_scale
            assert estimate>0 and math.isfinite(estimate)
            curve[key].append(estimate)
            for name,cost in ops.items():
                breakdown.append(dict(phase=mode,n=n,term=name,q3_ms=base[name],shape_ms=cost,delta_ms=cost-base[name]))
            breakdown.append(dict(phase=mode,n=n,term='retained_residual',q3_ms=residual,shape_ms=residual,delta_ms=0.))
            breakdown.append(dict(phase=mode,n=n,term='device_total',q3_ms=original,shape_ms=estimate,delta_ms=estimate-original))
    gpu=dict(model=m.model,graph_sizes=list(GRAPHS),eager_sizes=list(EAGER),by_tp={'2':curve})
    wire=wire_ms(m)
    historical=SERVICE['medians_ms']['cross_service']
    kv=dict(floor=max(wire,historical),fixed_plus_wire=max(wire,wire+(historical-wire_ms(Q3))),wire=wire)[case.kv]
    service={**SERVICE,'kv_bytes':m.kv,'medians_ms':{**SERVICE['medians_ms'],'cross_service':kv,
                   'p_launch':SERVICE['medians_ms']['p_launch']*case.launch}}
    return dict(gpu=gpu,parts=fparts,service=service,wire=wire,kv=kv,breakdown=breakdown)

class Timings(PerformanceModel):
    """A model-specific TP2 AF16 budget. All scheduling remains in V7.1."""
    def __init__(self,layout,version,*,kv,case):
        if not layout.pool or layout.kv_link!='cross' or version!=7 or kv!=online.DEFAULT_KV:
            raise ValueError('only the paired V7.1 AF16 experiment is supported')
        super().__init__(layout,version,kv=kv)
        d=profile(case)
        self.case=case
        self.gpu=d['gpu']
        self.profile=d['service']
        self.m=self.profile['medians_ms']
        self.service=d['kv']
        self.wire=d['wire']
        self.parts=d['parts']

    def budget(self,n,bandwidth,hop_us,*,hpp2_tp,sol,tile=None):
        if hpp2_tp not in (None,16) or tile is not None or sol!=online.DEFAULT_SOL or bandwidth!=self.case.bandwidth or hop_us!=0.:
            raise ValueError('invalid AF16 scenario')
        return decode_cost(self.case,hpp2_tp is not None,n)

    def kv_report(self):
        return dict(super().kv_report(),source=f'{self.case.name}:{self.case.kv}',model=self.case.model.model)

@lru_cache(None)
def decode_cost(case,hybrid,n):
    if not 1<=n<=32:
        raise ValueError('invalid active batch')
    m=case.model
    d=profile(case)
    width=GRAPHS[bisect_left(GRAPHS,n)]
    parts=d['parts'][width]
    full=gpu_ms(d['gpu'],2,0,n)
    ffn=sum(parts.values())
    da=full-ffn
    sol_t=sol_cost(m,n,case.sol_scale)
    df=sol_t['ffn_device_ms'] if hybrid else ffn
    terms={'hpp2_'+k:(v if hybrid else 0.) for k,v in sol_t.items() if k!='ffn_device_ms'}
    size=n*m.vector
    transfer=2*LAYERS*size/(case.bandwidth*1e6)
    return dict(batch_tokens=n,graph_width=width,gpu_full_ms=full,gpu_ffn_ms=ffn,
                attention_ms=da,ffn_device_ms=df,endpoint_ms=0.,weight_stream_ms=0.,
                pcie_activation_ms=0.,bytes_per_hop=size,hops=2*LAYERS,wire_ms=transfer,
                startup_ms=0.,total_ms=da+df+transfer,rate_GBps=case.bandwidth,hop_us=0.,**parts,**terms)

@lru_cache(None)
def backend(case):
    class AF16(Engine):
        performance_model=staticmethod(lambda layout,version,kv:Timings(layout,version,kv=kv,case=case))
        vector_bytes=case.model.vector
        residency_check=staticmethod(case.model.residency)
    return AF16

def engine(case,layout):
    return backend(case).for_af16(*layout,bandwidth=case.bandwidth,hop_us=HOP_US)

@lru_cache(None)
def limits(case,layout):
    g,p,a,f=layout
    e=engine(case,layout)
    prefill=max(1000*n/e.cycle('2',n,e.performance.forward('p',2,n*PROMPT,0)) for n in range(1,9))*e.layout.p
    decode=max(1000*n/(OUTPUT*e.cycle('2',n,cost['total_ms'])) for n,cost in e.costs.items())*e.layout.d
    ffn=max(1000*n/(OUTPUT*cost['ffn_device_ms']) for n,cost in e.costs.items())*len(e.slots)
    terms=dict(prefill=prefill,decode=decode,ffn=ffn)
    return dict(**terms,limiting_term=min(terms,key=terms.get),upper_bound_qps=min(terms.values()))

def audit_reference():
    for layout in LAYOUTS:
        e=engine(Q3_CASE,layout)
        ref=Engine.for_af16(*layout)
        assert e.costs==ref.costs
        assert e.performance.kv_cost(1)==ref.performance.kv_cost(1)
        assert e.performance.token_tail('d')==ref.performance.token_tail('d')
        for n in range(1,9):
            assert e.performance.forward('p',2,n*PROMPT,0)==ref.performance.forward('p',2,n*PROMPT,0)
        assert limits(Q3_CASE,layout)['upper_bound_qps']==online.capacity_bound(*layout)
    assert tuple(online.parameters(RATES,SEEDS)['qps'])==RATES
    assert online.parameters(RATES,SEEDS)==load(HERE/'reference/parameters.json')
    return True

def export_profiles(folder,case):
    folder.mkdir(parents=True,exist_ok=True)
    d=profile(case)
    write_json(folder/'profile.json',dict(case=asdict(case),gpu=d['gpu'],ffn=d['parts'],kv_service_ms=d['kv'],
                kv_wire_ms=d['wire'],kv_payload_rank_B=case.model.kv//TP,vector_B=case.model.vector,
                **{k:v for k,v in online.parameters(RATES,SEEDS).items() if k in ('profiles','model_revision','sol','peak_tflops_per_die','sram_TBps_per_die','ring_GBps')},
                h200_source='Q3 calibrated' if case.model==Q3 else 'Q25 shape projection from Q3, not measured',
                hpp2_source='V7.1 ideal SOL, not measured'))
    write_csv(folder/'operators.csv',d['breakdown'])
    write_csv(folder/'decode.csv',(dict(group=g,**decode_cost(case,g=='hpp2',n)) for g in ['h200','hpp2'] for n in range(1,33)))
    e=engine(case,LAYOUTS[0])
    write_csv(folder/'prefill.csv',(dict(batch=n,gpu_ms=gpu_ms(d['gpu'],2,n*PROMPT,0),
                worker_ms=e.cycle('2',n,e.performance.forward('p',2,n*PROMPT,0)),
                handoff_ms=e.performance.prefill_overhead(n)) for n in range(1,9)))
    write_csv(folder/'bounds.csv',(dict(zip(online.KEY[:4],l),**limits(case,l)) for l in LAYOUTS))
    write_csv(folder/'residency.csv',(dict(p=p,a=a,f=f,**case.model.residency(g,p,a,f,96)) for g,p,a,f in LAYOUTS if g=='hpp2'))

if __name__=='__main__':
    audit_reference()
    for c in (Q3_CASE,Q25_CASE):
        print(c.name,profile(c)['gpu']['by_tp'],profile(c)['wire'],profile(c)['kv'])
        for l in (('h200',4,8,4),('hpp2',2,6,8),('hpp2',4,4,8)):
            print(l,limits(c,l))
