"""Per-stage distributed DM packing. No spill, compression, host KV cache or borrowed banks."""
from .common import *
from functools import lru_cache
from itertools import product
H=2048
K=128
APES=128
PAGE=4096
LIMIT=5*256*1024
LAYERS=36
MAXLIVE=128
def aligned(x,a=32):return ((x+a-1)//a)*a

@lru_cache(None)
def budget(cards,layers,kind,live,wb=1,work_kib=80):
    tp=2*cards;q=H//tp;f=aligned(11008//tp);v=aligned(151936//tp)
    require(tp in (4,8,16) and kind in ('body','head','input') and layers>0 and 0<live<=128,'geometry')
    # One GQA KV head per die, sent once for each of the two planes then fanned out inside the stage.
    b=live
    raw=dict(matrices=layers*H*(2*q+2*K+3*f)*wb,
          vocabulary=v*H*2 if kind!='body'else 0,
          small=layers*(2*(2*H+q+2*K)+16)+(H*2 if kind=='head'else 0),
          kv=b*576*layers*4*K,spare=576*layers*4*K,packed=512*layers*4*K,
          pp_buffers=4*b*H*2,reduce=2*b*H*4,qkvo=b*(2*q+2*K)*2,
          score=2*b*576*(q//K)*4,ffn=3*b*f*2,logits=b*v*4 if kind=='head'else 0,
          rope=2*576*K*2,sample=tp*b*8 if kind=='head'else 0)
    stripe={name:aligned(math.ceil(count/(1 if name=='small' else APES)),PAGE)for name,count in raw.items()}
    stripe['scratch']=work_kib*1024
    total=sum(stripe.values())
    n,r=divmod(total,256*1024)
    regions=[256*1024]*n+([1<<(r-1).bit_length()]if r else [])
    require(sum(regions)>=total and len(regions)<=5 if total<=LIMIT else len(regions)>5,'region bounds')
    return dict(ok=total<=LIMIT,raw=raw,stripe=stripe,regions=regions,required=total,physical=sum(regions),miB=sum(regions)*APES/M)
@lru_cache(None)
def maxlayers(cards,kind,b,wb,ws):
    lo=0;hi=37
    while hi>lo+1:
        m=(hi+lo)//2
        if budget(cards,m,kind,b,wb,ws)['ok']:lo=m
        else:hi=m
    return lo
def kinds(shape,vocab):
    return tuple('head' if i==len(shape)-1 else ('input' if i==0 and vocab=='both' else 'body')for i in range(len(shape)))
def max_slots(shape,vocab,wb,ws,fixed=None):
    sk=kinds(shape,vocab)
    def capacities(b):
        return [maxlayers(w,k,b,wb,ws) for w,k in zip(shape,sk)]
    def fit(b):
        a=capacities(b)
        if fixed:return all(x<=n for x,n in zip(fixed,a))
        return min(a)>=1 and sum(a)>=36
    if not fit(1):return 0,()
    lo=1;hi=MAXLIVE+1
    while hi>lo+1:
        m=(hi+lo)//2
        if fit(m):lo=m
        else:hi=m
    if fixed:return lo,tuple(fixed)
    room=capacities(lo)
    # Spread layers by headroom. Beginning and ending vocabulary stages automatically
    # receive less when necessary. No stage owns zero layers.
    a=[1]*len(shape)
    for j in range(36-len(shape)):
        ix=min((i for i in range(len(shape))if a[i]<room[i]),
               key=lambda i:((a[i]+1)/room[i],-shape[i],sk[i]!='body',i))
        a[ix]+=1
    require(sum(a)==36,'layer census')
    return lo,tuple(a)
def shapes(cards):
    # All multisets of 4 and 8-card domains with at most one 2-card domain for
    # odd pairs. Order the widest domains at the output. An input copy, if
    # included, gets a wide domain as well. At most 36 positive layer counts.
    for wide in range(cards//8,-1,-1):
        four,rest=divmod(cards-8*wide,4)
        a=tuple(([2]if rest else [])+[4]*four+[8]*wide)
        if not 2<=len(a)<=36 or a[-1]<4:continue
        yield a,'end'
        if a[-2]>=4:yield (a[-2],*a[:-2],a[-1]),'both'
def mem_detail(profile,shape,vocab,layers,slots,wb,ws):
    result=[];start=1
    for j,(s,k,l) in enumerate(zip(shape,kinds(shape,vocab),layers),1):
        m=budget(s,l,k,slots,wb,ws);require(m['ok'],'bad selected allocation')
        cursor=0;items=[]
        for key,count in m['stripe'].items():
            end=cursor+count
            while cursor<end:
                bank,off=divmod(cursor,256*1024);stop=min((bank+1)*256*1024,end)
                require(bank<5 and stop-bank*256*1024<=m['regions'][bank],'local bank')
                items.append(f'{key}:B{bank+1}[{off//1024},{(stop-bank*256*1024)//1024})')
                cursor=stop
        raw=m['raw']
        require(cursor==m['required'],'allocation bytes')
        row=dict(profile=profile,stage=j,first_layer=start,last_layer=start+l-1,cards=s,tp=s*2,role=k,
             live=slots,linear_bits=wb*8,weight_mib=(raw['matrices']+raw['vocabulary']+raw['small'])/M,
             kv_mib=raw['kv']/M,spare_mib=raw['spare']/M,packed_mib=raw['packed']/M,
             raw_mib=sum(raw.values())/M,workspace_kib_ape=ws,used_kib_ape=cursor/1024,
             allocated_kib_ape=sum(m['regions'])/1024,regions_kib='/'.join(str(v//1024)for v in m['regions']),
             allocated_mib_die=m['miB'],overflow_bytes=0,logical_kib=' '.join(items),
             **{'ape_kib_'+key:v/1024 for key,v in m['stripe'].items()})
        result.append(row);start+=l
    require(start==37 and sum(row['packed_mib']for row in result)==9,'36 layers / 9 MiB per head')
    return result
def catalog(wb=1,ws=80):
    all_shapes=[];plans=[]
    for cards in range(2,256,2):
        for shape,vocab in shapes(cards):
            slots,layers=max_slots(shape,vocab,wb,ws)
            all_shapes.append(dict(cards=cards,domains='/'.join(map(str,shape)),vocab=vocab,
                slots=slots,layers='/'.join(map(str,layers)),status='accepted' if slots else 'no_slot'))
            if slots:plans.append((shape,vocab,layers,slots))
    # Retain both earlier audited layouts even if a different split allows more slots.
    for layout in ((7,11,11,7),(9,9,9,9)):
        shape=(8,8,8,8)
        slots,layers=max_slots(shape,'both',wb,ws,fixed=layout)
        if slots:plans.append((shape,'both',layers,slots))
    return list(dict.fromkeys(plans)),all_shapes
