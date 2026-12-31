"""Byte-exact CPU reference for Frontier's two KV layouts, never used as chip timing.
For each head the tensor consists of 36 * 2 * 32 4 KiB NHD pages. The receiver
may have a different physical page permutation. GQA replicates only after transport.
"""
from dataclasses import dataclass
import hashlib
import random

LAYERS, KV_HEADS, HEAD_DIM, PAGE_TOKENS, PROMPT, OUTPUT = 36,2,128,16,512,64
PAGE = HEAD_DIM * 2 * PAGE_TOKENS
NPAGE = LAYERS * 2 * (PROMPT//PAGE_TOKENS)
SHARD = NPAGE * PAGE
PAYLOAD = KV_HEADS * SHARD
MAX_SHARD = LAYERS * (PROMPT+OUTPUT) * 2 * 2 * HEAD_DIM

@dataclass(frozen=True)
class KVLayout:
    mode: str
    ranks: int

    def __post_init__(self):
        if self.mode not in ('scatter','packed') or self.ranks not in (2,4,8,16):
            raise ValueError('KV mode or number of ranks')
    def head(self, rank):
        if not 0<=rank<self.ranks: raise ValueError('rank')
        return rank//(self.ranks//KV_HEADS)
    @property
    def descriptors(self):
        return NPAGE if self.mode=='scatter' else 1
    @property
    def buffer_per_rank(self):
        return SHARD if self.mode=='packed' else 0
    @property
    def copies(self):
        return self.ranks//KV_HEADS
    def offsets(self,pages):
        if len(pages)!=NPAGE or set(pages)!=set(range(NPAGE)):
            raise ValueError('KV address permutation')
        return [PAGE*i for i in pages]
    def pack(self,src,pages):
        if len(src)!=SHARD: raise ValueError('wrong source size')
        chunks=tuple(memoryview(src)[o:o+PAGE] for o in self.offsets(pages))
        return chunks if self.mode=='scatter' else (b''.join(chunks),)
    def unpack(self,descs,pages):
        if len(descs)!=self.descriptors or any(len(b)!=SHARD//self.descriptors for b in descs):
            raise ValueError('bad received descriptors')
        out=bytearray(SHARD)
        if self.mode=='packed':
            v=memoryview(descs[0])
            chunks=(v[j:j+PAGE] for j in range(0,SHARD,PAGE))
        else: chunks=descs
        for o,b in zip(self.offsets(pages),chunks):
            out[o:o+PAGE]=b
        return out

def roundtrip():
    # Different physical order at each end, distinct K/V, layer, head and token-page data.
    r=random.Random(853)
    a,b=list(range(NPAGE)),list(range(NPAGE))
    r.shuffle(a);r.shuffle(b)
    checks=[]
    for head in (0,1):
        src=bytearray(SHARD);expect=bytearray(SHARD)
        for j in range(NPAGE):
            v=hashlib.shake_256(f'kv-{head}-{j}'.encode()).digest(PAGE)
            src[a[j]*PAGE:(a[j]+1)*PAGE]=v
            expect[b[j]*PAGE:(b[j]+1)*PAGE]=v
        for mode in ('scatter','packed'):
            k=KVLayout(mode,16)
            chunks=k.pack(src,a)
            got=k.unpack(chunks,b)
            if got!=expect or sum(map(len,chunks))!=SHARD:
                raise AssertionError('layout roundtrip')
            checks.append(dict(head=head,mode=mode,descriptors=k.descriptors,bytes=len(got),
                sha256=hashlib.sha256(got).hexdigest()))
    for tp in (2,4,8,16):
        k=KVLayout('packed',tp)
        assert [k.head(i) for i in range(tp)]==[0]*(tp//2)+[1]*(tp//2)
        assert k.copies*PAYLOAD==tp*SHARD
    return checks
