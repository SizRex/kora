"""Kora-150M. Packed GQA decoder, three memories, k=1 drafting and hybrid optimizer."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from contextvars import ContextVar
from dataclasses import asdict, dataclass, replace
import math
from pathlib import Path
import re
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

BOS = 0
MISSING = 32768
FORMAT = 'kora-150m-v1'
MODEL_NAME = 'Kora-150M'
DEFAULT_PARAMS = (189108388, 180453668)
C = 2048
V = 32768


@dataclass(frozen=True)
class Config:
    vocab: int = V
    d: int = 768
    layers: int = 16
    heads: int = 12
    kv: int = 4
    ff: int = 2560
    context: int = C
    theta: int = 50000
    static_engram: bool = True
    bi: int = 262144
    tri: int = 131072
    mem: int = 64
    static_layers: tuple = (2, 12)
    dropout: float = .15
    semantic: str = 'shared'
    independent_layers: tuple = (5, 11)
    shared_layers: tuple = (4, 8, 12)
    sem_heads: int = 4
    sem_side: int = 128
    sem_key: int = 32
    sem_value: int = 64
    copydoc: str = 'single'
    witness: bool = True
    confidence_guard: bool = True
    base_anchor: float = .08
    pointer_dropout: float = .10
    depth_route: bool = True
    depth_stride: int = 4
    mtp: bool = True
    mtp_weight: float = .30
    optimizer: str = 'muon'
    chunk_tokens: int = 1024
    z_loss: float = 1e-4

    def __post_init__(self):
        for k in ('static_layers','independent_layers','shared_layers'):
            object.__setattr__(self,k,tuple(getattr(self,k)))
        if self.semantic not in ('independent','shared','none') or self.copydoc not in ('single','dual','none'):
            raise ValueError('unknown memory configuration')
        if self.optimizer not in ('adamw','muon'):
            raise ValueError('unknown optimizer')
        if min(self.layers,self.d,self.kv,self.heads,self.ff,self.bi,self.tri,self.mem,self.sem_heads,
               self.sem_key,self.sem_value,self.depth_stride,self.chunk_tokens,self.theta) < 1:
            raise ValueError('non-positive dimension')
        if not 8 < self.vocab <= V or self.context < 2 or self.sem_side < 4 or self.chunk_tokens>2048 or not 0 <= self.z_loss < 1:
            raise ValueError('unsupported vocabulary, context or tile')
        if self.d % self.heads or self.heads % self.kv or self.head % 2:
            raise ValueError('invalid GQA')
        for indexes in (self.static_layers if self.static_engram else (), self.readers):
            if tuple(sorted(set(indexes))) != indexes or any(i < 0 or i >= self.layers for i in indexes):
                raise ValueError('layer positions must be unique, increasing, zero-based and in range')
        if not (0 <= self.base_anchor <= 1 and 0 <= self.mtp_weight <= 1 and
                0 <= self.dropout < 1 and 0 <= self.pointer_dropout < 1):
            raise ValueError('invalid regularization')
        if self.copydoc == 'none':
            object.__setattr__(self,'witness',False)
            object.__setattr__(self,'confidence_guard',False)

    @property
    def head(self): return self.d//self.heads

    @property
    def readers(self):
        return {'none':(), 'independent':self.independent_layers, 'shared':self.shared_layers}[self.semantic]

    @property
    def pointer_heads(self): return {'none':0,'single':1,'dual':2}[self.copydoc]


def architecture_flags(parser, defaults=False):
    """When initializing from weights, omitted settings are inherited, never quietly replaced."""
    c = Config()
    for name in ('static_engram','witness','confidence_guard','depth_route','mtp'):
        parser.add_argument('--'+name.replace('_','-'),action=argparse.BooleanOptionalAction,
                            default=getattr(c,name) if defaults else None)
    for name,options in (('semantic',('independent','shared','none')),('copydoc',('single','dual','none')),
                         ('optimizer',('adamw','muon'))):
        parser.add_argument('--'+name,choices=options,default=getattr(c,name) if defaults else None)
    for name in ('base_anchor','mtp_weight'):
        parser.add_argument('--'+name.replace('_','-'),type=float,default=getattr(c,name) if defaults else None)
    parser.add_argument('--ce-chunk',dest='chunk_tokens',type=int,choices=(512,1024,2048),
                        default=c.chunk_tokens if defaults else None)
    parser.add_argument('--z-loss',type=float,default=c.z_loss if defaults else None)
    return parser


SWITCHES = ('static_engram','semantic','copydoc','witness','confidence_guard','base_anchor',
            'depth_route','mtp','mtp_weight','optimizer','chunk_tokens','z_loss')


def config_for(args, saved=None, allow_optimizer_change=False, allow_anneal_change=False):
    opts = {k:getattr(args,k) for k in SWITCHES if getattr(args,k,None) is not None}
    if saved is None:
        return Config(**opts)
    base = Config(**saved)
    candidate = replace(base,**opts)
    if allow_optimizer_change:
        base = replace(base,optimizer=candidate.optimizer)
    if allow_optimizer_change or allow_anneal_change:
        base=replace(base,base_anchor=candidate.base_anchor,mtp_weight=candidate.mtp_weight)
    if candidate != base:
        raise ValueError('switches conflict with the checkpoint configuration')
    return candidate


def norm(d): return nn.RMSNorm(d,eps=1e-5)


VERIFY_TILE = ContextVar('verify_tile',default=False)


def linear(x,w,bias=None):
    if torch.compiler.is_compiling() or not VERIFY_TILE.get() or x.numel()//x.size(-1)>12:
        return F.linear(x,w,bias)
    a=x.reshape(-1,1,w.size(1))
    z=torch.bmm(a,w.T.expand(len(a),-1,-1)).reshape(*x.shape[:-1],w.size(0))
    return z if bias is None else z+bias


class Linear(nn.Linear):
    def forward(self,x):
        return linear(x,self.weight,self.bias)


def tile_bmm(x,y):
    if torch.compiler.is_compiling() or not VERIFY_TILE.get() or x.size(1)!=2:
        return torch.bmm(x,y)
    b,n,d=x.shape
    keys=y[:,None].expand(-1,n,-1,-1).reshape(b*n,d,-1)
    return torch.bmm(x.reshape(b*n,1,d),keys).reshape(b,n,-1)


def tile_attention(q,k,v,is_causal,attn_mask):
    # Use native GQA for the CUDA causal fast path. Explicit grouping also lets
    # CPU SDPA and masked batches use their optimized kernels. The cache remains compact.
    if q.size(1)!=k.size(1):
        if q.is_cuda and is_causal and (torch.compiler.is_compiling() or not VERIFY_TILE.get()):
            return F.scaled_dot_product_attention(q,k,v,is_causal=True,enable_gqa=True)
        groups=q.size(1)//k.size(1)
        k=k.repeat_interleave(groups,dim=1)
        v=v.repeat_interleave(groups,dim=1)
    if torch.compiler.is_compiling() or not VERIFY_TILE.get() or q.size(-2)!=2 or is_causal:
        return F.scaled_dot_product_attention(q,k,v,is_causal=is_causal,attn_mask=attn_mask)
    # Both rows use the same reduction shape, even when the serial caller commits
    # one row. The second row cannot alter the first row's attention denominator.
    _,heads,t,d=k.shape
    q2=q.transpose(0,2).reshape(2*heads,1,d)
    k2=k.expand(2,-1,-1,-1).reshape(2*heads,t,d)
    v2=v.expand(2,-1,-1,-1).reshape(2*heads,t,d)
    score=torch.bmm(q2,k2.transpose(1,2)).view(2,heads,1,t)/math.sqrt(d)
    legal=attn_mask.transpose(0,2)
    w=score.masked_fill(~legal,torch.finfo(score.dtype).min).softmax(-1)*legal
    return torch.bmm(w.reshape(2*heads,1,t),v2).view(2,heads,1,d).transpose(0,2)


class Cache:
    """Batch-one FP32 KV state. BOS resets visibility and relative RoPE position."""
    def __init__(self,m):
        self.model=m
        c=m.c
        self.pos=0
        self.kv=m.emb.weight.new_zeros(len(m.layers),2,1,c.kv,c.context,c.head,dtype=m.cache_dtype)
        self.transaction=self.serial=False
        self.first_key=self.first_start=self.first_alignment=None
        dev=m.emb.weight.device
        self.ids=torch.full((1,c.context+3),MISSING,device=dev,dtype=torch.long)
        self.start=0
        if m.pointer is not None:
            self.copy_kv=m.emb.weight.new_zeros(2,1,c.context,64*m.pointer.heads,dtype=m.cache_dtype)
            self.last_key=None
            self.last_alignment=None

    def width(self,end):
        return self.model.c.context if (self.transaction or self.serial) else end

    def begin_pair(self):
        if self.transaction or self.pos+2 > self.model.c.context:
            raise ValueError('invalid speculative transaction')
        self.transaction = True

    def finish_pair(self, accepted):
        if not self.transaction:
            raise ValueError('no pending verification')
        if not accepted:
            # Keep the first committed token, and remove every trace of the rejected suffix.
            self.pos -= 1
            self.ids[:,self.pos+2].fill_(MISSING)
            self.kv[...,self.pos,:].zero_()
            self.start = self.first_start
            if self.model.pointer is not None:
                self.copy_kv[:,:,self.pos].zero_()
                self.last_key = self.first_key
                self.last_alignment = self.first_alignment
        self.transaction = False
        self.first_start = self.first_key = self.first_alignment = None

    def reset(self):
        """Forget a completed document without reallocating the batch-one cache."""
        self.pos = self.start = 0
        self.ids.fill_(MISSING)
        self.kv.zero_()
        self.transaction=self.serial=False
        self.first_key=self.first_start=self.first_alignment=None
        if self.model.pointer is not None:self.copy_kv.zero_()
        if self.model.pointer is not None:
            self.last_key = self.last_alignment = None

    def make_room(self, x):
        # Only the overflow path synchronizes a scalar on CUDA. Reclaim completed
        # documents, never slide the positions of a live document or truncate it.
        if self.pos+(1 if self.serial else x.size(1)) <= self.model.c.context:
            return
        if x[0, 0].item() == BOS:
            self.reset()
            return
        cut = int(self.start.item()) if self.pos else 0
        remaining = self.pos-cut
        if not cut or remaining+x.size(1) > self.model.c.context:
            raise ValueError('live document exceeds the context')
        self.kv[..., :remaining, :].copy_(self.kv[..., cut:self.pos, :].clone())
        self.ids[:, 2:remaining+2].copy_(self.ids[:, cut+2:self.pos+2].clone())
        self.ids[:, :2].fill_(MISSING)
        if self.model.pointer is not None:
            self.copy_kv[:, :, :remaining].copy_(self.copy_kv[:, :, cut:self.pos].clone())
            if self.last_alignment is not None:
                self.last_alignment = self.last_alignment[:, :, cut:].clone()
        self.pos = remaining
        self.start = torch.zeros_like(self.start)

    def store(self,i,k,v):
        a,b=self.kv[i].unbind()
        n=1 if self.serial else k.size(-2)
        end=self.pos+n
        a[:,:,self.pos:end].copy_(k[:,:,:n])
        b[:,:,self.pos:end].copy_(v[:,:,:n])
        width=self.width(end)
        return a[:,:,:width].to(k.dtype),b[:,:,:width].to(v.dtype)


def history_ids(ids,cache):
    if cache is None:seq=F.pad(ids,(2,0),value=MISSING)
    else:
        t=cache.pos
        cache.ids[:,t+2:t+2+ids.size(1)].copy_(ids)
        seq=cache.ids[:,t:t+ids.size(1)+2]
    prev=seq[:,1:-1].masked_fill(ids==BOS,MISSING)
    prev2=seq[:,:-2].masked_fill((prev==BOS)|(prev==MISSING),MISSING)
    return prev2,prev


_SINGLE = object()


def document_mask(docs):
    col=torch.arange(docs.size(1),device=docs.device)
    return (col[:,None]>=col[None,:])[None] & (docs[:,:,None]==docs[:,None,:])


class FlexDocuments:
    """One compiled sparse GQA mask per packed window, including the draft reader."""
    def __init__(self,docs,block,run):
        self.docs,self.block,self.run=docs,block,run

    def attend(self,q,k,v):
        return self.run(q,k,v,block_mask=self.block,enable_gqa=True)


def flex_builder():
    from torch.nn.attention.flex_attention import flex_attention,create_block_mask

    # Keep the closure outside Dynamo. PyTorch 2.8 inspects the mask signature
    # and cannot trace inspect.signature on a nested function created in a graph.
    make=torch.compile(create_block_mask,fullgraph=True,dynamic=False)
    run=torch.compile(flex_attention,fullgraph=True,dynamic=False)
    @torch.compiler.disable
    def pack(docs):
        b,t=docs.shape
        def same_doc(batch,head,q,k):
            # Block rounding can pass out-of-range tile indices.
            return ((q>=k) & (q<t) & (k<t) &
                    (docs[batch,q.clamp_max(t-1)]==docs[batch,k.clamp_max(t-1)]))
        block=make(same_doc,B=b,H=None,Q_LEN=t,KV_LEN=t,device=str(docs.device))
        return FlexDocuments(docs,block,run)
    return pack


def configure_attention(model,choice='auto',*,verify=True,batch=1):
    """Probe forward AND backward before using flex. Never probe an unsupported CPU backend."""
    if choice not in ('auto','sdpa','flex'):
        raise ValueError('unknown attention backend')
    model.pack_documents=None
    dev=model.emb.weight.device
    reason=None
    if choice!='sdpa' and dev.type=='cuda':
        try:
            pack=flex_builder()
            if verify:
                t=model.c.context
                docs=(torch.arange(t,device=dev,dtype=torch.int32)//max(1,t//2))[None].repeat(batch,1)
                with torch.enable_grad():
                    q,k=[torch.ones((batch,t,h,model.c.head),device=dev,dtype=torch.bfloat16,
                                    requires_grad=True).transpose(1,2) for h in (model.c.heads,model.c.kv)]
                    v=torch.ones((batch,t,2,model.c.kv,model.c.head),device=dev,dtype=torch.bfloat16,
                                 requires_grad=True)[:,:,1].transpose(1,2)
                    y=pack(docs).attend(q,k,v)
                    torch.autograd.grad(y.sum(),(q,k,v))
                    if not torch.isfinite(y).all():raise ValueError('nonfinite flex output')
            model.pack_documents=pack
        except torch.cuda.OutOfMemoryError:
            raise
        except Exception as exc:
            reason=f'{type(exc).__name__}: {str(exc)[:360]}'
    elif choice=='flex':
        reason='compiled flex needs CUDA'
    return dict(attn='flex' if model.pack_documents else 'sdpa',fallback=reason)


def masks(x,cache,isolated,pack=None):
    pos=0 if cache is None else cache.pos
    ab=torch.arange(pos,pos+x.size(1),device=x.device)
    if cache is None and isolated is _SINGLE:
        # Only the host packer can establish the private sentinel.
        return ab[None,:].expand_as(x), None
    bos=x==BOS
    cuts=torch.where(bos,ab,0).cummax(1).values
    if cache is None:
        docs=bos.cumsum(1,dtype=torch.int32)
        return ab-cuts, (pack(docs) if pack else document_mask(docs))
    if cache is not None:
        if pos: cuts=torch.maximum(cuts,cache.start)
        cache.start=(cuts[:,:1] if getattr(cache,'serial',False) else cuts[:,-1:]).clone()
        if getattr(cache,'transaction',False):cache.first_start=cuts[:,:1].clone()
    width=cache.width(pos+x.size(1)) if cache is not None else pos+x.size(1)
    cols=torch.arange(width,device=x.device)
    return ab-cuts,(cols>=cuts[...,None]) & (cols<=ab[:,None])


def hash_ngram(x, modulus, salt):
    # x ends in a length-2 or length-3 dimension. Bound every intermediate.
    h = x[..., 0] ^ salt
    for j in range(1, x.shape[-1]):
        h = (h * 1000003 + x[..., j] + 9176*j) % 2147483647
    h = ((h ^ (h >> 16)) * 2246822519) % 2147483647
    return (h ^ (h >> 13)) % modulus


class Static(nn.Module):
    """Both hash tables are reused at the two injections. Missing history is distinct from BOS."""
    def __init__(self,c):
        super().__init__()
        self.c=c
        self.tables=nn.ModuleList(nn.Embedding(size,c.mem) for size in (c.bi,c.tri))
        self.gates=nn.ModuleList(Linear(c.d+2*c.mem,1) for _ in c.static_layers)
        self.out=nn.ModuleList(Linear(2*c.mem,c.d,bias=False) for _ in c.static_layers)
        for g in self.gates:
            nn.init.constant_(g.bias,-2.)

    def forward(self,a,b,z):
        p=hash_ngram(torch.stack((b,z),-1),self.c.bi,7639)
        q=hash_ngram(torch.stack((a,b,z),-1),self.c.tri,9157)
        mem=torch.cat((self.tables[0](p),self.tables[1](q)),-1)
        if self.training:
            mem=mem*(torch.rand(len(z),1,1,device=z.device)>=self.c.dropout)
        return mem

    def inject(self,h,mem,index):
        gate=self.gates[index](torch.cat((h,mem),-1)).sigmoid()
        return h+gate*self.out[index](mem)


class Block(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.c=c
        self.pre,self.post=norm(c.d),norm(c.d)
        self.qn,self.kn=norm(c.head),norm(c.head)
        self.q=Linear(c.d,c.d,bias=False)
        self.kv=Linear(c.d,2*c.kv*c.head,bias=False)
        self.out=Linear(c.d,c.d,bias=False)
        self.up=Linear(c.d,2*c.ff,bias=False)
        self.down=Linear(c.ff,c.d,bias=False)
        for module in (self.out,self.down):
            nn.init.normal_(module.weight,std=.02/math.sqrt(2*c.layers))

    @staticmethod
    def rotate(x,rope):
        a,b=x.chunk(2,-1)
        co,si=rope
        return torch.cat([a*co-b*si,b*co+a*si],-1).to(x.dtype)

    def finish(self,h,a):
        z=h+self.out(a)
        gate,v=self.up(self.post(z)).chunk(2,-1)
        return z+self.down(F.silu(gate)*v)

    def forward(self, h, rope, allowed, cache, i, value0=None, route=None):
        c=self.c
        z=self.pre(h)
        q=self.q(z).unflatten(-1,(c.heads,c.head))
        k,v=self.kv(z).unflatten(-1,(2,c.kv,c.head)).unbind(2)
        q=self.rotate(self.qn(q).to(v.dtype),rope).transpose(1,2)
        k=self.rotate(self.kn(k).to(v.dtype),rope).transpose(1,2)
        v = v.transpose(1, 2)
        if i == 0:
            # Capture the current chunk only, before store() extends K/V with history.
            value0 = v
        elif route is not None:
            mix = route.value_logits.sigmoid().to(v.dtype).view(1, -1, 1, 1)
            v = torch.lerp(v, value0, mix)
        if cache is not None:
            k, v = cache.store(i, k, v)
        if isinstance(allowed,FlexDocuments):
            a=allowed.attend(q,k,v)
        else:
            a=tile_attention(q,k,v,is_causal=allowed is None,
                             attn_mask=None if allowed is None else allowed[:,None])
        return self.finish(h,a.transpose(1,2).flatten(2)), value0



class DepthRoute(nn.Module):
    """One time-local read per block. The identity lane keeps a fixed prior as the bank grows."""
    def __init__(self, c):
        super().__init__()
        self.value_logits = nn.Parameter(torch.full((c.kv,), -2.))
        self.query = nn.Parameter(torch.randn(c.d)*(.1/math.sqrt(c.d)))
        self.identity_logit = nn.Parameter(torch.tensor(3.5))

    def forward(self, x, bank):
        # bank[B,T,K,D]. Flatten only B and T. No softmax or normalization over tokens.
        with torch.autocast(x.device.type, enabled=False):
            b, t, k, d = bank.shape
            score = linear(bank, self.query[None]).squeeze(-1)
            null = (self.identity_logit + math.log(k)).expand(b, t, 1)
            weights = torch.cat((null, score), -1).softmax(-1)
            read = torch.bmm(weights[..., 1:].reshape(b*t, 1, k), bank.reshape(b*t, k, d)).view(b, t, d)
            scale = (x.float().square().mean(-1, keepdim=True)+1e-5).sqrt()
            routed = x*weights[..., :1] + scale*read
        return routed, weights.detach()


class SharedBank(nn.Module):
    """Shared Cartesian addresses and vectors. Readers own their query and interpretation."""
    def __init__(self, c):
        super().__init__()
        h, n, d = c.sem_heads, c.sem_side, c.sem_key
        self.k1 = nn.Parameter(torch.randn(h, n, d)/math.sqrt(d))
        self.k2 = nn.Parameter(torch.randn(h, n, d)/math.sqrt(d))
        self.values = nn.Embedding(h*n*n, c.sem_value)
        nn.init.normal_(self.values.weight, std=.02)



class PrefixRouting:
    """Lazy, batch-one FP32 address reference. No extra persistent KV or teacher tokens."""
    def __init__(self, model, ids, cache):
        self.model, self.ids, self.cache = model, ids, cache
        self.addresses = None

    @torch.no_grad()
    def resolve(self, layer, candidate, close):
        if not close.any():
            return candidate
        if self.addresses is None:
            start = self.cache.pos if self.cache is not None else 0
            end = start+self.ids.size(1)
            prefix = self.ids if self.cache is None else self.cache.ids[:, 2:end+2]
            # Use the unchanged 5B top-4 on a canonical shape. All extra positions
            # are BOS and are causally masked. Never run the LM head or pointer here.
            prefix = prefix[:,:self.model.c.context]
            padded = F.pad(prefix, (0, self.model.c.context-prefix.size(1)), value=BOS)
            _, info = self.model.features(padded, addresses_only=True)
            self.addresses = {name: item['slots'][:, start:end].squeeze(0).transpose(0, 1).contiguous()
                              for name, item in info['semantic'].items()}
        ref = self.addresses[layer]
        return torch.where(close, ref, candidate)


class Semantic(nn.Module):
    """Four independent Cartesian banks. Selection sees b1/b2, credit never does."""
    top = 4
    decode_tie = 2.**-15   # a trigger for exact re-evaluation, never a change to ranking

    def __init__(self, c, shared=False):
        super().__init__()
        self.c = c
        self.shared = shared
        h, n, d, v = c.sem_heads, c.sem_side, c.sem_key, c.sem_value
        if n < self.top:
            raise ValueError('each key bank must support top-4')
        self.pre = norm(c.d)
        self.query = Linear(c.d, 2*h*d, bias=False)
        if not shared:
            self.k1 = nn.Parameter(torch.randn(h, n, d) / math.sqrt(d))
            self.k2 = nn.Parameter(torch.randn(h, n, d) / math.sqrt(d))
        self.log_tau = nn.Parameter(torch.full((h,), math.log(8.)))
        for name in ('b1', 'b2', 'ema1', 'ema2'):
            self.register_buffer(name, torch.zeros(h, n))
        self.register_buffer('offset', torch.arange(h).view(1, 1, h, 1)*n*n, persistent=False)
        if not shared:
            self.values = nn.Embedding(h*n*n, v)
        self.read = norm(h*v)
        self.out = Linear(h*v, c.d, bias=False)
        self.gate = Linear(c.d+h*v, 1)
        if not shared:
            nn.init.normal_(self.values.weight, std=.02)
        # Match total injected variance: 3 reads with 2x width versus 2 narrow reads.
        nn.init.normal_(self.out.weight, std=.02/math.sqrt(6*c.layers if shared else 2*c.layers))
        nn.init.normal_(self.gate.weight, std=.01)
        nn.init.constant_(self.gate.bias, -1.)

    def temperature(self):
        return self.log_tau.clamp(math.log(2.), math.log(32.)).exp()

    def scores(self, z, bank=None):
        source = self if bank is None else bank
        # Keep query projection and normalized sub-key comparisons in FP32, even under BF16.
        c = self.c
        q = self.query(z).reshape(-1, c.sem_heads, 2, c.sem_key).transpose(0, 1)
        a, b = F.normalize(q, dim=-1, eps=1e-8).unbind(2)
        tau = self.temperature()[:, None, None]
        return (tile_bmm(a, F.normalize(source.k1, dim=-1).transpose(1, 2))*tau,
                tile_bmm(b, F.normalize(source.k2, dim=-1).transpose(1, 2))*tau)

    def select(self, left, right, replay=None, layer=None):
        # An item outside either marginal top K cannot be in the joint top K.
        # Keep 5B's 4x4 selection for training, scoring and the fixed-shape reference.
        with torch.no_grad():
            count = self.top+int(replay is not None)
            k = min(self.c.sem_side, count)
            a, i = (left+self.b1[:, None]).topk(k)
            b, j = (right+self.b2[:, None]).topk(k)
            scores, pair = (a.unsqueeze(-1)+b.unsqueeze(-2)).flatten(-2).topk(count)
            pair = pair[..., :self.top]
            ii, jj = i.gather(-1, pair//k), j.gather(-1, pair%k)
            if replay is not None:
                close = (scores[..., 3:4]-scores[..., 4:5]) <= self.decode_tie
                ids = replay.resolve(layer, ii*self.c.sem_side+jj, close)
                ii, jj = ids//self.c.sem_side, ids % self.c.sem_side
        raw = left.gather(-1, ii) + right.gather(-1, jj)
        return ii*self.c.sem_side + jj, raw.softmax(-1)

    def route(self, h, bank=None, replay=None, layer=None):
        with torch.autocast(h.device.type, enabled=False):
            z = self.pre(h.float())
            ids, prob = self.select(*self.scores(z, bank), replay, layer)
            shape = (*h.shape[:2], self.c.sem_heads, self.top)
            return z, ids.transpose(0, 1).reshape(shape), prob.transpose(0, 1).reshape(shape)

    def forward(self, h, info, bank=None, replay=None, layer=None):
        if self.shared != (bank is not None):
            raise ValueError('semantic bank ownership')
        z, idx, prob = self.route(h, bank, replay, layer)
        source = self if bank is None else bank
        v = source.values(idx+self.offset)
        read = self.read((v*prob[..., None]).sum(-2).flatten(-2))
        gate = self.gate(torch.cat((z, read), -1)).float().sigmoid()
        info.update(slots=idx, probs=prob.detach(), gate=gate.detach().squeeze(-1))
        return h + gate*self.out(read)

    @torch.no_grad()
    def usage(self, slots, valid):
        n, h = self.c.sem_side, self.c.sem_heads
        ids = slots.permute(2, 0, 1, 3).reshape(h, -1)
        weight = valid.flatten().float().repeat_interleave(self.top)[None].expand_as(ids)
        denom = weight[0].sum()
        counts = tuple(torch.zeros_like(self.b1).scatter_add_(1, side, weight) for side in (ids//n, ids % n))
        return counts, denom

    @torch.no_grad()
    def commit(self, counts, denom):
        if not self.training:
            return
        for count, bias, ema in zip(counts, (self.b1, self.b2), (self.ema1, self.ema2)):
            relative = count * (self.c.sem_side/denom.clamp_min(1.)) - 1.
            present = denom > 0
            ema.lerp_(relative.clamp(-1., 4.), .15*present.float())
            updated = bias - .025*(2.*ema).tanh()
            bias.copy_(torch.where(present, (updated-updated.mean(-1, keepdim=True)).clamp(-6., 6.), bias))

    @torch.no_grad()
    def after_step(self, slots, valid):
        if self.training:
            self.commit(*self.usage(slots, valid))


@torch.no_grad()
def commit_readers(readers, slots, valid, shared):
    """Each reader commits once from one snapshot, with 1/4 pooled load for the shared bank."""
    if not readers or not all(r.training for r in readers.values()):
        return
    if not shared:
        for name, reader in readers.items():
            reader.after_step(slots[name], valid)
        return
    usage = {name: reader.usage(slots[name], valid) for name, reader in readers.items()}
    pooled = tuple(torch.stack([pair[j] for pair, _ in usage.values()]).mean(0) for j in (0, 1))
    for name, reader in readers.items():
        counts, denom = usage[name]
        reader.commit(tuple(.75*local+.25*all_reads for local, all_reads in zip(counts, pooled)), denom)


def masked_attention(scores, legal):
    # No softmax(-inf, ..., -inf). The all-empty row is exactly zero including its gradient.
    return scores.masked_fill(~legal, torch.finfo(scores.dtype).min).softmax(-1)*legal


class Witness(nn.Module):
    """T4. Transfer a one-step alignment only if the next observed symbol confirmed it."""
    def __init__(self):
        super().__init__()
        self.credit = nn.Parameter(torch.tensor(.6))
        self.trust = nn.Parameter(torch.tensor(.35))

    def forward(self, score, legal, confirmed, cache):
        # a0 is the *unmodified* pointer. One diagonal shift is fully parallel in training.
        raw = masked_attention(score, legal)
        if cache is None or not cache.pos:
            before = raw.new_zeros(raw.shape[0], 1, raw.size(-1))
        else:
            before = F.pad(cache.last_alignment, (0, raw.size(-1)-cache.pos))
        if cache is not None:
            end = cache.pos + raw.size(1)
            cache.last_alignment = (raw[:, :1, :end-1] if cache.serial else raw[:, -1:, :end]).clone()
            if cache.transaction:cache.first_alignment=raw[:, :1, :end-1].clone()
        previous = torch.cat((before, raw[:, :-1]), 1)
        diagonal = F.pad(previous[:, :, :-1], (1, 0))
        # n is the number of eligible sources in the preceding row of this document.
        n = (legal.sum(-1, keepdim=True).float()-1.).clamp_min(0.)
        hit = legal & confirmed
        ratio = n*diagonal
        local = (torch.log1p(ratio)-math.log(2.)).clamp(max=3.)*hit
        # A unit pseudo-count shrinks accidental hits. Uniform attention gives zero lift.
        lift = (torch.log1p((ratio*hit).sum(-1))-torch.log1p(hit.sum(-1).float())).clamp(-3., 3.)
        return score + self.credit*local, self.trust*lift, lift


class CopyDoc(nn.Module):
    """Head A continues sequences. Optional head B reads entities with learned log-distance decay."""
    def __init__(self, c, wildcard=False, guard=False, dual=False):
        super().__init__()
        self.dropout_seed = torch.initial_seed()+713
        self.dual,self.guard=dual,guard
        self.heads=2 if dual else 1
        self.dv=64
        d=c.d
        self.q = Linear(d,64,bias=False)
        self.k = Linear(d,64,bias=False)
        self.v = Linear(d,self.dv,bias=False)
        self.qn, self.kn = norm(64), norm(64)
        self.log_scale = nn.Parameter(torch.tensor(0.))
        self.beta1 = nn.Parameter(torch.tensor(1.5))
        self.beta2 = nn.Parameter(torch.tensor(2.0))
        self.gate = Linear(c.d+65,1)
        nn.init.normal_(self.gate.weight, std=.01)
        nn.init.constant_(self.gate.bias, -2.)
        self.dropout = c.pointer_dropout
        self.rng = None
        self.witness = Witness() if wildcard else None
        if guard:
            self.confidence = nn.Parameter(torch.tensor(-.35))
        if dual:
            self.q_b = Linear(d,64,bias=False)
            self.k_b = Linear(d,64,bias=False)
            self.v_b = Linear(d,self.dv,bias=False)
            self.qn_b, self.kn_b = norm(64), norm(64)
            self.log_scale_b = nn.Parameter(torch.tensor(0.))
            self.recency = nn.Parameter(torch.tensor(math.log(math.expm1(.20))))
            self.mixer = Linear(c.d+130,2)
            nn.init.normal_(self.mixer.weight,std=.005)
            with torch.no_grad():
                self.mixer.bias.copy_(torch.tensor([.35,0.]))

    def scale(self):
        return self.log_scale.clamp(math.log(.125), math.log(4.)).exp()

    def scale_b(self):
        return self.log_scale_b.clamp(math.log(.125), math.log(4.)).exp()

    def forward(self, h, x, prev2, prev, allowed, cache):
        z = h
        q = self.qn(self.q(z).float())
        key = self.kn(self.k(z).float())
        v = self.v(z)
        if self.dual:
            qb = self.qn_b(self.q_b(z).float())
            key = torch.cat((key,self.kn_b(self.k_b(z).float())), -1)
            v = torch.cat((v,self.v_b(z)), -1)
        tail = None if cache is None else cache.last_key
        if tail is None:
            tail = torch.zeros_like(key[:, :1])
        k = torch.cat((tail,key[:, :-1]),1)
        src,p1,p2 = x,prev,prev2
        start = 0
        if cache is not None:
            take = 1 if cache.serial else x.size(1)
            start,end = cache.pos,cache.pos+take
            cache.last_key = key[:, take-1:take].clone()
            if cache.transaction:
                cache.first_key = key[:, :1].clone()
            kk,vv = cache.copy_kv.unbind()
            kk[:, start:end].copy_(k[:,:take])
            vv[:, start:end, :v.size(-1)].copy_(v[:,:take])
            width = cache.width(end)
            k,v = kk[:,:width].to(k.dtype),vv[:,:width,:v.size(-1)].to(v.dtype)
            src,p1,p2 = cache.ids[:,2:width+2],cache.ids[:,1:width+1],cache.ids[:,:width]
        if isinstance(allowed,FlexDocuments):
            # Only the pointer needs all B*T*T source comparisons. Never used by GQA.
            allowed=document_mask(allowed.docs)
        if allowed is None:
            col = torch.arange(x.size(1),device=x.device)
            allowed = (col[None,:] <= col[:,None])[None]
        legal = allowed & ((src != BOS) & (src != MISSING) & (p1 != MISSING))[:,None,:] & (x != BOS)[:,:,None]
        same = (x[:,:,None] == p1[:,None,:]) & ((p1 != BOS) & (p1 != MISSING))[:,None,:]
        two = same & (prev[:,:,None] == p2[:,None,:]) & (p2 != MISSING)[:,None,:]
        score = tile_bmm(q,k[...,:64].transpose(1,2)).float()*(self.scale()/8.)
        score = score+self.beta1*same+self.beta2*two
        extra = 0.
        detail = {}
        if self.witness is not None:
            score,extra,lift = self.witness(score,legal,same & (p2 != MISSING)[:,None,:],cache)
            detail['lift'] = lift.detach()
        present = legal.any(-1)
        def read(scores, values):
            att = masked_attention(scores,legal)
            high = scores.masked_fill(~legal, torch.finfo(scores.dtype).min).amax(-1).masked_fill(~present,0.)
            return att, tile_bmm(att,values).float(), high
        alpha,ctx,peak = read(score,v[...,:self.dv])
        if self.dual:
            # Absolute cache coordinates make this identical for full, chunked and single queries.
            t = torch.arange(start,start+x.size(1),device=x.device)
            s = torch.arange(src.size(1),device=x.device)
            distance = (t[:,None]-s).clamp_min(0).float().log1p()
            sb = tile_bmm(qb,k[...,64:].transpose(1,2)).float()*(self.scale_b()/8.)
            sb = sb-F.softplus(self.recency)*distance
            second,cb,pb = read(sb,v[...,self.dv:])
            mixer_input = torch.cat((h,ctx,cb,peak[...,None],pb[...,None]),-1)
            weights = self.mixer(mixer_input).float().softmax(-1)
            wa,wb = weights.unbind(-1)
            # Head B has no n-gram features. Witness influences only head A.
            if self.witness is not None:
                extra = extra*wa
            detail.update(head_weights=weights.detach())
            if not self.training and not torch.is_inference_mode_enabled():
                detail.update(alpha_a=alpha.detach(),alpha_b=second.detach())
            alpha = wa[...,None]*alpha + wb[...,None]*second
            ctx = wa[...,None]*ctx + wb[...,None]*cb
            peak = wa*peak+wb*pb
        gate = self.gate(torch.cat((h,ctx,peak[...,None]),-1)).float().squeeze(-1)+extra
        if self.training and self.dropout:
            if self.rng is None or self.rng.device != x.device:
                self.rng = torch.Generator(device=x.device).manual_seed(self.dropout_seed)
            present = present & (torch.rand(gate.shape,device=x.device,generator=self.rng)>=self.dropout)
        if self.guard:
            detail.update(guard_weight=self.confidence, pre_gate=gate)
        lam = torch.where(present,gate.sigmoid(),0.)
        return dict(alpha=alpha,src=src,lam=lam,gate_logit=gate,enabled=present,**detail)


def apply_confidence(pointer, confidence, positions=None):
    """The extra scalar is the last gate coefficient, separated to reuse the original projection."""
    if positions is None:
        gate,enabled = pointer['gate_logit'],pointer['enabled']
    else:
        gate,enabled = pointer['gate_logit'][positions],pointer['enabled'][positions]
    if 'guard_weight' in pointer:
        value = confidence.detach().clamp(-12.,0.)
        initial = pointer['pre_gate'] if positions is None else pointer['pre_gate'][positions]
        gate = initial + pointer['guard_weight']*((value+3.)/3.)
        if positions is None:
            pointer['log_p_max'] = value
    lam = torch.where(enabled,gate.sigmoid(),0.)
    if positions is None:
        pointer.update(gate_logit=gate,lam=lam)
    return gate,enabled,lam


def target_mass(pointer, y):
    """Return only P_copy(y). O(B*T) output, O(B*T*S) comparisons, no V-sized copy tensor."""
    return (pointer['alpha']*(pointer['src'][:, None, :] == y[:, :, None])).sum(-1)


def mix_nll(base_nll, mass, gate_logit, enabled):
    """Stable normalized mixture. An impossible branch has zero derivative, never log(0)."""
    nonzero = (mass > 0) & enabled
    safe = torch.where(nonzero, mass, 1.)
    lm = -base_nll + torch.where(enabled, F.logsigmoid(-gate_logit), 0.)
    copy = (F.logsigmoid(gate_logit)+safe.log()).masked_fill(~nonzero, -torch.inf)
    return -torch.logaddexp(lm, copy)


def _head_tile(hidden, weight, labels, confidence, z_loss=0.):
    # Under autocast only the matrix product may be BF16. The normalization,
    # supervised log probabilities and detached top-1 statistic are always FP32.
    logits = F.linear(hidden, weight).float()
    lp = logits.log_softmax(-1)
    nll = F.nll_loss(lp, labels, ignore_index=-100, reduction='none')
    # max(log_softmax) == max_logit - logsumexp. Reuse that reduction.
    peak = lp.detach().amax(-1) if confidence else None
    z=(logits.logsumexp(-1).square()*z_loss).masked_fill(labels<0,0.) if z_loss else torch.zeros_like(nll)
    return nll, peak, z


def chunked_ce(hidden, weight, labels, chunk=512, confidence=True, *, z_loss=None):
    """Only hidden slices, tied weight references and labels survive to recomputation."""
    if not 1 <= chunk <= 2048 or hidden.shape[:-1] != labels.shape or not labels.numel():
        raise ValueError('invalid chunk or label shape')
    h, y = hidden.flatten(0, -2), labels.reshape(-1)
    losses, peaks, penalties = [], [], []
    for start in range(0, y.numel(), chunk):
        args = (h[start:start+chunk], weight, y[start:start+chunk], confidence, z_loss or 0.)
        if torch.is_grad_enabled() and (h.requires_grad or weight.requires_grad):
            ce, peak, penalty = checkpoint(_head_tile, *args, use_reentrant=False, preserve_rng_state=False)
        else:
            ce, peak, penalty = _head_tile(*args)
        losses.append(ce)
        if z_loss is not None: penalties.append(penalty)
        if confidence:
            peaks.append(peak)
    result=(torch.cat(losses).view_as(labels), torch.cat(peaks).view_as(labels) if confidence else None)
    return (*result,torch.cat(penalties).view_as(labels)) if z_loss is not None else result


def chunked_loss_ce(hidden, weight, labels, chunk_tokens=512, *, z_loss=0.):
    ce, _, z = chunked_ce(hidden, weight, labels, chunk_tokens, False,z_loss=z_loss)
    return (ce.sum()+z.sum())/(labels >= 0).sum().clamp_min(1)


def likelihood(hidden, weight, y, pointer=None, chunk=512, *, z_loss=None):
    # The gate and source scores remain outside the checkpoint. Gradients reach
    # both branches, while masked query positions have no direct output gradient.
    guard = pointer is not None and 'guard_weight' in pointer
    base, peak, z = chunked_ce(hidden, weight, y, chunk, guard,z_loss=z_loss or 0.)
    if pointer is None:
        return (base,base,z) if z_loss is not None else (base,base)
    if guard:
        apply_confidence(pointer, peak)
    mass = target_mass(pointer, y)
    pointer['target_mass'] = mass.detach()
    mixed = mix_nll(base, mass, pointer['gate_logit'], pointer['enabled'])
    pair=(mixed.masked_fill(y < 0, 0.),base)
    return (*pair,z) if z_loss is not None else pair


def full_probs(logits, pointer, copy_factor=None):
    lm = logits.float().softmax(-1)
    if pointer is None:
        return lm
    if 'guard_weight' in pointer:
        apply_confidence(pointer,lm.detach().amax(-1).clamp_min(1e-30).log())
    alpha,lam = pointer['alpha'],pointer['lam'].unsqueeze(-1)
    if copy_factor is not None:
        lam=lam*copy_factor
    idx = pointer['src'].clamp_max(lm.size(-1)-1)[:,None,:].expand_as(alpha)
    return (lm*(1.-lam)).scatter_add(-1,idx,lam*alpha)


class MTP(nn.Module):
    """At position s, fuse h_(s-1) with the known x_s, then predict y_s=x_(s+1)."""
    def __init__(self,c):
        super().__init__()
        self.hn,self.en = norm(c.d),norm(c.d)
        self.fuse = Linear(2*c.d,c.d,bias=False)
        self.block = Block(c)
        self.final = norm(c.d)

    def inputs(self,previous,embedding,ids):
        # Never bring the preceding document's final state across a BOS.
        previous = previous.masked_fill((ids==BOS)[...,None],0.)
        return self.fuse(torch.cat((self.hn(previous),self.en(embedding)),-1))

    def forward(self,h,x,model,isolated=None,prepared=None):
        previous = F.pad(h[:,:-1],(0,0,1,0))
        z = self.inputs(previous,model.emb(x),x)
        rel,allowed = prepared if prepared is not None else masks(x,None,isolated)
        rope = tuple(v[rel].unsqueeze(-2) for v in model.rope.unbind())
        out,_ = self.block(z,rope,allowed,None,0)
        return self.final(out)


class Model(nn.Module):
    def __init__(self, c=Config()):
        super().__init__()
        self.c = c
        self.pack_documents = None
        self.use_shared = c.semantic == 'shared'
        self.use_muon = c.optimizer == 'muon'
        self.anchor = c.base_anchor if c.confidence_guard else 0.
        self.emb = nn.Embedding(c.vocab,c.d)
        nn.init.normal_(self.emb.weight,std=.02)
        self.layers = nn.ModuleList(Block(c) for _ in range(c.layers))
        self.final = norm(c.d)
        self.memory = self.bank = self.pointer = self.mtp = None
        self.depth = nn.ModuleDict()
        self.semantic = nn.ModuleDict()
        self.cache_dtype = torch.float32
        self.export_meta = {}
        # Optional branches never change another branch's initial parameters
        # or the RNG used by the training process.
        seed = torch.initial_seed()
        with torch.random.fork_rng(devices=[]):
            if c.static_engram:
                torch.random.default_generator.manual_seed(seed+101)
                self.memory = Static(c)
                for table in self.memory.tables:
                    nn.init.normal_(table.weight,std=.02)
            if c.readers:
                torch.random.default_generator.manual_seed(seed+213)
                sc = replace(c, sem_value=2*c.sem_value) if self.use_shared else c
                if self.use_shared:
                    self.bank = SharedBank(sc)
                self.semantic = nn.ModuleDict({str(i):Semantic(sc,shared=self.use_shared) for i in c.readers})
            if c.copydoc != 'none':
                torch.random.default_generator.manual_seed(seed+317)
                self.pointer = CopyDoc(c, wildcard=c.witness, guard=c.confidence_guard,dual=c.copydoc=='dual')
                self.pointer.dropout_seed = seed+713
            if c.depth_route:
                torch.random.default_generator.manual_seed(seed+911)
                self.depth = nn.ModuleDict({str(i):DepthRoute(c) for i in range(1,c.layers)})
            if c.mtp:
                torch.random.default_generator.manual_seed(seed+1411)
                self.mtp = MTP(c)
        phase = torch.arange(c.context, dtype=torch.float32)[:,None]*c.theta**(
            -torch.arange(0,c.head,2,dtype=torch.float32)/c.head)
        self.register_buffer('rope',torch.stack((phase.cos(),phase.sin())),persistent=False)

    def make_cache(self, draft=False):
        if draft and self.mtp is None:
            raise ValueError('MTP is disabled')
        return DraftCache(self) if draft else Cache(self)

    def features(self, ids, cache=None, isolated=None, stable_decode=False, addresses_only=False, prepared=None):
        """Default accepts packed documents. isolated is reserved for right-padded single docs."""
        if cache is not None:
            if (cache.model is not self or self.training or torch.is_grad_enabled()
                    or ids.size(0) != 1 or torch.is_autocast_enabled(ids.device.type)):
                raise ValueError('cache requires batch-one FP32 inference')
        if ids.ndim != 2 or not ids.size(1) or ids.size(1) > self.c.context:
            raise ValueError('context overflow or empty input')
        if cache is not None:
            cache.make_room(ids)
        a,b = history_ids(ids,cache)
        rel, allowed = prepared if prepared is not None else masks(ids, cache, isolated)
        rope = tuple(v[rel].unsqueeze(-2) for v in self.rope.unbind())
        x = self.emb(ids)
        mem = self.memory(a,b,ids) if self.memory is not None else None
        info = {'semantic': {}, 'pointer': None, 'depth': {}}
        replay = None
        if (self.semantic and not self.training and (stable_decode or cache is not None)
                and len(ids) == 1 and ids.size(1) < self.c.context and not addresses_only):
            replay = PrefixRouting(self, ids, cache)
        value0 = checkpoints = None
        for i, block in enumerate(self.layers):
            route = None
            if self.depth:
                if i % self.c.depth_stride == 0:
                    # Embedding, h4, h8 and h12. These tensors belong to this
                    # invocation. They are never carried to a future KV decode step.
                    anchor = F.rms_norm(x.float(), (self.c.d,), eps=1e-5).unsqueeze(-2)
                    checkpoints = anchor if i == 0 else torch.cat((checkpoints, anchor), -2)
                if i:
                    route = self.depth[str(i)]
                    x, weights = route(x, checkpoints)
                    info['depth'][str(i)] = weights
            if self.memory is not None and i in self.c.static_layers:
                x=self.memory.inject(x,mem,self.c.static_layers.index(i))
            if str(i) in self.semantic:
                detail = {}
                x = self.semantic[str(i)](x, detail, self.bank, replay, str(i))
                info['semantic'][str(i)] = detail
                if addresses_only and i == self.c.readers[-1]:
                    return None, info
            x, value0 = block(x, rope, allowed, cache, i, value0, route)
        info['address_replays'] = int(replay is not None and replay.addresses is not None)
        h = self.final(x)
        if self.pointer is not None:
            info['pointer'] = self.pointer(h, ids, a, b, allowed, cache)
        if cache is not None:
            cache.pos += 1 if cache.serial else ids.size(1)
        return h, info

    def head(self,h):
        return linear(h,self.emb.weight)

    def forward(self, x, labels=None, *, cache=None, isolated=None, return_terms=False):
        if labels is not None:
            if cache is not None:
                raise ValueError('training cannot mutate a decoder cache')
            return self.objective(x,labels,isolated,return_terms)
        h, info = self.features(x, cache=cache, isolated=isolated, stable_decode=not self.training)
        scores = self.head(h)
        if self.pointer is not None:
            scores = full_probs(scores,info['pointer']).clamp_min(torch.finfo(torch.float32).tiny).log()
        return scores,info

    def nll(self,x,y,isolated=None):
        h,info = self.features(x,isolated=isolated)
        mix,base = likelihood(h,self.emb.weight,y,info['pointer'],self.c.chunk_tokens)
        return mix,base,info

    def objective(self,x,y,isolated=None,return_terms=False):
        prepared=masks(x,None,isolated,self.pack_documents if self.training else None)
        h,info = self.features(x,isolated=isolated,prepared=prepared)
        z=self.c.z_loss if self.training else 0.
        mix,base,penalty = likelihood(h,self.emb.weight,y,info['pointer'],self.c.chunk_tokens,z_loss=z)
        valid = y>=0
        n = valid.sum().clamp_min(1)
        draft_loss = mix.new_zeros(())
        if self.mtp is not None:
            draft_h = self.mtp(h,x,self,isolated,prepared)
            # The known x_s comes from the input, even when its label is masked.
            # Supervise y_s only if h_(s-1) and x_s are in this same document.
            targets = y.masked_fill(x==BOS,-100).clone()
            targets[:,0] = -100
            draft_loss = chunked_loss_ce(draft_h,self.emb.weight,targets,self.c.chunk_tokens,z_loss=z)
        main,anchor=mix.sum()/n,base.sum()/n
        # Keep log Z outside the probability mixture and outside the anchor.
        info['z_loss']=(penalty.sum()/n).detach()
        main=main+penalty.sum()/n
        terms=torch.stack((main,anchor,draft_loss))
        info['loss_parts']=terms.detach()
        if return_terms:
            return terms,info
        return main+self.anchor*anchor+self.c.mtp_weight*draft_loss,info

    @torch.no_grad()
    def after_optimizer_step(self,info,valid):
        if self.training:
            slots={key:row['slots'] for key,row in info['semantic'].items()}
            commit_readers(self.semantic,slots,valid,self.use_shared)


class Usage:
    """Accumulate valid reader hits over microbatches. One EMA commit per optimizer update."""
    def __init__(self,model):
        self.hits={k:torch.zeros((s.c.sem_heads,s.c.sem_side**2),device=model.emb.weight.device,
                                 dtype=torch.int64) for k,s in model.semantic.items()}
        self.stats=torch.zeros(4,device=model.emb.weight.device,dtype=torch.float64)
        self.window_start={}

    @torch.no_grad()
    def add(self,info,valid):
        for k,reader in info['semantic'].items():
            hist=self.hits[k]
            idx=reader['slots'].permute(2,0,1,3).reshape(hist.size(0),-1)
            weight=valid.flatten().long().repeat_interleave(Semantic.top)[None].expand_as(idx)
            hist.scatter_add_(1,idx,weight)
        self.stats[0]+=valid.sum()
        p=info['pointer']
        if p is not None:
            self.stats[1]+=(valid*p['lam'].detach()).sum()
            self.stats[2]+=(valid*(p['target_mass']>0)).sum()
            if 'head_weights' in p:
                self.stats[3]+=(valid*p['head_weights'][...,1]).sum()

    @torch.no_grad()
    def commit(self,model,freeze=False):
        if freeze or not model.training or not self.hits:
            return
        usage={}
        for k,hist in self.hits.items():
            table=hist.view(model.c.sem_heads,model.c.sem_side,model.c.sem_side)
            usage[k]=(table.sum(2).float(),table.sum(1).float())
        pooled=tuple(torch.stack([counts[j] for counts in usage.values()]).mean(0) for j in (0,1))
        for k,reader in model.semantic.items():
            pair=usage[k]
            if model.use_shared:
                pair=tuple(.75*here+.25*there for here,there in zip(pair,pooled))
            reader.commit(pair,pair[0][0].sum())

    @torch.no_grad()
    def merge(self,other):
        self.stats+=other.stats
        for k,hits in other.hits.items():
            self.hits[k]+=hits

    def state_dict(self):
        return dict(hits=self.hits,stats=self.stats,window_start=self.window_start)

    def load_state_dict(self,state):
        if set(self.hits)!=set(state['hits']):
            raise ValueError('reader counters do not match model')
        for k,v in self.hits.items():
            v.copy_(state['hits'][k])
        self.stats.copy_(state['stats'])
        self.window_start={k:v.to(self.stats.device) for k,v in state.get('window_start',{}).items()}

    @torch.no_grad()
    def window(self):
        counts={k:v-self.window_start.get(k,0) for k,v in self.hits.items()}
        self.window_start={k:v.clone() for k,v in self.hits.items()}
        if len(counts)>1:
            counts['combined']=torch.stack(list(counts.values())).sum(0)
        metrics={}
        for k,c in counts.items():
            p=c.double()/c.sum(-1,keepdim=True).clamp_min(1)
            eff=(-(p*p.clamp_min(1e-30).log()).sum(-1)).exp()*(p.sum(-1)>0)
            top=p.topk(max(1,math.ceil(p.size(-1)*.01)),-1).values.sum(-1)
            metrics[k]=dict(effective_slots=eff.tolist(),top_one_pct=top.tolist())
        return metrics

    def report(self,model):
        total,lam,hit,wb=self.stats.tolist()
        dead={k:float((v==0).float().mean()) for k,v in self.hits.items()}
        if model.use_shared and self.hits:
            dead['union']=float((torch.stack(list(self.hits.values())).sum(0)==0).float().mean())
        return dict(semantic_dead=dead,copy_lambda=lam/max(1,total),copy_hit_rate=hit/max(1,total),
                    head_b=wb/max(1,total),supervised=int(total))


def param_groups(m):
    groups = {'matrix': [], 'nodecay': [], 'values': [], 'keys': []}
    for name, p in m.named_parameters():
        if name.startswith('memory.tables.') or name.endswith('.values.weight'):
            key = 'values'
        elif name.endswith(('.k1', '.k2')):
            key = 'keys'
        elif p.ndim <= 1 or name == 'emb.weight':
            key = 'nodecay'
        else:
            key = 'matrix'
        groups[key].append(p)
    return [dict(group=key, params=ps, lr=ADAM_PEAK*mult, mult=mult, weight_decay=wd)
            for (key, ps), mult, wd in zip(groups.items(), (1, 1, 5, 2), (.03, 0., 0., 0.)) if ps]


HIDDEN = re.compile(r'layers\.\d+\.(q|kv|out|up|down)\.weight')
MUON_PEAK = .02
ADAM_PEAK = 5.6e-4
MUON_MOMENTUM = .95
FAST_QUINTIC = (3.4445, -4.7750, 2.0315)
REFINE_QUINTIC = (15./8., -5./4., 3./8.)


def muon_multiplier(rows, cols, peak=MUON_PEAK):
    # A shared schedule fraction. The peak is defined before the tall-matrix correction.
    # peak=None selects the alternative 0.2*sqrt(max(R,C)) Adam RMS reference.
    base = .2*math.sqrt(cols) if peak is None else peak/ADAM_PEAK
    return base*math.sqrt(max(1., rows/cols))


def polar5(g, dtype=None, *, classic=False):
    """Five quintic iterations on the short side. Supports [R,C] or [N,R,C]."""
    if g.ndim not in (2, 3) or min(g.shape[-2:]) == 0:
        raise ValueError('expected nonempty matrices')
    rows, cols = g.shape[-2:]
    dtype = dtype or (torch.bfloat16 if g.is_cuda else torch.float32)
    with torch.autocast(g.device.type, enabled=False):
        x = g.float().reshape(-1, rows, cols)
        # Normalize separately, including on batched updates. A zero matrix stays zero.
        x = (x / x.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-7)).to(dtype)
        if rows > cols:
            x = x.mT
        # The first three polynomials expand small singular values. The final
        # two interpolate toward a quintic with a fixed point at one.
        for i in range(5):
            a, b, c = FAST_QUINTIC
            gram = torch.bmm(x, x.mT)
            if i == 0 and not classic:
                # ||X||_2 <= ||(XX^T)^2||_F^(1/4). Reuse the square already
                # required by the quintic. This tighter bound costs no extra GEMM.
                square = torch.bmm(gram, gram)
                scale = .97*square.float().norm(dim=(-2, -1), keepdim=True).clamp_min(1e-12).pow(-.25)
                s2 = scale.square()
                x = (x.float()*scale).to(dtype)
                correction = (gram.float()*(b*s2)+square.float()*(c*s2.square())).to(dtype)
            elif i >= 3 and not classic:
                # RMS singular-value energy (trace / short side) is already
                # available. Low-energy updates need more expansion of small modes.
                energy = gram.diagonal(dim1=-2, dim2=-1).float().mean(-1)[:, None, None]
                expansion = ((.80-energy)/.30).clamp(0., 1.)
                a0, a1, a2 = [ref+(fast-ref)*expansion
                              for fast, ref in zip(FAST_QUINTIC, REFINE_QUINTIC)]
                square = torch.bmm(gram, gram)
                correction = (gram.float()*a1 + square.float()*a2).to(dtype)
                x = (x.float()*a0 + torch.bmm(correction, x).float()).to(dtype)
                continue
            else:
                correction = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
            x = torch.baddbmm(x, correction, x, beta=a)
        return (x.mT if rows > cols else x).reshape_as(g)


def muon_flops(m):
    """Optimizer-only matrix work per update, separate from model forward accounting."""
    if not m.use_muon:
        return 0
    work = 0
    for name, p in m.named_parameters():
        if HIDDEN.fullmatch(name):
            r, s = sorted(p.shape)
            work += 5*(4*r*r*s+2*r**3)
    return work


class Muon(torch.optim.Optimizer):
    """Nesterov EMA, shape-batched polar updates and decoupled weight decay."""
    def __init__(self, groups):
        super().__init__(groups, dict(momentum=MUON_MOMENTUM, weight_decay=.03))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            params = [p for p in group['params'] if p.grad is not None]
            if not params:
                continue
            grads = [p.grad for p in params]
            buffers = []
            for p in params:
                st = self.state[p]
                if not st:
                    st['momentum_buffer'] = torch.zeros_like(p)
                    st['step'] = 0
                st['step'] += 1
                buffers.append(st['momentum_buffer'])
            mu, lr = group['momentum'], group['lr']
            torch._foreach_lerp_(buffers, grads, 1.-mu)
            lookahead = torch.stack(grads).lerp_(torch.stack(buffers), mu)
            update = polar5(lookahead).float()
            torch._foreach_mul_(params, 1.-lr*group['weight_decay'])
            torch._foreach_add_(params, list(update.unbind()), alpha=-lr)


def partition(m, peak=MUON_PEAK):
    adam = param_groups(m)
    if not m.use_muon:
        return adam, []
    hidden = {}
    identities = set()
    for name, p in m.named_parameters():
        if HIDDEN.fullmatch(name):
            if p.ndim != 2:
                raise ValueError(name)
            hidden.setdefault(tuple(p.shape), []).append(p)
            identities.add(id(p))
    for group in adam:
        group['params'] = [p for p in group['params'] if id(p) not in identities]
    muon = []
    for shape, params in sorted(hidden.items()):
        mult = muon_multiplier(*shape, peak=peak)
        muon.append(dict(group='muon', shape=shape, params=params, lr=ADAM_PEAK*mult, mult=mult,
                         weight_decay=.03, momentum=MUON_MOMENTUM))
    return [g for g in adam if g['params']], muon


class HybridOptimizer:
    def __init__(self, adam, muon, dev):
        self.adamw = torch.optim.AdamW(adam, betas=(.9,.95), fused=dev.type == 'cuda')
        self.muon = Muon(muon)
        self.param_groups = self.adamw.param_groups + self.muon.param_groups

    def step(self):
        self.muon.step()
        self.adamw.step()

    def zero_grad(self, set_to_none=True):
        self.muon.zero_grad(set_to_none=set_to_none)
        self.adamw.zero_grad(set_to_none=set_to_none)

    def state_dict(self):
        return dict(adamw=self.adamw.state_dict(), muon=self.muon.state_dict())

    def load_state_dict(self, state):
        self.adamw.load_state_dict(state['adamw'])
        self.muon.load_state_dict(state['muon'])
        self.param_groups = self.adamw.param_groups + self.muon.param_groups


def optimizer(m, dev, peak=MUON_PEAK):
    adam, muon = partition(m, peak)
    if muon:
        return HybridOptimizer(adam, muon, dev)
    return torch.optim.AdamW(adam,betas=(.9,.95),fused=dev.type=='cuda')



def budget(model,length=None):
    """Dense forward matrix FLOPs, full attention products, two operations per MAC."""
    c=model.c
    t=c.context if length is None else length
    if t<1 or t>c.context: raise ValueError(t)
    count=lambda sub: sum(p.numel() for p in sub.parameters()) if sub is not None else 0
    total=count(model)
    static=count(model.memory.tables) if model.memory else 0
    sem=count(model.bank.values) if model.bank else sum(count(s.values) for s in model.semantic.values())
    d=c.d
    block=2*d*d+2*d*c.kv*c.head+3*d*c.ff+2*t*d
    core=c.layers*block+d*c.vocab
    sm=len(c.static_layers)*(d+2*c.mem+2*c.mem*d) if model.memory else 0
    h,k,n=c.sem_heads,c.sem_key,c.sem_side
    v=c.sem_value*(2 if model.use_shared else 1)
    readers=len(model.semantic)*(d*h*2*k+2*h*k*n+h*v*d+d+h*v)
    depth=sum(2*d*(1+int(i)//c.depth_stride) for i in model.depth)
    ptr=(c.pointer_heads*(3*d*64+2*t*64)+d+65+(2*(d+130) if c.pointer_heads==2 else 0)
         if c.pointer_heads else 0)
    draft=2*d*d+block+d*c.vocab if model.mtp else 0
    main=core+sm+readers+depth+ptr
    parameter_names=set(dict(model.named_parameters()))
    buf_bytes=sum(tensor.numel()*tensor.element_size() for name,tensor in model.state_dict().items()
                  if name not in parameter_names)
    # Cache storage, excluding cursors, IDs and transient verification rows.
    base_kv=2*c.context*c.kv*c.head*c.layers
    mtp_kv=2*c.context*c.kv*c.head if c.mtp else 0
    pointer_kv=2*c.context*64*c.pointer_heads
    kv=base_kv+mtp_kv+pointer_kv
    return dict(total_params=total,greedy_params=total-count(model.mtp),dense_params=total-static-sem,
                static_values=static,semantic_values=sem,tied_params=c.vocab*d,mtp_params=count(model.mtp),
                depth_params=count(model.depth),pointer_params=count(model.pointer),length=t,
                main_flops_token=2*main,training_flops_token=2*(main+draft),mtp_flops_token=2*draft,
                depth_flops_token=2*depth,depth_delta_pct=100*depth/(main-depth),
                muon_flops_step=muon_flops(model),kv_main_bf16_bytes=2*base_kv,
                kv_pointer_bf16_bytes=2*pointer_kv,kv_draft_bf16_bytes=2*mtp_kv,
                kv_total_bf16_bytes=2*kv,kv_total_fp32_bytes=4*kv,
                cache_id_bytes=(c.context+3)*8,
                pointer_tail_fp32_bytes=4*(64*c.pointer_heads+(c.context if c.witness else 0)),
                bf16_parameter_bytes=2*total,fp32_routing_buffer_bytes=buf_bytes,
                frequency_bytes=8*c.vocab,export_tensor_bytes=2*total+buf_bytes+8*c.vocab)


def sync(device):
    if device.type=='cuda':
        torch.cuda.synchronize(device)


class DraftCache:
    """MTP sees the confirmed pair (h_(s-1), x_s). Only one extra attention layer."""
    def __init__(self, m):
        c=m.c
        self.model=m
        self.pos=0
        self.start=0
        self.kv=m.emb.weight.new_zeros(2,1,c.kv,c.context,c.head,dtype=m.cache_dtype)

    def width(self,end):
        return end

    def store(self, i, k, v):
        end=self.pos+k.size(-2)
        a,b=self.kv.unbind()
        a[:,:,self.pos:end].copy_(k)
        b[:,:,self.pos:end].copy_(v)
        return a[:,:,:end].to(k.dtype),b[:,:,:end].to(v.dtype)

    def advance(self, previous, ids, predict):
        m,s=self.model,self.model.mtp
        if self.pos+ids.size(1)>m.c.context:
            raise ValueError('draft context overflow')
        rel,allowed=masks(ids,self,False)
        rope=tuple(v[rel].unsqueeze(-2) for v in m.rope.unbind())
        z=s.inputs(previous,m.emb(ids),ids)
        if predict:
            h,_=s.block(z,rope,allowed,self,0)
            logits=m.head(s.final(h))
        else:
            # Prefill and the second accepted token need no draft query, FFN or output projection.
            block,c=s.block,m.c
            k,v=block.kv(block.pre(z)).unflatten(-1,(2,c.kv,c.head)).unbind(2)
            k=block.rotate(block.kn(k).to(v.dtype),rope).transpose(1,2)
            self.store(0,k,v.transpose(1,2))
            logits=None
        self.pos+=ids.size(1)
        return logits


def greedy_ids(m,h,info,last=False,copy_factor=None):
    p=info['pointer']
    if last:
        h=h[:,-1:]
        if p is not None:
            p={k:(v[:,-1:] if k!='src' and v.ndim>=2 else v) for k,v in p.items()}
    logits=m.head(h)
    if p is None:
        return logits.argmax(-1)
    return full_probs(logits,p,copy_factor).argmax(-1)


class GreedyState:
    """A pending token is already chosen by the main model. The draft proposes its successor."""
    def __init__(self,m,prompt,*,draft=False):
        if m.training or torch.is_grad_enabled() or len(prompt)!=1:
            raise ValueError('eval and batch-one inference required')
        if draft and m.mtp is None:
            raise ValueError('no MTP head')
        self.model=m
        self.echo=None
        self.output=None
        self.cache=Cache(m)
        h,info=m.features(prompt,cache=self.cache)
        self.next=greedy_ids(m,h,info,last=True)
        self.last=h[:,-1:].clone()
        self.draft=DraftCache(m) if draft else None
        if draft:
            self.draft.advance(F.pad(h[:,:-1],(0,0,1,0)),prompt,False)
        self.accepted=self.trials=self.replays=self.main_calls=0

    def _main(self,ids):
        tile_context = VERIFY_TILE.set(self.cache.transaction or self.cache.serial)
        try:
            h,info=self.model.features(ids,cache=self.cache)
            self.replays+=info['address_replays']
            self.main_calls+=1
            # Each verifier row sees only its own proposed prefix. A rejected
            # proposal never enters committed echo state.
            factor=self.echo.factors(self.output,ids) if self.echo is not None else None
            return h,greedy_ids(self.model,h,info,copy_factor=factor)
        finally:
            VERIFY_TILE.reset(tile_context)

    def single(self, canonical=False):
        """One committed token. Canonical mode uses the verifier tile for bitwise state comparison."""
        current=self.next
        if self.draft is not None:
            self.draft.advance(self.last,current,False)
        if canonical and self.cache.pos<self.model.c.context:
            # Independent one-token writer: never appends or rolls back a second KV row.
            self.cache.serial=True
            try:
                h,choices=self._main(F.pad(current,(0,1),value=BOS))
                self.cache.ids[:,self.cache.pos+2].fill_(MISSING)
            finally:
                self.cache.serial=False
        else:
            h,choices=self._main(current)
        self.next=choices[:,:1].clone()
        self.last=h[:,:1].clone()
        return current

    def speculate(self, override=None):
        if self.draft is None or self.cache.pos+2>self.model.c.context:
            raise ValueError('verification requires two free positions and one draft head')
        current=self.next
        proposal=self.draft.advance(self.last,current,True).argmax(-1)
        if override is not None:  # offline branch tests only; verification is never bypassed
            proposal=override
        self.cache.begin_pair()
        pair=torch.cat((current,proposal),1)
        h,choices=self._main(pair)
        accept=torch.equal(choices[:,:1],proposal)
        self.cache.finish_pair(accept)
        self.trials+=1
        if accept:
            self.accepted+=1
            self.draft.advance(h[:,:1],proposal,False)
        n=1+int(accept)
        self.last=h[:,n-1:n].clone()
        self.next=choices[:,n-1:n].clone()
        if self.draft.pos!=self.cache.pos:
            raise RuntimeError('draft and main positions differ')
        return pair[:,:n]



@torch.inference_mode()
def generate(m,prefix,count,spec=False,temp=0.,top_p=.9,penalty=1.,seed=123,stops=(),echo=None):
    """Return new token IDs and real draft decisions. Sampling uses the final probability mixture."""
    if not prefix or count<1 or len(prefix)+count>m.c.context:
        raise ValueError('prefix plus continuation must fit the context')
    if min(prefix)<0 or max(prefix)>=m.c.vocab:
        raise ValueError('invalid prompt token')
    if temp<0 or not 0<top_p<=1 or penalty<=0:
        raise ValueError('sampling settings')
    if spec and (temp!=0 or m.mtp is None):
        raise ValueError('speculative decoding requires MTP and greedy sampling')
    m.eval()
    device=m.emb.weight.device
    ids=torch.as_tensor(prefix,device=device,dtype=torch.long)[None]
    output=[]
    stop=set(stops)
    if temp:
        state=None
        rng=torch.Generator(device=device).manual_seed(seed)
        cache=Cache(m)
    else:
        state=GreedyState(m,ids,draft=spec)
        state.echo,state.output=echo,output
    while len(output)<count:
        if temp:
            h,info=m.features(ids,cache=cache)
            p=info['pointer']
            if p is not None:
                p={k:(v[:,-1:] if k!='src' and v.ndim>=2 else v) for k,v in p.items()}
            lm=m.head(h[:,-1:])
            scores=full_probs(lm,p,echo.scale(output) if echo is not None else None)[:,0].clamp_min(1e-35).log()
            if penalty!=1 and output:
                prior=torch.tensor([list(dict.fromkeys(output))],device=device)
                scores.scatter_(1,prior,scores.gather(1,prior)*penalty)
            ranked,index=(scores/temp).sort(descending=True)
            prob=ranked.softmax(1)
            prob.masked_fill_(prob.cumsum(1)-prob>=top_p,0.)
            ids=index.gather(1,torch.multinomial(prob,1,generator=rng))
            chosen=ids
        elif spec and count-len(output)>=2:
            chosen=state.speculate()
        else:
            chosen=state.single(canonical=spec)
        for token_id in chosen[0].tolist():
            output.append(token_id)
            if token_id in stop:
                break
        if output[-1] in stop:
            break
    accepted,offered=(state.accepted,state.trials) if state else (0,0)
    return output,dict(accepted=accepted,offered=offered,acceptance=accepted/max(1,offered),
                       main_calls=state.main_calls if state else len(output),
                       address_replays=state.replays if state else None)


def load_model(path,device='cpu',dtype=torch.float32):
    """Exported weights are quantized BF16. Keep FP32 masters for routing, norms and decoding."""
    if dtype not in (torch.float32,torch.bfloat16):
        raise ValueError('supported KV storage types: fp32, bf16')
    obj=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
    if obj.get('format')!=FORMAT:
        raise ValueError('expected a Kora-150M artifact')
    model=Model(Config(**obj['config']))
    model.load_state_dict(obj['model'],strict=True)
    model.export_meta=obj.get('meta',{})
    model.frequency=obj.get('frequency')
    model.cache_dtype=dtype
    return model.to(device).eval()
