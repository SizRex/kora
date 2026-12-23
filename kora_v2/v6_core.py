"""Port of the Kora GQA, document isolation, CopyDoc, MTP and decoding primitives."""
from __future__ import annotations

from contextvars import ContextVar
import math
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

V, C = 16384, 1024
BOS, MISSING = V, V + 1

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
    """Batch-one compact KV state. BOS resets visibility and relative RoPE position."""
    def __init__(self,m):
        self.model=m
        c=m.c
        self.pos=0
        self.state = self.entry_state = self.first_state = None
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
            self.state = self.first_state
            if self.model.pointer is not None:
                self.copy_kv[:,:,self.pos].zero_()
                self.last_key = self.first_key
                self.last_alignment = self.first_alignment
        self.transaction = False
        self.first_start = self.first_key = self.first_alignment = self.first_state = None

    def reset(self, *, keep_state=False):
        """Forget a completed document without reallocating the batch-one cache."""
        self.pos = self.start = 0
        self.state = self.entry_state = self.state if keep_state else None
        self.first_state = None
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
        self.entry_state = None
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

    # Build the mask once outside the compiled decoder. PyTorch 2.8 inspects the mask signature
    # and cannot trace inspect.signature on a nested function created in a graph.
    make=torch.compile(create_block_mask,fullgraph=True,dynamic=False)
    run=torch.compile(flex_attention,fullgraph=True,dynamic=False)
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

    def forward(self, h, rope, allowed, cache, i, value0=None, route=None, face=None):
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
        if face is not None:
            face.append((k, v))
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


class PrefixRouting:
    """Lazy, batch-one FP32 address reference. No extra persistent KV or teacher tokens."""
    def __init__(self, model, ids, cache, state=None):
        self.entry = state if cache is None else cache.entry_state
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
            # Use the same top-4 on a canonical shape. All extra positions
            # are BOS and are causally masked. Never run the LM head or pointer here.
            prefix = prefix[:,:self.model.c.context]
            padded = F.pad(prefix, (0, self.model.c.context-prefix.size(1)), value=BOS)
            _, info = self.model.features(padded, addresses_only=True, state=self.entry)
            self.addresses = {name: item['slots'][:, start:end].squeeze(0).transpose(0, 1).contiguous()
                              for name, item in info['semantic'].items()}
        ref = self.addresses[layer]
        return torch.where(close, ref, candidate)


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
    """One source alignment, confirmed diagonal Witness and a detached base-confidence gate."""
    def __init__(self, c):
        super().__init__()
        self.guard=True
        self.heads=1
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
        self.witness = Witness()
        self.confidence = nn.Parameter(torch.tensor(-.35))

    def scale(self):
        return self.log_scale.clamp(math.log(.125), math.log(4.)).exp()

    def forward(self, h, x, prev2, prev, allowed, cache):
        z = h
        q = self.qn(self.q(z).float())
        key = self.kn(self.k(z).float())
        v = self.v(z)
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
        gate = self.gate(torch.cat((h,ctx,peak[...,None]),-1)).float().squeeze(-1)+extra
        if self.training and self.dropout:
            present = present & (torch.rand(gate.shape,device=x.device)>=self.dropout)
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
