"""Offline synthetic production audit. No HF/Colab transport."""
import os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
os.chdir(ROOT)
sys.dont_write_bytecode=True
os.environ.update(CUDA_VISIBLE_DEVICES='',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
                  TOKENIZERS_PARALLELISM='false',TMPDIR=str(ROOT),TMP=str(ROOT),TEMP=str(ROOT))
import argparse,ast,contextlib,csv,gc,hashlib,io,json,math,random,socket,subprocess,tempfile,time,zipfile
from unittest.mock import patch
import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.attention import sdpa_kernel,SDPBackend
from torch.utils.flop_counter import FlopCounterMode
import kora_model as a
from kora_model import Config,Model,Cache,BOS,V,C
import kora_data as data
import kora_train as train
CPU=torch.device('cpu')
torch.set_num_threads(4)
torch.set_num_interop_threads(1)
torch.set_float32_matmul_precision('highest')


from collections import Counter


import kora_eval as evaluation
import kora_chat as chat
import kora_sandbox as sandbox
import run_kora_150m as driver



def presets():
    return {
        'default':Config(),
        'legacy_independent':Config(semantic='independent',optimizer='adamw',chunk_tokens=512,z_loss=0.),
        'shared_dual_muon':Config(semantic='shared',copydoc='dual',optimizer='muon'),
        'static_only':Config(semantic='none',copydoc='none',depth_route=False,mtp=False,optimizer='adamw')
    }



def digest_tensors(items):
    h=hashlib.sha256()
    for k,v in items:
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def sample(b,t,generator=None):
    seq=torch.randint(8,80,(b,t),generator=generator)
    seq[:,0]=BOS
    cycle=torch.tensor([17,31,42,17,31,42,17,33,17,31,42,17,31,42,42,17,31,42,42,42])
    seq[:,1:21]=cycle[:t-1]
    return seq


def explicit_chunk_test(model,chunk=512,z_loss=0.):
    """FP32 full-sized embedding, no vocabulary-size saved activation in the tiled graph."""
    torch.manual_seed(1227)
    model.eval()
    x=sample(1,chunk+25)
    x[:,[243,244,420]]=BOS
    y=x.roll(-1,1).clone()
    y[y==BOS]=-100
    y[:,::29]=-100
    y[:,500:509]=23451
    h,info=model.features(x)
    p=info['pointer']
    assert p is not None
    labels=y>=0
    captured=[]
    sizes=[]
    def record(t):
        if t.ndim>=2 and t.shape[-1]==model.c.vocab:
            captured.append(list(t.shape))
        return t
    real=a.F.linear
    def track(inp,w,bias=None):
        out=real(inp,w,bias)
        if w.data_ptr()==model.emb.weight.data_ptr():
            sizes.append(inp.size(0))
        return out
    with patch.object(a.F,'linear',track):
        with torch.autograd.graph.saved_tensors_hooks(record,lambda x:x):
            mix,base,z=a.likelihood(h,model.emb.weight,y,p,chunk,z_loss=z_loss)
            assert z[~labels].count_nonzero()==0
            assert not p['log_p_max'].requires_grad
            assert mix[~labels].count_nonzero()==0 and base[~labels].count_nonzero()==0
            fast=(mix[labels]+model.anchor*base[labels]+z[labels]).double().mean()
        assert sizes==[chunk,25] and not captured,(sizes,captured)
        watched={'state_h':h,'tied_embedding':model.emb.weight,**dict(model.pointer.named_parameters())}
        ga=torch.autograd.grad(fast,tuple(watched.values()),retain_graph=True)
    assert sorted(sizes)==[25,25,chunk,chunk],sizes
    raw=model.head(h).float()
    lm=raw.softmax(-1)
    alpha=p['alpha']
    cp=torch.zeros_like(lm).scatter_add_(-1,x[:,None,:].expand_as(alpha),alpha)
    peak=(raw.amax(-1)-raw.logsumexp(-1)).detach().clamp(-12.,0.)
    gate=p['pre_gate']+model.pointer.confidence*((peak+3.)/3.)
    lam=torch.where(p['enabled'],gate.sigmoid(),0.)[...,None]
    dist=(1.-lam)*lm+lam*cp
    y0=y.clamp_min(0)[...,None]
    full=-dist.gather(-1,y0).squeeze(-1).log()
    ref_base=-lm.gather(-1,y0).squeeze(-1).log()
    ref=(full[labels]+model.anchor*ref_base[labels]+z_loss*raw.logsumexp(-1)[labels].square()).double().mean()
    gg=torch.autograd.grad(ref,tuple(watched.values()))
    error={k:(g-r).abs().max().item() for k,g,r in zip(watched,ga,gg)}
    assert all(math.isfinite(z) and z<1e-6 for z in error.values()),error
    delta=abs(fast.item()-ref.item())
    mix_delta=abs(mix[labels].double().mean().item()-full[labels].double().mean().item())
    assert max(delta,mix_delta)<1e-6,(delta,mix_delta)
    hits=(p['target_mass']>0)&labels
    absent=(p['target_mass']==0)&labels&p['enabled']
    assert hits.any() and absent.any() and (~p['enabled']&labels).any()
    assert max((p['log_p_max']-peak).abs().max().item(),(dist.sum(-1)-1.).abs().max().item())<4e-6
    return dict(actual_tiles=sizes,z_loss=z_loss,chunk=chunk,retained_vocab_tensors=len(captured),tokens=x.numel(),
                vocab=model.c.vocab,copy_hits=int(hits.sum()),zero_mass=int(absent.sum()),
                loss_diff=delta,mixture_mean_diff=mix_delta,max_gradient_diff=max(error.values()),
                gradients=error,confidence_detached=True)


def graph_retention(model):
    """Instrument the complete main+MTP forward through backward on two 512-token tiles."""
    model.eval()
    x=sample(1,model.c.chunk_tokens+16,torch.Generator().manual_seed(624))
    y=x.roll(-1,1)
    y[y==BOS]=-100
    projected=[]
    saved=[]
    original=a.F.linear
    def track(activation,weight,bias=None):
        if weight.data_ptr()==model.emb.weight.data_ptr():
            projected.append(tuple(activation.shape))
        return original(activation,weight,bias)
    def record(t):
        if t.ndim>=2 and t.size(-1)==model.c.vocab:
            saved.append(tuple(t.shape))
        return t
    model.zero_grad(set_to_none=True)
    with patch.object(a.F,'linear',track):
        with torch.autograd.graph.saved_tensors_hooks(record,lambda t:t):
            loss,info=model(x,y)
        forward_tiles=len(projected)
        loss.backward()
    assert not saved,saved
    assert sorted(n for n,_ in projected)==[16]*4+[model.c.chunk_tokens]*4 and forward_tiles==4,projected
    assert model.emb.weight.grad.norm()>0 and model.mtp.fuse.weight.grad.norm()>0
    model.zero_grad(set_to_none=True)
    return dict(retained_vocab_tensors=len(saved),forward_tiles=forward_tiles,
                recomputed_tiles=len(projected)-forward_tiles,projection_shapes=projected)


def capture(m, x):
    taps = {}
    hooks = []
    def tap(key, module):
        def store(_, args, output):
            taps[key] = output
        hooks.append(module.register_forward_hook(store))
    tap('embedding', m.emb)
    if m.memory is not None:
        tap('bigram', m.memory.tables[0])
        tap('trigram', m.memory.tables[1])
    if m.bank is not None:
        it = iter(m.semantic.keys())
        def shared(mod, args, output):
            taps['semantic_'+next(it)] = output
        hooks.append(m.bank.values.register_forward_hook(shared))
    else:
        for key, s in m.semantic.items():
            tap('semantic_'+key, s.values)
    if m.pointer is not None:
        for key in (('q','k','v','q_b','k_b','v_b') if m.pointer.dual else ('q','k','v')):
            tap(key,getattr(m.pointer,key))
    if m.depth:
        tap('layer0_kv', m.layers[0].kv)
        # The bank itself is an activation with batch and time dimensions, not a stateful store.
        for number in (1,4,8,12):
            def bank_hook(_, args, layer=number):
                taps['checkpoints_'+str(layer)] = args[1]
            hooks.append(m.depth[str(number)].register_forward_pre_hook(bank_hook))
    try:
        h, info = m.features(x)
        raw = m.head(h)
        out = a.full_probs(raw, info['pointer']).log() if m.pointer is not None else raw
    finally:
        for handle in hooks:
            handle.remove()
    return out, raw, info, taps


def causal(m, length):
    assert not m.training
    x = sample(1, length)
    cut = length//2-1
    alt = x.clone()
    alt[:, cut+1:] += 77
    alt[:, cut+3] = BOS
    before = digest_tensors(m.named_buffers())
    out, raw, info, taps = capture(m, x)
    projection = (out[:, cut]*torch.randn_like(out[:, cut])).sum()
    gradients = torch.autograd.grad(projection, tuple(taps.values()))
    future = {k: g[:, cut+1:].abs().max().item() for k, g in zip(taps, gradients)}
    past = {k: g[:, :cut+1].abs().max().item() for k, g in zip(taps, gradients)}
    if m.depth:
        v0 = gradients[list(taps).index('layer0_kv')][..., m.c.kv*m.c.head:]
        future['v0'] = v0[:, cut+1:].abs().max().item()
        past['v0'] = v0[:, :cut+1].abs().max().item()
    with torch.no_grad():
        other, other_raw, detail, _ = capture(m, alt)
        for key in m.depth:
            assert torch.equal(info['depth'][key][:, :cut+1], detail['depth'][key][:, :cut+1])
        delta = (out[:, :cut+1]-other[:, :cut+1]).abs().max().item()
        raw_delta = (raw[:, :cut+1]-other_raw[:, :cut+1]).abs().max().item()
        assert (out[:, cut+1:] != other[:, cut+1:]).any()
        for key in m.semantic:
            assert torch.equal(info['semantic'][key]['slots'][:, :cut+1],
                               detail['semantic'][key]['slots'][:, :cut+1])
        if m.pointer is not None:
            for key in ('alpha','lam','log_p_max','alpha_a','alpha_b','head_weights'):
                if key in info['pointer']:
                    assert torch.equal(info['pointer'][key][:,:cut+1],detail['pointer'][key][:,:cut+1])
    assert delta == raw_delta == max(future.values()) == 0. and min(past.values()) > 0., (delta, future, past)
    assert digest_tensors(m.named_buffers()) == before
    return dict(length=length, logit_diff=delta, lm_logit_diff=raw_delta, future_grad=max(future.values()),
                future_by_tap=future, nonzero_prefix_by_tap=past)


def bos_isolation(m):
    x = sample(1, 96)
    x[0, [37, 64, 65]] = BOS
    alt = x.clone()
    alt[:, 1:37] += 400
    out, raw, info, taps = capture(m, x)
    probe = (out[:, 37:64, ::59]*torch.randn_like(out[:, 37:64, ::59])).sum()
    grads = torch.autograd.grad(probe, tuple(taps.values()))
    cross = {k: g[:, :37].abs().max().item() for k, g in zip(taps, grads)}
    if m.depth:
        v0 = grads[list(taps).index('layer0_kv')][..., m.c.kv*m.c.head:]
        cross['v0'] = v0[:, :37].abs().max().item()
        assert v0[:, 37:64].abs().max() > 0.
    assert max(cross.values()) == 0 and all(g[:, 37:64].abs().max() > 0. for g in grads)
    with torch.no_grad():
        other, raw_alt, _, _ = capture(m, alt)
        assert torch.equal(m(x, isolated=True)[0], m(x)[0]), 'packed input bypassed BOS masking'
        delta = (out[:, 37:]-other[:, 37:]).abs().max().item()
        lm = (raw[:, 37:]-raw_alt[:, 37:]).abs().max().item()
        fresh = (out[:, 37:]-m(x[:, 37:])[0]).abs().max().item()
        assert delta == lm == 0 and fresh < 1e-5, (delta, lm, fresh)
        if m.pointer is not None:
            p = info['pointer']
            assert (p['lam'][x == BOS] == 0.).all()
            assert not p['alpha'][:, 37:, :37].any()
            assert not p['alpha'][:, 65:, :65].any()
    return dict(prefix_change=delta, lm_prefix_change=lm, fresh_doc=fresh, cross_grad=max(cross.values()),
                cross_by_tap=cross)


def mtp_causality(m):
    m.eval()
    x=sample(2,72,torch.Generator().manual_seed(8999))
    x[:,[22,23,54]]=BOS
    cut=43
    h=m.features(x)[0].detach().requires_grad_()
    inputs=[]
    hook=m.emb.register_forward_hook(lambda module,args,out: inputs.append(out))
    try:
        logits=m.head(m.mtp(h,x,m))
    finally:
        hook.remove()
    g1,g2=torch.autograd.grad(logits[0,cut,::31].sum(),(h,inputs[0]))
    future=max(float(g1[:,cut:].abs().max()),float(g2[:,cut+1:].abs().max()))
    cross=max(float(g1[:,:23].abs().max()),float(g2[:,:23].abs().max()))
    assert future==cross==0. and g1[0,cut-1].abs().max()>0 and g2[0,cut].abs().max()>0
    with torch.no_grad():
        alt=x.clone()
        alt[:,cut+1:]=71
        hh=h.detach().clone()
        hh[:,cut:]+=3
        other=m.head(m.mtp(hh,alt,m))
        diff=float((logits[:,:cut+1]-other[:,:cut+1]).abs().max())
        assert diff==0 and not torch.equal(logits[:,cut+1:],other[:,cut+1:])
        alt=x.clone()
        alt[:,:23]=1
        hh=h.detach().clone()
        hh[:,:23]+=2
        bos=float((logits[:,23:]-m.head(m.mtp(hh,alt,m))[:,23:]).abs().max())
        assert bos==0
        # The previous hidden is shifted one place. x_s is known; y_s is two
        # tokens beyond the originating hidden at s-1. Do not train across BOS.
        y=x.roll(-1,1)
        y[:,-1]=-100
        y[y==BOS]=-100
        y[:,60:]=-100
        labelled=y.masked_fill(x==BOS,-100)
        labelled[:,0]=-100
        expected=F.cross_entropy(logits.reshape(-1,V),labelled.flatten(),ignore_index=-100)
        total,info=m.objective(x,y)
        mix,anchor,draft=info['loss_parts']
        assert abs(draft.item()-expected.item())<2e-6
        assert torch.equal(total,mix+m.anchor*anchor+m.c.mtp_weight*draft)
        # Full MTP head and independently advanced draft KV cache see the same sequence.
        state=a.DraftCache(m)
        earlier=F.pad(h[:1,:-1],(0,0,1,0))
        state.advance(earlier[:,:17],x[:1,:17],False)
        predicted=torch.cat([state.advance(earlier[:,i:i+1],x[:1,i:i+1],True) for i in range(17,x.size(1))],1)
        delta=float((predicted-logits[:1,17:]).abs().max())
        assert delta<1e-5,delta
    return dict(future_grad=future,cross_grad=cross,prefix_diff=diff,bos_diff=bos,
                hidden_last_allowed=cut-1,embedding_last_allowed=cut,kv_diff=delta,
                valid_labels=int((labelled!=-100).sum()),loss_error=abs(draft.item()-expected.item()))





@torch.inference_mode()
def streaming(m,long=False):
    m.eval()
    c=m.c
    length=c.context if long else 96
    gen=torch.Generator().manual_seed(627 if long else 460)
    x=sample(1,length,gen)
    x[0,[37,64,65]]=BOS
    if long:
        x[0,[498,531,911,970,971,1299,1596,1878,1931,1932,2010]]=BOS
    ref,detail=m(x)
    plans=({'prompt1920':[x[:,:-128],*x[:,-128:].split(1,1)],'chunk127':x.split(127,1)}
           if long else {'token':x.split(1,1),'chunk13':x.split(13,1)})
    errors={}
    address_replays=0
    changes=0
    peak_probability_error=0.
    alpha_error=0.
    for case,pieces in plans.items():
        cache=Cache(m)
        assert cache.kv.shape==(16,2,1,4,c.context,64)
        if m.pointer:
            assert cache.copy_kv.shape==(2,1,c.context,64*m.pointer.heads)
        maxdiff=0.
        for sub in pieces:
            start=cache.pos
            scores,part=m(sub,cache=cache)
            address_replays+=part['address_replays']
            maxdiff=max(maxdiff,(scores-ref[:,start:cache.pos]).abs().max().item())
            if m.pointer:
                p=part['pointer']
                assert not p['lam'][sub==BOS].any()
                err=(p['alpha']-detail['pointer']['alpha'][:,start:cache.pos,:cache.pos]).abs().max().item()
                alpha_error=max(alpha_error,err)
                if m.pointer.witness:
                    assert cache.last_alignment.shape==(1,1,cache.pos)
            for key in m.semantic:
                a0,b=part['semantic'][key],detail['semantic'][key]
                left,li=a0['slots'].sort(-1)
                right,ri=b['slots'][:,start:cache.pos].sort(-1)
                changes+=int((left!=right).sum())
                weight_err=(a0['probs'].gather(-1,li)-b['probs'][:,start:cache.pos].gather(-1,ri)).abs().max().item()
                peak_probability_error=max(peak_probability_error,weight_err)
            del scores,part
        assert cache.pos==length
        errors[case]=maxdiff
    if long:
        tail=sample(1,65,gen)[:,1:]
        retained=m(tail,cache=cache)[0]
        fresh=m(torch.cat([x[:,2010:],tail],1))[0][:,-64:]
        assert cache.pos==38+64
        errors['compacted']=(retained-fresh).abs().max().item()
        cache.reset()
        assert cache.pos==0 and not cache.kv.any()
        if m.pointer:
            assert not cache.copy_kv.any() and cache.last_alignment is cache.last_key is None
    result=dict(length=length,errors=errors,max_diff=max(errors.values()),alpha_error=alpha_error,
                address_replays=address_replays,changed_top4=changes,max_weight_error=peak_probability_error,
                kv_layers=c.layers,bos=int((x==BOS).sum()))
    assert changes==0 and max(errors.values())<1e-5 and max(alpha_error,peak_probability_error)<1e-5,result
    return result


def same_tensor(a1,b1,key):
    if a1 is None or b1 is None:
        assert a1 is b1,key
        return
    assert a1.shape==b1.shape and a1.dtype==b1.dtype,key
    assert torch.equal(a1.contiguous().view(torch.uint8),b1.contiguous().view(torch.uint8)), (
        key, (a1-b1).abs().max().item())


def compare_state(serial,test):
    for key in ('next','last'):
        same_tensor(getattr(serial,key),getattr(test,key),key)
    for state,keys in [('cache',('kv','copy_kv','ids','start','last_key','last_alignment',
                                 'first_key','first_start','first_alignment')),('draft',('kv','start'))]:
        ref,actual=getattr(serial,state),getattr(test,state)
        assert ref.pos==actual.pos
        for key in keys:
            same_tensor(getattr(ref,key),getattr(actual,key),state+'.'+key)
    assert not test.cache.transaction and not test.cache.serial and not serial.cache.transaction


@torch.inference_mode()
def speculation(m,brief=False):
    m.eval()
    prompts={
        'single_bos':[BOS],
        'code_identifier':[BOS,302,561,12345,17,27,73,302,561,12345,18,73,881,42,561],
        'repeated_span':[BOS,1,2,3,1,2,3,1,2,3,1,2,3],
        'multi_document':[BOS,852,63,992,503,BOS,42,15,63,BOS,BOS,7,7,45,7,7,45,7,7],
        'capacity':[BOS]+[int(v) for v in torch.randint(1,V,(C-9,),generator=torch.Generator().manual_seed(144))]}
    if brief:
        prompts={'multi_document':prompts['multi_document']}
    result={}
    snapshot=digest_tensors(m.named_buffers())
    for label,ids in prompts.items():
        x=torch.tensor([ids])
        n=min(8,C-len(ids))
        expected,raw=a.generate(m,ids,n)
        expected=torch.tensor([expected])
        # Independent public forward API. No GreedyState, no draft, no padded verifier.
        vanilla=Cache(m)
        scores,_=m(x,cache=vanilla)
        emitted=[]
        for j in range(n):
            one=scores[:,-1].argmax(-1,keepdim=True)
            emitted.append(one)
            scores,_=m(one,cache=vanilla)
        assert torch.equal(torch.cat(emitted,1),expected),(label,'ordinary model mismatch')
        del scores,vanilla
        actual,natural=a.generate(m,ids,n,True)
        actual=torch.tensor([actual])
        assert torch.equal(expected,actual),(label,'natural',expected,actual)
        # A second reference uses the same dense two-lane reductions as verification
        # but writes only the next real token. Its code path never performs rollback.
        counts={}
        for mode in ('accept','reject','alternating','natural'):
            serial=a.GreedyState(m,x,draft=True)
            test=a.GreedyState(m,x,draft=True)
            pos=0
            while pos<n:
                if n-pos==1:
                    committed=test.single(canonical=True)
                else:
                    override=None
                    if mode!='natural':
                        accept=mode=='accept' or (mode=='alternating' and test.trials%2==0)
                        override=(expected[:,pos+1:pos+2]+int(not accept))%V
                    committed=test.speculate(override)
                    if mode!='natural':
                        assert committed.size(1)==(2 if accept else 1)
                for _ in range(committed.size(1)):
                    serial.single(canonical=True)
                assert torch.equal(committed,expected[:,pos:pos+committed.size(1)])
                pos+=committed.size(1)
                compare_state(serial,test)
                assert digest_tensors(m.named_buffers())==snapshot
            assert test.cache.pos==len(ids)+n
            counts[mode]=dict(accepted=test.accepted,rejected=test.trials-test.accepted,
                              checks=test.main_calls,bitwise_state=True)
        assert counts['accept']['accepted']==n//2 and counts['reject']['rejected']==n-1
        assert counts['alternating']['accepted']>0 and counts['alternating']['rejected']>0
        result[label]=dict(prompt=len(ids),tokens=n,natural_accepted=natural['accepted'],
                           natural_trials=natural['offered'],ids_sha=hashlib.sha256(expected.numpy().tobytes()).hexdigest(),
                           cases=counts,ordinary_single_token_match=True,semantic_buffers_frozen=True)
    return result





@torch.inference_mode()
def depth_and_mask(m):
    c=m.c
    x=sample(1,65,torch.Generator().manual_seed(803))
    x[0,[27,37]]=BOS
    rel,legal=a.masks(x,None,None)
    assert rel[0,27]==rel[0,37]==0 and rel[0,38]==1
    assert not legal[0,27:, :27].any() and not legal[0,37:, :37].any()
    first=x[:,:27]
    assert a.masks(first,None,a._SINGLE)[1] is None
    assert torch.equal(a.masks(first,None,None)[1][0],torch.ones(27,27,dtype=torch.bool).tril())
    assert a.masks(x,None,True)[1] is not None
    v={}
    def catch(i):
        def hook(mod,inputs,output):
            v[i]=output[...,c.kv*c.head:].unflatten(-1,(c.kv,c.head)).transpose(1,2)
        return hook
    handles=[b.kv.register_forward_hook(catch(i)) for i,b in enumerate(m.layers)]
    try:
        cache=Cache(m)
        _,info=m(x,cache=cache)
    finally:
        for handle in handles:handle.remove()
    errors=[]
    masses=[]
    sizes=[]
    for i in range(c.layers):
        expected=v[i]
        if i and m.depth:
            confidence=m.depth[str(i)].value_logits.sigmoid().view(1,c.kv,1,1)
            expected=(1-confidence)*v[i]+confidence*v[0]
            route=info['depth'][str(i)]
            assert route.size(-1)==2+i//4
            sizes.append(route.size(-1)-1)
            masses.append(float(route[...,0].mean()))
        errors.append((expected-cache.kv[i,1,:,:,:x.size(1)]).abs().max().item())
    assert max(errors)<1e-6
    assert len(cache.kv)==c.layers and not hasattr(cache,'value0') and not hasattr(cache,'anchors')
    if m.depth:assert min(masses)>.94 and max(masses)<.99 and max(sizes)==4
    return dict(value_max_diff=max(errors),direct_path_means=masses,checkpoints=sizes,
                kv_layers=len(cache.kv),extra_slots=0,single_doc_fast_path=True,rope_reset=True)


@torch.no_grad()
def balancing(m):
    c=m.c
    assert m.semantic
    initial={k:b.clone() for k,b in m.semantic.named_buffers()}
    before=digest_tensors(m.named_buffers())
    try:
        m.train()
        g=torch.Generator().manual_seed(9198)
        shift={k:.70*torch.randn(1,1,c.d,generator=g) for k in m.semantic}
        used={k:torch.zeros(2,c.sem_heads,c.sem_side**2,dtype=torch.int32) for k in m.semantic}
        valid=torch.ones(1,512,dtype=torch.bool)
        for step in range(256):
            slots={}
            for key,r in m.semantic.items():
                z=r.pre(torch.randn(1,512,c.d,generator=g)+shift[key])
                left,right=r.scores(z,m.bank)
                l,i=left.topk(4)
                b,j=right.topk(4)
                pairs=(l[...,None]+b[:,:,None,:]).flatten(-2).topk(4).indices
                plain=i.gather(-1,pairs//4)*c.sem_side+j.gather(-1,pairs%4)
                chosen,prob=r.select(left,right)
                if step in (0,64,255):
                    joint=((left[:,:7]+r.b1[:,None])[...,None]+(right[:,:7]+r.b2[:,None])[:,:,None,:]).flatten(-2)
                    assert torch.equal(chosen[:,:7],joint.topk(4).indices)
                    raw=(left[:,:7,:,None]+right[:,:7,None,:]).flatten(-2)
                    assert torch.equal(raw.gather(-1,chosen[:,:7]).softmax(-1),prob[:,:7])
                for counts,idx in zip(used[key],(plain,chosen)):
                    flat=idx.flatten(1)
                    counts.scatter_add_(1,flat,torch.ones_like(flat,dtype=counts.dtype))
                slots[key]=chosen.transpose(0,1)[None]
            a.commit_readers(m.semantic,slots,valid,m.use_shared)
        coverage={k:(v==0).float().mean(-1).tolist() for k,v in used.items()}
        if m.use_shared:
            coverage['union']=(torch.stack(list(used.values())).sum(0)==0).float().mean(-1).tolist()
        assert all(max(v[1])<.01 and max(v[1])<min(v[0]) for v in coverage.values()),coverage
        m.eval()
        frozen=digest_tensors(m.named_buffers())
        assert frozen!=before
        a.commit_readers(m.semantic,slots,valid,m.use_shared)
        x=sample(1,48,g)
        y=m(x)[0]
        assert torch.equal(y,m(x)[0])
        x[:,24:]+=400
        assert torch.equal(y[:,:24],m(x)[0][:,:24])
        assert frozen==digest_tensors(m.named_buffers())
        return dict(queries_per_reader=256*512,dead_by_head_unbalanced_then_balanced=coverage,
                    worst_dead=max(max(pair[1]) for pair in coverage.values()),eval_frozen=True,
                    prefix_diff=0.,unbiased_credit=True)
    finally:
        for key,b in initial.items():dict(m.semantic.named_buffers())[key].copy_(b)
        m.eval()


def bf16_check(m):
    torch.manual_seed(1505)
    m.train()
    x=sample(2,65)
    x[:,31]=BOS
    y=x.roll(-1,1)
    y[y==BOS]=-100
    before=digest_tensors(m.named_buffers())
    with torch.autocast('cpu',dtype=torch.bfloat16):
        loss,info=m(x,y)
    assert loss.dtype==torch.float32 and torch.isfinite(loss)
    assert all(r['probs'].dtype==torch.float32 for r in info['semantic'].values())
    if m.pointer:
        assert info['pointer']['alpha'].dtype==torch.float32
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad.norm()) for p in m.parameters())
    assert digest_tensors(m.named_buffers())==before
    value=loss.item()
    m.zero_grad(set_to_none=True)
    if m.pointer:m.pointer.rng=None
    m.eval()
    return dict(backend='CPU BF16 autocast',loss=value,finite_gradients=True,frozen_forward_buffers=True)



def train_fixture():
    g=torch.Generator().manual_seed(2459)
    seq=torch.randint(8,1008,(1,C+1),generator=g)
    seq[:,164:334]=seq[:,10:180].clone()
    seq[:,610:850]=seq[:,10:250]
    seq[:,1310:1730]=seq[:,880:1300]
    seq[:,[0,601,866]]=data.MASK|BOS
    return seq.numpy().astype('<u2')


def optimization_groups(m):
    ordinary,special=a.partition(m)
    names={id(p):k for k,p in m.named_parameters()}
    identities=[id(p) for g in ordinary+special for p in g['params']]
    assert set(identities)==set(names) and len(identities)==len(names)
    selected={names[id(p)] for g in special for p in g['params']}
    expected={f'layers.{i}.{projection}.weight' for i in range(m.c.layers)
              for projection in ('q','kv','out','up','down')}
    assert selected==(expected if m.use_muon else set())
    for g in ordinary:
        for p in g['params']:
            name=names[id(p)]
            if name.endswith(('.k1','.k2')):wanted=(2,0.)
            elif name.startswith('memory.tables.') or name.endswith('.values.weight'):wanted=(5,0.)
            elif p.ndim<2 or name=='emb.weight':wanted=(1,0.)
            else:wanted=(1,.03)
            assert (g['mult'],g['weight_decay'])==wanted
    for g in special:
        r,s=g['shape']
        assert g['momentum']==.95 and g['weight_decay']==.03
        assert math.isclose(g['lr'],.02*math.sqrt(max(1.,r/s)))
        assert all(tuple(p.shape)==g['shape'] for p in g['params'])
    return dict(adamw_tensors=len(names)-len(selected),muon_tensors=len(selected),
                muon_parameters=sum(p.numel() for g in special for p in g['params']),
                tied_adamw=True,no_overlap=True,no_missing=True,hidden=sorted(selected))


def training(m,iterations=10):
    torch.manual_seed(1505)
    m.train()
    opt=a.optimizer(m,CPU)
    usage=a.Usage(m)
    freq=torch.zeros(m.c.vocab,dtype=torch.long)
    packed=train_fixture()
    x,y=data.decode_batch(packed,CPU)
    monitor={k:p for k,p in m.named_parameters() if not k.startswith('layers.')}
    monitor.update({f'layers.{i}.q.weight':m.layers[i].q.weight for i in (0,5,15)})
    original={k:p.detach().clone() for k,p in monitor.items() if p.numel()<200000}
    rows=[]
    probes=[]
    @torch.no_grad()
    def probe():
        m.eval()
        val=m.objective(x,y,isolated=False)[0].item()
        m.train()
        return val
    probes.append(probe())
    for i in range(1,iterations+1):
        result=train.update(m,m,opt,[packed],i*C,11605333,a.ADAM_PEAK,.15,CPU,usage,freq)
        assert not result['skipped']
        norms={k:p.grad.norm().item() if p.grad is not None else 0. for k,p in m.named_parameters()}
        assert all(math.isfinite(v) and v>0. for v in norms.values()),[n for n,v in norms.items() if not v>0.]
        assert all(torch.isfinite(p).all() for p in m.parameters())
        for route in m.depth.values():
            assert route.value_logits.grad.shape==(4,) and (route.value_logits.grad!=0.).all()
        for reader in m.semantic.values():
            owner=m.bank if m.bank else reader
            for p in (owner.k1,owner.k2,owner.values.weight,reader.log_tau):
                assert (p.grad.reshape(m.c.sem_heads,-1).norm(dim=-1)>0.).all()
        result.update(step=i,min_parameter_grad_norm=min(norms.values()),
                      grad_norms={k:norms[k] for k in monitor})
        rows.append(result)
        probes.append(probe())
        print('update',m.c.optimizer,i,'objective',round(result['loss'],6),
              'probe',round(probes[-1],6),'gradient',round(result['grad_norm'],4),flush=True)
    assert all(not torch.equal(monitor[k],v) for k,v in original.items())
    assert int(freq.sum())==iterations*int((y>=0).sum())
    assert all(math.isfinite(v) for v in probes) and probes[-1]<probes[0]
    assert rows[-1]['loss']<rows[0]['loss'] and rows[-1]['mix_nll']<rows[0]['mix_nll']
    assert max(r['grad_norm'] for r in rows)<3*rows[0]['grad_norm']
    if m.use_muon:
        assert len(opt.muon.state)==80 and all(v['step']==iterations for v in opt.muon.state.values())
    assert all(int(v['step'])==iterations for v in (opt.adamw if m.use_muon else opt).state.values())
    m.zero_grad(set_to_none=True)
    m.eval()
    return dict(optimizer=m.c.optimizer,batch=1,context=C,steps=iterations,history=rows,
                exact_targets=int(freq.sum()),probe_trace=probes,
                probe_monotonic=bool((np.diff(probes)<0).all()),probe_drop=probes[0]-probes[-1],
                nonzero_gradients_every_step=True,checked_tensors=len(norms),usage=usage.report(m))


class CountingWriter:
    """Exact streaming torch.save length without leaving a full-size local checkpoint."""
    def __init__(self):self.bytes=0
    def write(self,chunk):
        size=memoryview(chunk).nbytes
        self.bytes+=size
        return size
    def flush(self):pass


@torch.no_grad()
def profile(m,name):
    c=m.c
    row=a.budget(m)
    total=sum(p.numel() for p in m.parameters())
    assert row['total_params']==total and m.emb.weight.shape==(32768,768)
    if name=='default':
        assert (total,row['greedy_params'])==a.DEFAULT_PARAMS
        assert row['training_flops_token']==469075586 and row['main_flops_token']==395150978
    assert row['static_values']==25165824 and row['semantic_values']==(8388608 if m.semantic else 0)
    assert row['depth_delta_pct']<.05 and row['depth_params']==(11595 if m.depth else 0)
    if m.bank:
        assert m.bank.values.weight.shape==(65536,128)
    if m.pointer:
        assert len(m.depth)==15 and all(d.value_logits.numel()==4 for d in m.depth.values())
    x=sample(1,C,torch.Generator().manual_seed(261))
    y=x.roll(-1,1)
    y[:,-1]=-100
    with sdpa_kernel(SDPBackend.MATH):
        with FlopCounterMode(display=False) as fc:
            m.nll(x,y)
        inference=fc.get_total_flops()
        with FlopCounterMode(display=False) as fc:
            m.objective(x,y)
        training=fc.get_total_flops()
    assert inference==row['main_flops_token']*C and training==row['training_flops_token']*C
    def size(t):return t.numel()*t.element_size()
    for dtype in (torch.float32,torch.bfloat16):
        m.cache_dtype=dtype
        cache=Cache(m)
        assert cache.kv.shape==(16,2,1,4,2048,64)
        stored=size(cache.kv)
        assert size(cache.ids)==row['cache_id_bytes']
        if m.pointer is not None:
            stored+=size(cache.copy_kv)
        if m.mtp is not None:
            draft=a.DraftCache(m)
            stored+=size(draft.kv)
            del draft
        assert stored==row['kv_total_fp32_bytes' if dtype==torch.float32 else 'kv_total_bf16_bytes']
        del cache
    m.cache_dtype=torch.float32
    payload=train.export_object(m,dict(stage='pretrain',tokens=0,step=0,tokenizer_sha256='0'*64),
                                torch.zeros(c.vocab,dtype=torch.long))
    measured=sum(size(v) for v in payload['model'].values())+size(payload['frequency'])
    assert measured==row['export_tensor_bytes']
    sink=CountingWriter()
    torch.save(payload,sink)
    assert sink.bytes>measured
    return dict(preset=name,**row,flopcounter_main=inference,flopcounter_training=training,
                actual_export_bytes=sink.bytes,container_overhead_bytes=sink.bytes-measured)



def little(**overrides):
    values=dict(d=64,heads=4,kv=2,layers=6,ff=144,vocab=512,context=48,bi=97,tri=127,mem=8,
                sem_heads=2,sem_side=8,sem_value=8,sem_key=8,static_layers=(1,4),
                shared_layers=(1,3,5),independent_layers=(1,4),depth_stride=2,chunk_tokens=13)
    values.update(overrides)
    return Config(**values)


def fake_sources(tok,c,stage='pretrain',state=None,ledger=b'',*,boundary=None):
    keys=(dict(data.WEIGHTS,**data.ANNEAL) if boundary is not None else data.WEIGHTS) if stage=='pretrain' else data.SFT_WEIGHTS
    def reader(k,start=(0,0,0),manifest=None):
        for i in range(start[2],5000):
            if stage=='pretrain' and k!='talk':
                text=f'item {i} {k} x x name {i%9} name {i%9}\n'
                yield (0,0,i+1),dict(text=text,content=text,autogenerated=False,int_score=3 if k=='fm3' else 4)
            else:
                yield (0,0,i+1),dict(messages=[
                    dict(role='user',content=f'{k}{i}'),
                    dict(role='assistant',content=f'<think>x{i%5}</think> x{i}')])
    files={k:[dict(url=f'https://source.invalid/{k}?redacted',size=10,split='train')] for k in keys}
    return data.Mix(tok,set(),stage,c.context,state,ledger,'blend',files=files,reader=reader,boundary=boundary)


def equal_tree(x,y):
    if isinstance(x,torch.Tensor):
        return x.shape==y.shape and x.dtype==y.dtype and torch.equal(x.contiguous().flatten().view(torch.uint8),
                                                                      y.contiguous().flatten().view(torch.uint8))
    if isinstance(x,dict):
        return x.keys()==y.keys() and all(equal_tree(x[k],y[k]) for k in x)
    if isinstance(x,(list,tuple)):
        return type(x)==type(y) and len(x)==len(y) and all(equal_tree(u,v) for u,v in zip(x,y))
    return x==y


def resume_once(tok,kind,stage,boundary=None):
    torch.manual_seed(331)
    random.seed(432)
    np.random.seed(444)
    cfg=little(semantic='shared',copydoc='dual',optimizer=kind)
    model=Model(cfg)
    opt=a.optimizer(model,CPU)
    usage=a.Usage(model)
    frequency=torch.zeros(cfg.vocab,dtype=torch.long)
    meta=dict(stage=stage,target=2304 if boundary is None else 480,tokenizer_sha256=data.digest(tok.to_str().encode()))
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        path=Path(tmp)
        file=path/'latest.pt'
        def step(m,opt,stream,counters,freq,i):
            batches=[stream.next(1),stream.next(1)]
            updated=train.update(m,m,opt,batches,i*96,meta['target'],1e-4 if stage=='sft' else a.ADAM_PEAK,
                                 .15,CPU,counters,freq if stage=='pretrain' else None,stage=stage)
            assert not updated['skipped']
            return dict(metrics=updated,batches=data.digest(b''.join(b.tobytes() for b in batches)),
                        auxiliary_rng=[random.random(),float(np.random.uniform()),float(torch.rand(()))])
        with data.Buffer(fake_sources(tok,cfg,stage,boundary=boundary),rows_per=5,ahead=2) as stream:
            for i in (1,2):step(model,opt,stream,usage,frequency,i)
            train.checkpoint(file,model,opt,2,192,stream,meta,usage,frequency)
            assert stream.cursor['offset']==4*cfg.context
            expected=[step(model,opt,stream,usage,frequency,i) for i in (3,4,5,6)]
            end=stream.checkpoint()
            rng=train.capture_rng(model)
        torch.manual_seed(555)
        restored=Model(cfg)
        opt2=a.optimizer(restored,CPU)
        counters=a.Usage(restored)
        state=train.restore(file,restored,opt2,counters,meta)
        pos=state['shard_cursor']
        assert state['step']==2 and state['tokens']==192
        freq2=state['frequency']
        with data.Buffer(fake_sources(tok,cfg,stage,pos['source'],state['ledger'],boundary=boundary),pos,5,1) as other:
            actual=[step(restored,opt2,other,counters,freq2,i) for i in (3,4,5,6)]
            assert equal_tree(end,other.checkpoint())
            assert equal_tree(rng,train.capture_rng(restored))
        assert equal_tree(expected,actual), (expected,actual)
        assert equal_tree(model.state_dict(),restored.state_dict())
        assert equal_tree(opt.state_dict(),opt2.state_dict())
        assert equal_tree(usage.state_dict(),counters.state_dict())
        assert torch.equal(frequency,freq2)
        train.export(path/'model_bf16.pt',model,meta,frequency)
        (path/'tokenizer.json').write_text(tok.to_str(),encoding='utf8')
        mirror=path/'mirror'
        report=train.sync_snapshot(path,mirror,6,576,True)
        train.verify_snapshot(mirror/'latest.pt')
        assert len(report['files'])==4
        loaded=a.load_model(mirror/'model_bf16.pt')
        assert loaded.c==cfg and torch.equal(loaded.frequency,frequency)
        assert loaded.export_meta==meta
        for name,p in model.named_parameters():
            assert torch.equal(dict(loaded.named_parameters())[name],p.bfloat16().float())
        assert equal_tree(dict(model.named_buffers()),dict(loaded.named_buffers()))
        assert Config(**json.loads((path/'config.json').read_text(encoding='utf8')))==cfg
        before=train.sha_file(file)
        def fail(f):
            f.write(b'partial')
            raise OSError('simulated interrupted save')
        try:
            train.atomic_file(file,fail)
        except OSError:
            pass
        else:
            raise AssertionError('interrupted save should fail')
        assert train.sha_file(file)==before and not list(path.glob('*.partial'))
        (mirror/'latest.pt').write_bytes(b'corrupted')
        try:train.verify_snapshot(mirror/'latest.pt')
        except ValueError:pass
        else:raise AssertionError('bad mirror accepted')
    return dict(optimizer=kind,stage=stage,checkpoint_step=2,reproduced_steps=4,strict_equal=True,
                model=True,optimizer_state=True,rng=True,ema=True,cursor=True,frequency=True,
                sync_verified=True,interrupted_write_safe=True,checksum_tamper_detected=True,
                sample_hashes=[r['batches'] for r in expected])


def mini_tokenizer():
    rng=random.Random(532)
    return data.fit((''.join(rng.choices('abcdefghijklmnopqrstuvwxyz0123456789          ',k=180))
                     for _ in range(220)),512)



def sft_gradients(tok):
    torch.manual_seed(89)
    m=Model(little(copydoc='dual',semantic='shared',context=96,chunk_tokens=512)).eval()
    user='QuarkX7'
    record=data.chat_record(tok,[dict(role='system',content='Help.'),dict(role='user',content=user),
        dict(role='assistant',content='<think>abc</think>'+user)],96)
    assert record
    packed=np.array([record],dtype=np.uint16)
    x,y=data.decode_batch(packed,CPU)
    keep=y>=0
    assert y[0,-1]==data.END and not keep[0,:record.index(data.ASSISTANT|data.MASK)].any()
    assert all(int(v) in y for v in (data.THINK,data.END_THINK))
    assert torch.equal(x[0],torch.tensor([i&data.TOK_MASK for i in record[:-1]]))
    pointer_h,info=m.features(x)
    p=info['pointer']
    projections=[]
    hooks={}
    original=a.F.linear
    def track(act,w,bias=None):
        t=original(act,w,bias)
        if w.data_ptr()==m.emb.weight.data_ptr() and len(projections)<2:
            idx=len(projections)
            projections.append(t.shape)
            def save(g):
                hooks[idx]=g.detach().clone()
            t.register_hook(save)
        return t
    with patch.object(a.F,'linear',track):
        mix,base,z=a.likelihood(pointer_h,m.emb.weight,y,p,z_loss=m.c.z_loss)
        mh=m.mtp(pointer_h,x,m)
        mt=y.masked_fill(x==BOS,-100)
        mt[:,0]=-100
        draft,_,zd=a.chunked_ce(mh,m.emb.weight,mt,512,False,z_loss=m.c.z_loss)
        assert not mix[~keep].any() and not base[~keep].any() and not draft[~keep].any()
        loss=(mix+m.anchor*base+z).sum()/keep.sum()+m.c.mtp_weight*(draft+zd).sum()/(mt>=0).sum()
        p['gate_logit'].retain_grad()
        p['alpha'].retain_grad()
        loss.backward()
    assert set(hooks)=={0,1}
    assert not hooks[0][~keep.flatten()].any() and not hooks[1][mt.flatten()<0].any()
    assert all(float(g.abs().max())>0 for g in hooks.values())
    ga=p['alpha'].grad
    gg=p['gate_logit'].grad
    assert not ga[~keep].any() and not gg[~keep].any() and gg[keep].abs().max()>0
    # Locate actual user-content source positions, excluding role/control tokens.
    lo=record.index(data.USER|data.MASK)+1
    hi=record.index(data.END|data.MASK,lo)
    available=keep[0,:,None] & (y[0,:,None]==x[0,None,lo:hi])
    attention=p['alpha'][0,:,lo:hi][available]
    source_grad=ga[0,:,lo:hi][available]
    assert available.any() and attention.min()>0 and source_grad.abs().min()>0
    # No-supervision batches must not take even a decay-only optimizer step.
    before=digest_tensors(m.state_dict().items())
    m.train()
    opt=a.optimizer(m,CPU)
    usage=a.Usage(m)
    skipped=train.update(m,m,opt,[packed|data.MASK],128,256,.00003,.15,CPU,usage)
    assert skipped['skipped'] and before==digest_tensors(m.state_dict().items()) and not opt.adamw.state and not opt.muon.state
    return dict(assistant_targets=int(keep.sum()),masked_queries=int((~keep).sum()),
                masked_token_nll=float(mix[~keep].detach().abs().max()),
                prompt_logit_gradient=float(hooks[0][~keep.flatten()].abs().max()),
                prompt_draft_gradient=float(hooks[1][mt.flatten()<0].abs().max()),
                prompt_gate_gradient=float(gg[~keep].abs().max()),
                prompt_target_gradient=float(ga[~keep].abs().max()),
                user_source_matches=int(available.sum()),minimum_source_mass=float(attention.detach().min()),
                abs_source_gradient=float(source_grad.abs().max()),empty_update_skipped=True)


def accumulation(tok):
    # Compare the actual trainer's per-microbatch normalization with the same
    # batch concatenated, including unequal supervision and a fully masked row.
    cfg=little(copydoc='dual',semantic='shared',context=56,dropout=0.,pointer_dropout=0.)
    seq=[]
    for text in ('abc','a b c long a',''):
        if text:
            r=data.chat_record(tok,[dict(role='user',content='abc'),dict(role='assistant',content=text)],55)
        else:r=[data.MASK|BOS]
        seq.append(r+[data.EOS|data.MASK]*(cfg.context+1-len(r)))
    packed=np.array(seq,dtype='<u2')
    torch.manual_seed(77)
    m=Model(cfg).train()
    combined=Model(cfg).train()
    combined.load_state_dict(m.state_dict())
    results=[]
    for net,batches in ((m,[packed[0:1],packed[1:2],packed[2:3]]),(combined,[packed])):
        usage=a.Usage(net)
        opt=a.optimizer(net,CPU)
        vals=train.update(net,net,opt,batches,168,10000,3.e-5,.15,CPU,usage)
        results.append((vals,usage))
    single,whole=[r[0] for r in results]
    assert single['targets']==whole['targets'] and single['draft_targets']==whole['draft_targets']
    assert equal_tree(results[0][1].hits,results[1][1].hits)
    for key in ('mix_nll','base_nll','mtp_nll','loss'):
        assert abs(single[key]-whole[key])<3.e-6,(key,single[key],whole[key])
    for k in m.semantic:
        for name in ('b1','b2','ema1','ema2'):
            assert torch.equal(getattr(m.semantic[k],name),getattr(combined.semantic[k],name))
    return dict(masked_means=True,semantic_single_commit=True,loss_diff=abs(single['loss']-whole['loss']))



def tokenizer_checks():
    rng=random.Random(821)
    alphabet='abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ             !? /-+=_'
    tok=data.fit((''.join(rng.choices(alphabet,k=1024)) for _ in range(900)))
    assert tok.get_vocab_size()==32768
    assert [tok.token_to_id(k) for k in data.SPECIAL]==list(range(8))
    assert len(data.plain(tok,'1234567890'))==10
    source='def normalize_3(x):\n    return 17*x + 9  # café λ 雪\n'
    tokens=data.plain(tok,source)
    assert tok.decode(tokens)==source
    table=evaluation.byte_table(tok)
    assert b''.join(table[i] for i in tokens)==source.encode()
    messages=[dict(role='user',content='Find 1+2'),dict(role='assistant',content='The sum is 3.\n#### 3')]
    packed=data.chat_record(tok,messages,256,source='math')
    assert data.THINK in packed and data.END_THINK in packed and packed[-1]==data.END
    encoded=tok.decode([i for i in packed if i<data.MASK],skip_special_tokens=False)
    assert '<think>' in encoded and '</think>' in encoded
    try:data.plain(tok,'<|assistant|>secret')
    except ValueError:pass
    else:raise AssertionError('reserved control accepted')
    assert data.reasoning_text(dict(content='42'),'reason')=='42'
    return dict(vocab=tok.get_vocab_size(),special_ids={s:tok.token_to_id(s) for s in data.SPECIAL},
                digits=10,byte_roundtrip=True,thought_targets=True,control_rejected=True)


def reference_fixtures():
    passage='alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike november oscar'
    return {
        'arc_easy':[dict(question='What freezes?',choices=dict(text=['Water','Coal'],label=['A','B']),answerKey='A')],
        'arc_challenge':[dict(question='Which burns?',choices=dict(text=['Coal','Ice'],label=['1','2']),answerKey='1')],
        'hella':[dict(activity_label='Travel',ctx_a='The train',ctx_b='starts',
                      endings=['moving','smiling','kneeling','talking'],label='0')],
        'piqa':[dict(goal='Close a door',sol1='Pull it',sol2='Paint it',label=0)],
        'boolq':[dict(passage='Ice melts.',question='Can ice melt?',answer=True)],
        'lambada':[dict(text='The new moon rose over the horizon')],
        'human':[dict(prompt='def inc(x):\n',canonical_solution='    return x+1\n',entry_point='inc',
                      test='def check(candidate):\n    assert candidate(2)==3\n')],
        'mbpp':[dict(text='Return x plus one',code='def inc(x): return x+1',
                     test_list=['assert inc(2)==3'],challenge_test_list=[passage])],
        'wiki':[dict(text='= A ='),dict(text='abc 491 word '*13),dict(text='= B ='),
                dict(text='code 123 x '*14)]
    }


def data_checks(tok):
    references=data.pinned_manifest()
    assert len(references)==27 and all(ref['status']==200 for ref in references.values())
    assert data.WEIGHTS==dict(en=40,dclm=15,cosmo=10,wikipedia=3,pes=2,code=13,opc=5,fm3=12)
    assert data.ANNEAL==dict(en=25,dclm=10,cosmo=10,wikipedia=5,code=15,algorithm=5,snippet=5,fm4=15,stack=5,talk=5)
    assert data.SFT_WEIGHTS==dict(talk=40,education=15,oss=10,openmath=15,reason=10,math=10)
    assert not any('codeparrot' in x['dataset'].lower() for x in references.values())
    assert sum(data.SFT_WEIGHTS.values())==100
    fixtures=reference_fixtures()
    blocked={}
    for k in data.COUNTS:
        row=fixtures[k][0].copy()
        span=' '.join(k+str(j) for j in range(16))
        field={'human':'test','mbpp':'code','arc_easy':'question','arc_challenge':'question',
               'hella':'ctx_a','piqa':'goal','boolq':'passage','lambada':'text'}[k]
        row[field]=span
        words={g for text in data.blocked_strings(k,row) for g in data.grams(text)}
        assert words and data.contaminated('prefix '+span,words)
        assert not data.accepted_text('prefix '+span,'en',words)
        blocked[k]=len(words)
    assert not data.accepted_text('\u041f\u0440\u0438\u043c\u0435\u0440 \u0442\u0435\u043a\u0441\u0442\u0430','en',set())
    assert not data.accepted_text('def f():pass','code',set(),True)
    assert not data.accepted_text('x=['+'0x1a,'*30+']','code',set())
    assert data.accepted_text('def f(x): return x+1','code',set())
    a0={'en':[dict(url='https://example.invalid/t?temporary=1',size=5,split='train')]}
    a1={'en':[dict(url='https://example.invalid/t?temporary=2',size=5,split='train')]}
    assert data.source_signature(a0)==data.source_signature(a1)
    a1['en'][0]['size']+=1
    assert data.source_signature(a0)!=data.source_signature(a1)
    cfg=little()
    stream=fake_sources(tok,cfg)
    ids=stream.fill(80*cfg.context)
    assert ids.dtype==np.uint16 and ids[0]==data.MASK|BOS
    totals=stream.state['totals']
    for k,weight in data.WEIGHTS.items():
        assert abs(totals[k]/sum(totals.values())-weight/100)<.02
    with data.Buffer(fake_sources(tok,cfg),rows_per=3,ahead=1) as stream:
        b=stream.next(2,limit=cfg.context+7)
        assert b.shape==(2,cfg.context+1) and stream.last_take==55
        assert (b[-1,8:]>=data.MASK).all()
        assert b[0,-1]==b[1,0]
    sft=fake_sources(tok,cfg,'sft')
    packed=sft.fill(12*cfg.context)
    assert (packed[::cfg.context]==(data.MASK|BOS)).all()
    assert sft.state['thoughts']>0
    if os.name!='posix' or Path.cwd()!=Path('/content'):
        try:data.cloud_only()
        except RuntimeError:pass
        else:raise AssertionError('cloud guard')
    return dict(manifest_sources=len(references),historical_manifest_sha256=train.sha_file(data.MANIFEST),
                hf_http_calls=0,blocked_families=blocked,token_mixture=totals,strict_spill=True,
                sft_conversations_not_split=True,source_identity_checked=True)


def parquet_fixture():
    """Actual Arrow decoding via the production range reader, with an in-memory byte transport."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    records=[dict(text='row '+str(i),url='memory:row'+str(i)) for i in range(13)]
    f=io.BytesIO()
    pq.write_table(pa.Table.from_pylist(records),f,row_group_size=3)
    blob=f.getvalue()
    calls=[]
    class Reply:
        def __init__(self,start,end):
            self.status_code=206
            self.headers={'Content-Range':f'bytes {start}-{end}/{len(blob)}'}
            self.payload=blob[start:end+1]
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def iter_content(self,n):yield self.payload
    class Transport:
        def get(self,url,headers,**kwargs):
            assert url=='memory:fixture'
            start,end=map(int,headers['Range'][6:].split('-'))
            assert 0<=start<=end<len(blob)
            calls.append([start,end])
            r=Reply(start,end)
            if len(calls)==1:r.payload=r.payload[:-1]
            return r
        def close(self):pass
    inventory=[dict(url='memory:fixture',size=len(blob),split='train')]
    with patch.object(data,'cloud_only'),patch.object(data.requests,'Session',Transport), \
         patch.object(data.Ranges,'block',512),patch.object(data.time,'sleep',lambda _:None):
        full=list(data.rows('en',manifest=inventory))
        again=list(data.rows('en',manifest=inventory,start=full[6][0]))
    assert [r for _,r in full]==records and again==full[7:] and calls[0]==calls[1]
    return dict(rows=len(full),resumed_rows=len(again),retry_verified=True,transport='synthetic bytes')


def eval_checks(tok):
    torch.manual_seed(1345)
    m=Model(little(semantic='shared',copydoc='dual',context=112,chunk_tokens=11)).eval()
    m.frequency=torch.arange(m.c.vocab)
    fixtures=reference_fixtures()
    report={}
    for key in ('arc_easy','arc_challenge','hella','piqa','boolq','lambada','wiki'):
        report[key]=evaluation.evaluate(m,tok,key,fixtures[key],batch=2)
    for key in ('arc_easy','arc_challenge','hella'):
        r=report[key]
        for metric in ('acc','acc_norm'):
            assert r[metric]==r['mix'][metric]
            assert r['paired'][metric]['mix_minus_base']==r['mix'][metric]-r['base_only'][metric]
    assert report['wiki']['rare_bytes']>0 and report['wiki']['n_docs']==2
    with torch.inference_mode():
        prefix=[BOS,88,155,29,155,29]
        answer=[155,29,88,19,29,88,77]
        ll=evaluation.ll(m,[(prefix,answer)],greedy=True)[0]
        x=torch.tensor([prefix+answer[:-1]])
        y=torch.tensor(answer)
        scores,_=m(x)
        main=float(-scores[0,-len(answer):].gather(-1,y[:,None]).double().sum())
        logits=m.head(m.features(x)[0])[0,-len(answer):]
        base=float(F.cross_entropy(logits,y,reduction='none').double().sum())
        assert abs(main-ll[0])<1e-5 and abs(base-ll[1])<1e-5
        assert ll[2]==bool((scores[0,-len(answer):].argmax(-1)==y).all())
    m2=Model(little(copydoc='none',semantic='none',static_engram=False,depth_route=False,mtp=False)).eval()
    m2.frequency=m.frequency
    with torch.no_grad():m2.emb.weight.zero_()
    wiki=evaluation.wiki_score(m2,tok,fixtures['wiki'],2)
    assert abs(wiki['rare_bpb']-9*wiki['rare_tokens']/wiki['rare_bytes'])<1e-6
    assert abs(wiki['bpb']-9*wiki['tokens']/wiki['bytes'])<1e-6
    for k in ('human','mbpp'):
        # Fixed local outputs are scored through a stub. Execution is tested separately.
        ids=data.plain(tok,'def inc(x): return x+1')
        with patch.object(evaluation,'generate',return_value=(ids,{})), \
             patch.object(evaluation,'judge',return_value={'status':'pass'}) as judge:
            row=evaluation.evaluate(m,tok,k,fixtures[k])
            assert row['pass1']==1. and judge.call_count==1 and 'assert' in judge.call_args.args[1]
    bench=evaluation.benchmark(m,tok,8,prompts=['one','print(5)'],repeats_n=1)
    assert bench['all']['bit_exact'] and bench['all']['spec_tok_s']>0
    return dict(tasks=list(report),paired=True,wiki=wiki,one_pass_greedy=True,
                speed_smoke_prompts=2,spec_identical=True,code_aggregation_stubbed=True)



def chat_smoke(tok):
    torch.manual_seed(1505)
    cfg=little(context=128,copydoc='dual',semantic='shared')
    m=Model(cfg).eval()
    with tempfile.TemporaryDirectory(dir=ROOT) as home:
        home=Path(home)
        raw=tok.to_str().encode()
        t=home/'tokenizer.json'
        t.write_bytes(raw)
        file=home/'model_bf16.pt'
        meta=dict(stage='sft',tokenizer_sha256=data.digest(raw))
        freq=torch.ones(cfg.vocab,dtype=torch.long)
        train.export(file,m,meta,freq)
        counter=CountingWriter()
        torch.save(train.export_object(m,meta,freq),counter)
        assert file.stat().st_size==counter.bytes
        args=['--tokenizer',str(t),'--weights',str(file),'--device','cpu','--system','','--max-new','5']
        seen=[]
        for flags in (['--base','--prompt','A','--temperature','0'],['--prompt','Hi','--spec'],[]):
            capture=io.StringIO()
            with contextlib.redirect_stdout(capture),patch('builtins.input',side_effect=['Test','/reset','Hi','/quit']):
                chat.main([*args,*flags])
            seen.append(capture.getvalue().count('Model >'))
        assert seen==[1,1,2]
        assert chat.format_answer('<think>step</think>\n42',False)=='42'
        assert '<think>' in chat.format_answer('<think>step</think>42',True)
        assert 'step' not in chat.format_answer('<think>step',False)
        assert '\x1b' not in chat.safe_terminal('a\x1b[1m')
        assert evaluation.extract_answer('    return x+1','def inc(x):\n','human')=='def inc(x):\n    return x+1'
        bad=home/'wrong.json'
        bad.write_bytes(raw+b' ')
        try:chat.tokenizer_for(a.load_model(file),bad)
        except ValueError:pass
        else:raise AssertionError('mismatched tokenizer accepted')
        legacy=a.load_model(file,dtype=torch.bfloat16)
        assert legacy.cache_dtype==torch.bfloat16
        generate=a.generate
        greedy,_=generate(legacy,[0,42,43,42,43],6)
        spec,_=generate(legacy,[0,42,43,42,43],6,spec=True)
        assert greedy==spec
    return dict(modes=seen,verified_cli=True,reset=True,hide_think=True,tokenizer_mismatch_rejected=True,
                bf16_kv_matches=True,export_byte_counter_matches_disk=True)


def switches():
    defaults=train.resolve(train.cli([]))
    assert defaults==Config()
    configs=[dict(semantic='none',copydoc='none',depth_route=False,mtp=False,static_engram=False),
             dict(semantic='shared',copydoc='dual',witness=False,confidence_guard=False),
             dict(semantic='none',copydoc='dual',depth_route=False,witness=True),
             dict(semantic='independent',copydoc='none',static_engram=False),
             dict(semantic='shared',copydoc='single',base_anchor=0.,optimizer='muon',static_engram=False)]
    x=sample(2,35)
    y=x.roll(-1,1)
    y[y==BOS]=-100
    for flags in configs:
        model=Model(little(**flags)).eval()
        loss,info=model.objective(x,y)
        loss.backward()
        assert torch.isfinite(loss)
        assert bool(model.pointer)==(model.c.copydoc!='none')
        assert bool(model.mtp)==model.c.mtp and bool(model.depth)==model.c.depth_route
        if model.pointer:
            assert bool(model.pointer.witness)==model.c.witness
            assert ('log_p_max' in info['pointer'])==model.c.confidence_guard
    args=train.cli(['--stage','pretrain','--copydoc','dual','--semantic','shared','--no-witness',
                    '--base-anchor','.12','--optimizer','muon','--no-depth-route','--no-static-engram'])
    c=train.resolve(args)
    assert c.copydoc=='dual' and not c.witness and not c.depth_route and not c.static_engram and c.base_anchor==.12
    assert c.semantic=='shared' and c.optimizer=='muon' and args.lr==.00056
    sft=train.cli(['--init','entry.pt'])
    sft_cfg=train.resolve(sft,dict(config=train.asdict(c),format=a.FORMAT))
    assert sft_cfg==a.replace(c,mtp_weight=.10,base_anchor=.12) and sft.lr==1e-4 and sft.stage=='sft'
    assert sft.target_tokens==100000000 and sft_cfg.pointer_dropout==.10 and sft_cfg.optimizer=='muon'
    override=train.cli(['--init','fake.pt','--mtp-weight','.05','--base-anchor','.15','--optimizer','adamw'])
    restored=train.resolve(override,dict(config=train.asdict(c),format=a.FORMAT))
    assert restored==a.replace(c,base_anchor=.15,mtp_weight=.05,optimizer='adamw')
    assert train.wsd(0,1000)==0 and train.wsd(30,1000)==1 and train.wsd(850,1000)==1
    assert train.wsd(1000,1000)==.05
    return dict(combinations=len(configs),preserved_on_sft=True,wsd=[0.,1.,1.,.05])


def compile_smoke():
    """Dynamo capture on a tiny CPU fixture. No external native compiler is invoked."""
    model=Model(little(semantic='shared',copydoc='dual',pointer_dropout=0.,dropout=0.)).train()
    x=sample(2,34)
    x[:,19]=BOS
    y=x.roll(-1,1)
    y[y==BOS]=-100
    eager=model(x,y,isolated=False)[0]
    compiled=torch.compile(model,backend='eager',dynamic=False,fullgraph=False)
    loss,_=compiled(x,y,isolated=False)
    assert abs(loss.item()-eager.item())<1e-6
    loss.backward()
    assert model.mtp.fuse.weight.grad.norm()>0
    return dict(backend='torch.compile/eager',forward=True,backward=True,delta=abs(loss.item()-eager.item()))



def stage_integration(tok):
    """Exercise the actual training loop with synthetic sources and a stand-in device adapter."""
    from types import SimpleNamespace
    class CpuTorch:
        def __getattr__(self,key):return getattr(torch,key)
        @staticmethod
        def device(name):
            assert name=='cuda'
            return CPU
        cuda=SimpleNamespace(is_available=lambda:True,is_bf16_supported=lambda:True,
                             get_device_name=lambda dev:'synthetic-cpu',max_memory_allocated=lambda dev:0)
    cfg=little(semantic='shared',copydoc='dual',optimizer='muon')
    original_resolve=train.resolve
    saves=train.save_json
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp, contextlib.ExitStack() as stack:
        root=Path(tmp)
        first=root/'initial'
        second=root/'continued'
        mirror=root/'mirror'
        def local(path):
            result=Path(path).resolve()
            assert result.is_relative_to(root)
            return result
        def source(t,blocked,stage,context,state,ledger,sft,**kwargs):
            assert context==cfg.context
            return fake_sources(t,cfg,stage,state,ledger,**kwargs)
        def setup(args,saved):
            configured=original_resolve(args,saved)
            return configured if saved else cfg
        def logging(path,row):
            saves(path,row)
            if path==first/'progress.json' and row['status']=='training' and row['step']==1:
                (first/'pause.request').write_text('fixture')
        for name,value in (('torch',CpuTorch()),('cloud_only',lambda:None),('cloud_path',local),
                           ('fit',lambda texts,v:tok),('tokenizer_texts',lambda *args:()),
                           ('holdout',lambda blocked:[('en','one two three')]),('blacklist',lambda:(set(),'synthetic')),('Mix',source),('resolve',setup),
                           ('save_json',logging)):
            stack.enter_context(patch.object(train,name,value))
        stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        args=train.cli(['--stage','pretrain','--save-dir',str(first),'--micro-batch','1','--grad-accum','2',
                        '--target-tokens','377','--shard-rows','5','--sync-dir',str(mirror)])
        assert train.run(args)=='paused'
        status=json.loads((first/'progress.json').read_text(encoding='utf8'))
        assert status['tokens']==96 and status['step']==1
        check=mirror/'pretrain'/'latest.pt'
        train.verify_snapshot(check)
        second_args=train.cli(['--resume',str(check),'--save-dir',str(second),
                               '--sync-dir',str(root/'second_mirror'),'--save-every-steps','2',
                               '--plateau-snapshots','320','--val-every-tokens','100'])
        assert train.run(second_args)=='complete'
        stats=json.loads((second/'progress.json').read_text(encoding='utf8'))
        assert stats['tokens']==377 and stats['step']==5 and stats['phase']=='B'
        assert stats['val_at']>=300 and math.isfinite(stats['val_bpb'])
        snap=root/'second_mirror'/'pretrain'/'plateau_320.pt'
        train.verify_snapshot(snap)
        fixed=train.sha_file(snap)
        plateau=torch.load(snap,map_location='cpu',weights_only=True)
        assert plateau['tokens']==320 and plateau['meta']['data_boundary']==320
        assert (snap.with_name('tokenizer.json')).exists()
        resumed=train.cli(['--resume',str(snap),'--save-dir',str(root/'branch'),'--target-tokens','560',
                           '--extend','--sync-dir',str(root/'branched_mirror')])
        assert train.run(resumed)=='complete' and train.sha_file(snap)==fixed
        branch=torch.load(root/'branch'/'pretrain'/'latest.pt',map_location='cpu',weights_only=True)
        assert branch['tokens']==560 and branch['meta']['data_boundary']==476
        assert branch['meta']['warmup_tokens']==plateau['meta']['warmup_tokens']
        again=train.cli(['--resume',str(snap),'--save-dir',str(root/'restored'),
                         '--sync-dir',str(root/'restored_mirror')])
        assert train.run(again)=='complete'
        gold=torch.load(second/'pretrain'/'latest.pt',map_location='cpu',weights_only=True)
        replay=torch.load(root/'restored'/'pretrain'/'latest.pt',map_location='cpu',weights_only=True)
        assert equal_tree(gold,replay)
        fields=('mix_nll','base_nll','mtp_nll','semantic_dead','copy_lambda','tokens_sec','peak_mib')
        assert all(k in stats for k in fields)
        pre=second/'pretrain'/'model_bf16.pt'
        assert train.run(train.cli(['--stage','sft','--save-dir',str(second),'--init',str(pre),
                                    '--target-tokens','191','--micro-batch','1','--grad-accum','2',
                                    '--shard-rows','5','--sync-dir',str(root/'second_mirror')]))=='complete'
        post=second/'sft'/'model_bf16.pt'
        inp,trained=a.load_model(pre),a.load_model(post)
        assert trained.c==a.replace(cfg,base_anchor=.12,mtp_weight=.1) and torch.equal(inp.frequency,trained.frequency)
        assert not torch.equal(inp.emb.weight,trained.emb.weight)
        assert trained.export_meta['tokens']==191 and trained.export_meta['lr']==.0001
        assert trained.export_meta['tokenizer_sha256']==inp.export_meta['tokenizer_sha256']
        assert not list(root.rglob('*.partial'))
    return dict(backend='synthetic CPU adapter',paused_at=96,resumed_to=377,partial_batch=True,
                sft_to=191,plateau=320,plateau_to_final_exact=True,extended_to=560,validation_bpb=stats['val_bpb'],frequency_inherited=True,progress_fields=fields,failed_writes=0)


def sandbox_checks():
    results=sandbox.self_test()
    assert [r['status'] for r in results]==['pass','fail','timeout']
    for src in ('import os','open("no-file")','import socket','eval("3")'):
        assert not sandbox.safe_source(src)
    assert sandbox.safe_source('import math\ndef f(x): return math.sqrt(x)')
    try:sandbox.judge('print(123)','assert True',synthetic=True)
    except ValueError:pass
    else:raise AssertionError('unexpected fixture admitted')
    if not sys.platform.startswith('linux') or Path.cwd()!=Path('/content'):
        try:sandbox.judge(*sandbox.FIXTURES[0])
        except RuntimeError:pass
        else:raise AssertionError('outside sandbox arbitrary code accepted')
    banned={'open','openat','execve','socket','connect','clone','fork','kill','ptrace'}
    assert not banned.intersection(sandbox.ALLOW_SYSCALLS)
    return dict(backend=results[0]['backend'],kernel_seccomp_executed=sys.platform.startswith('linux'),
                outcomes=[r['status'] for r in results],rejected_unsafe=True,fail_closed=True)


def seccomp_contract():
    """Exercise the production filter setup with an injected OS ABI, separate from kernel tests."""
    from types import SimpleNamespace
    import ctypes
    results={}
    for mode in ('success','privilege_error','filter_error'):
        events=[]
        class Fn:
            def __init__(self,key):self.key=key
            def __call__(self,*args):
                events.append((self.key,args))
                if self.key=='seccomp_init':return 123
                if self.key=='seccomp_syscall_resolve_name':return 1
                if mode=='privilege_error' and self.key=='prctl':return -1
                if mode=='filter_error' and self.key=='seccomp_load':return -1
                return 0
        lib=SimpleNamespace(**{k:Fn(k) for k in ('prctl','seccomp_init','seccomp_syscall_resolve_name',
                                                 'seccomp_rule_add','seccomp_load')})
        names=('CORE','FSIZE','AS','CPU','NPROC','STACK','NOFILE')
        resource=SimpleNamespace(**{'RLIMIT_'+k:i for i,k in enumerate(names)},
                                 setrlimit=lambda *args:events.append(('limit',args)))
        with patch.dict(sys.modules,{'resource':resource}),patch.object(ctypes,'CDLL',lambda v:lib), \
             patch.object(os,'getuid',lambda:1000,create=True):
            try:
                sandbox.restrict_linux()
                assert mode=='success'
            except RuntimeError:
                assert mode!='success'
        if mode=='success':
            assert ('prctl',(38,1,0,0,0)) in events and ('seccomp_init',(0x80000000,)) in events
            assert events[-1][0]=='seccomp_load'
            assert len([v for k,v in events if k=='seccomp_rule_add'])==len(sandbox.ALLOW_SYSCALLS)
        results[mode]=dict(mock_abi=True,loaded=mode=='success')
    return results



def driver_scenarios():
    import pathlib
    d=driver
    assert d.OPERATIONS==frozenset(('status','upload','exec','download'))
    assert d.HEARTBEAT_SECONDS==300 and d.HEARTBEAT_RETRY==30 and d.FINAL_RETRIES==4
    assert d.idle('Status: READY\nHardware: G4') and d.idle('Status: IDLE\nHardware: A100')
    assert not d.idle('Status: BUSY\nHardware: G4') and not d.idle('Status: READY\nHardware: T4')
    for script in (Path(d.__file__).read_text(encoding='utf8'),d.SUPERVISOR,d.LAUNCH):
        tree=ast.parse(script)
        assert not any(isinstance(v,ast.Constant) and isinstance(v.value,str) and
                       v.value.strip().lower() in ('stop','delete','unassign','disconnect') for v in ast.walk(tree))
    base=['--config','fixture.json','--session','fixture']
    assert not d.options(base).execute and d.options(base).keep_forever
    assert d.options([*base,'--keep-forever']).keep_forever
    with contextlib.redirect_stdout(io.StringIO()):
        d.main(base)
    output={}
    def scenario(mode,root):
        args=d.options([*base,'--poll-sec','997' if mode=='slow_poll' else '30',
                        '--progress-sec','240','--semantic','shared','--copydoc','dual',
                        '--optimizer','muon','--no-witness','--base-anchor','.12','--compile'])
        now=0.
        tag='mock'
        remote='/content/kora150m_mock'
        if mode=='resume':args.resume=tag
        if mode=='local_timeout':args.timeout_sec=301
        count=Counter()
        probes=[]
        operations=[]
        (root/'progress.zip').write_bytes(b'previous')
        def clock():return now
        def sleep(t):
            nonlocal now
            assert 0<t<=300 and now<10000
            now+=t
        def status():
            end=7500 if mode=='two_hours' else 1200 if mode in (
                'slow_poll','stale_probe','bad_probe','retry_probe','resume') else 360
            phase='running'
            if now>=end:phase={'paused':'paused','remote_timeout':'timeout','failed':'error'}.get(mode,'complete')
            return dict(status=phase,stage='pretrain',seconds=now,tag=tag,workflow=['pretrain'],
                        source_sha=d.source_sha(),last_line='synthetic update',progress=dict(tokens_sec=123))
        def call(op,*parts,timeout):
            operations.append(op)
            assert op in d.OPERATIONS,op
            if op=='status':
                return 'Status: BUSY\nHardware: G4' if mode=='busy' else 'Status: READY\nHardware: G4'
            if op=='upload':
                if parts[1]==remote+'/cancel.request':
                    count['cancel']+=1
                    assert Path(parts[0]).read_text(encoding='utf8')==tag
                else:
                    assert parts[1]==remote+'.zip'
                    with zipfile.ZipFile(parts[0]) as z:
                        assert z.namelist()==list(d.PAYLOAD) and z.testzip() is None
                        assert not any(k.endswith(('.pt','.u16','.parquet')) for k in z.namelist())
                    count['bundles']+=1
                return ''
            if op=='exec':
                path=Path(parts[1])
                code=path.read_text(encoding='utf8')
                if path.name=='launch.py':
                    count['launch']+=1
                    assert mode!='resume' and now==0.
                    plan=ast.literal_eval(ast.parse(code).body[-1].value.args[0])
                    assert plan['source_sha']==d.source_sha() and len(plan['jobs'])==1
                    cfg=train.resolve(train.cli(plan['jobs'][0]['argv']))
                    assert cfg.semantic=='shared' and cfg.copydoc=='dual' and cfg.optimizer=='muon'
                    assert not cfg.witness and cfg.confidence_guard and cfg.base_anchor==.12
                    if mode=='lost_ack':raise TimeoutError('synthetic lost acknowledgement')
                    return 'KORA_LAUNCHED_mock'
                assert path.name=='kernel_status.py' and 'state.json' in code and 'subprocess' not in code
                assert timeout==30
                probes.append(now)
                state=status()
                if len(probes)==1:
                    if mode=='bad_probe':return 'incomplete reply'
                    if mode=='retry_probe':raise OSError('synthetic transport failure')
                    if mode=='stale_probe':state.update(tag='other',status='complete')
                local=root/'fake.json'
                local.write_text(json.dumps(state),encoding='utf8')
                def mapped(n):
                    assert n==remote+'/state.json'
                    return local
                out=io.StringIO()
                with patch.object(pathlib,'Path',mapped),contextlib.redirect_stdout(out):
                    exec(compile(code,'probe','exec'),{})
                return 'trace\n'+out.getvalue()+'end'
            assert op=='download'
            src,dest=parts
            path=Path(dest)
            if src==remote+'/state.json':
                count['states']+=1
                if mode=='disconnected':raise OSError('no state')
                if mode=='interrupt':raise KeyboardInterrupt
                path.write_text(json.dumps(status()),encoding='utf8')
                return ''
            if src==remote+'/progress.zip':
                count['progress']+=1
                if mode=='progress_error':
                    path.write_bytes(b'bad')
                    raise OSError('simulated progress failure')
            else:
                assert src==remote+'/compact.zip' and timeout==90
                count['final']+=1
                if mode=='corrupt' or (mode=='recover' and count['final']<=4):
                    path.write_bytes(b'bad')
                    return ''
            with zipfile.ZipFile(path,'w') as z:
                z.writestr('state.json',json.dumps(status()))
                z.writestr('progress.json','{}')
                z.writestr('checkpoint.json',json.dumps(dict(final=True,sync_dir='/content/mirror',bytes=100)))
            return ''
        err=None
        with contextlib.redirect_stdout(io.StringIO()):
            try:
                d.drive(args,call,root,clock,sleep,tag)
            except (RuntimeError,KeyboardInterrupt,TimeoutError,zipfile.BadZipFile) as exc:
                err=type(exc).__name__
        expected={'interrupt':'KeyboardInterrupt','busy':'RuntimeError','failed':'RuntimeError',
                  'local_timeout':'TimeoutError','remote_timeout':'TimeoutError',
                  'disconnected':'RuntimeError','corrupt':'BadZipFile'}.get(mode)
        assert err==expected,(mode,err,expected)
        assert count['launch']==count['bundles']==int(mode not in ('resume','busy'))
        assert count['cancel']==int(mode=='local_timeout')
        assert operations.count('stop')==0 and not list(root.glob('*.part.*'))
        if mode=='progress_error':
            assert (root/'progress.zip').read_bytes()==b'previous'
        if mode in ('recover','corrupt'):assert count['final']==5
        if mode=='two_hours':assert probes==list(range(300,7501,300))
        elif mode in ('bad_probe','retry_probe','stale_probe'):assert probes==[300,330,600,900,1200]
        elif mode in ('slow_poll','resume'):assert probes==[300,600,900,1200]
        elif mode not in ('busy','disconnected','interrupt'):assert probes==[300]
        assert (root/'compact.zip').exists()==(err is None)
        output[mode]=dict(outcome=err or status()['status'],heartbeats=probes,vm_stop_calls=0,
                          counts=dict(count),ops=sorted(set(operations)))
    for mode in ('two_hours','success','paused','resume','lost_ack','progress_error','bad_probe',
                 'retry_probe','stale_probe','slow_poll','local_timeout','remote_timeout','failed',
                 'corrupt','recover','disconnected','interrupt','busy'):
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:scenario(mode,Path(tmp))
    return output


def supervisor_checks():
    import pathlib,importlib.util
    d=driver
    out={}
    def case(label,home):
        tag='mock'
        root=home/'kora150m_mock'
        file=root.with_suffix('.zip')
        d.write_bundle(file)
        args=d.options(['--config','test','-s','sess','--stage','both','--semantic','shared',
                        '--copydoc','dual','--optimizer','muon','--tasks','arc_easy','speed','--spec'])
        jobs=d.job_plan(args,tag)
        assert [j['stage'] for j in jobs]==['pretrain','sft','eval']
        assert train.cli(jobs[1]['argv']).init.endswith('/pretrain/model_bf16.pt')
        opts=dict(tag=tag,source_sha=d.source_sha(),payload=list(d.PAYLOAD),archive_sha=d.digest(file),
                  jobs=jobs,tasks=args.tasks,workflow=[j['stage'] for j in jobs],
                  timeout=5 if label in ('pause','escalate') else 0,reports=sorted(d.OUT))
        code=d.LAUNCH.replace('__OPTIONS__',repr(opts)).replace('__WORKER__',repr(d.SUPERVISOR))
        events=[]
        ticks=[0.]
        def mapped(*parts):
            if parts and str(parts[0])=='/content':
                return home.joinpath(*parts[1:])
            return Path(*parts)
        class FakeChild:
            def __init__(self,cmd,**kw):
                assert cmd[0]==sys.executable
                self.pid,self.returncode=123,None
                if 'pip' in cmd:
                    self.stage='pip'
                    assert 'tokenizers' in cmd
                elif str(root/'supervisor.py') in cmd:
                    self.stage='launch'
                    assert kw['start_new_session'] and kw['close_fds']
                elif str(root/'kora_eval.py') in cmd:
                    self.stage='eval'
                    assert '--chat' in cmd and '--spec' in cmd
                else:
                    self.stage=cmd[cmd.index('--stage')+1]
                    assert '--sync-dir' in cmd and '--optimizer' in cmd
                    if label=='cancel':
                        (root/'cancel.request').write_text(tag,encoding='utf8')
                events.append(self.stage)
            def poll(self):
                if self.stage=='pip':
                    self.returncode=0
                elif self.stage=='eval':
                    (root/'artifacts'/'eval.json').write_text(json.dumps(dict(tasks=dict.fromkeys(args.tasks))))
                    self.returncode=0
                elif label=='error':
                    self.returncode=3
                elif label=='escalate':
                    pass
                elif label=='success' or (root/'artifacts'/'pause.request').exists():
                    status='complete' if label=='success' else 'paused'
                    base=root/'artifacts'
                    here=base/self.stage
                    here.mkdir(exist_ok=True)
                    for name in ('latest.pt','model_bf16.pt','config.json','tokenizer.json'):
                        (here/name).write_bytes(b'{}')
                    (base/'progress.json').write_text(json.dumps(dict(stage=self.stage,status=status)))
                    (base/'checkpoint.json').write_text(json.dumps(dict(stage=self.stage,final=True,
                                                                          sync_dir='/content/sync',bytes=2)))
                    self.returncode=0
                return self.returncode
            def terminate(self):
                assert label=='escalate'
                events.append('child_terminate')
            def kill(self):
                assert label=='escalate'
                events.append('child_kill')
                self.returncode=-9
            def wait(self,timeout):
                if self.returncode is None:raise subprocess.TimeoutExpired('test',timeout)
                return self.returncode
        def sleep(n):
            ticks[0]+=n
            assert ticks[0]<950
        with patch.object(pathlib,'Path',mapped),patch.object(subprocess,'Popen',FakeChild), \
             patch.object(importlib.util,'find_spec',lambda name:None if name=='tokenizers' else True), \
             patch.object(time,'monotonic',lambda:ticks[0]),patch.object(time,'sleep',sleep), \
             contextlib.redirect_stdout(io.StringIO()):
            exec(compile(code,'launcher','exec'),{})
            runner=root/'supervisor.py'
            try:
                exec(compile(runner.read_text(encoding='utf8'),str(runner),'exec'),{'__file__':str(runner)})
            except TimeoutError:assert label=='escalate'
            except RuntimeError:assert label=='error'
        state=json.loads((root/'state.json').read_text(encoding='utf8'))
        assert events[:3]==['launch','pip','pretrain']
        assert state['status']==dict(success='complete',error='error',escalate='timeout').get(label,'paused')
        if label=='success':assert events==['launch','pip','pretrain','sft','eval']
        if label in ('success','pause','cancel'):
            d.validate_zip(root/'compact.zip',True,args,tag)
        if label=='escalate':assert events[-2:]==['child_terminate','child_kill']
        out[label]=dict(status=state['status'],child_actions=events,vm_stop_calls=0)
    for label in ('success','pause','cancel','error','escalate'):
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:case(label,Path(tmp))
    return out




def positive_draft():
    """An overfit unit test for *unforced* accepted proposals, not a language benchmark."""
    torch.manual_seed(1505)
    m=Model(little(semantic='shared',copydoc='dual',context=96,chunk_tokens=512)).eval()
    m.requires_grad_(False)
    m.mtp.requires_grad_(True)
    frozen=digest_tensors((k,v) for k,v in m.named_parameters() if not k.startswith('mtp.'))
    patterns=[[17,18,19],[27,28],[31,33,35,37],[51,47,53,49,58]]
    def cycle(pattern,n):
        return (pattern*((n+len(pattern)-1)//len(pattern)))[:n]
    seq=torch.tensor([[BOS]+cycle(pat,48) for pat in patterns])
    x,y=seq[:,:-1],seq[:,1:].clone()
    y[:,0]=-100
    with torch.no_grad():h=m.features(x)[0]
    opt=torch.optim.AdamW(m.mtp.parameters(),lr=.004,foreach=False)
    for _ in range(48):
        opt.zero_grad(set_to_none=True)
        loss=a.chunked_loss_ce(m.mtp(h,x,m),m.emb.weight,y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.mtp.parameters(),1.,error_if_nonfinite=True)
        opt.step()
    assert frozen==digest_tensors((k,v) for k,v in m.named_parameters() if not k.startswith('mtp.'))
    prompts=[cycle(p,12+i) for i,p in enumerate(patterns)]
    prompts.extend([cycle([17,18,19,20],15),cycle([71,72],16)])
    observed=[]
    with torch.inference_mode():
        for pat in prompts:
            ids=[BOS]+pat
            expected,_=a.generate(m,ids,16)
            actual,stats=a.generate(m,ids,16,spec=True)
            assert actual==expected
            prompt=torch.tensor([ids])
            serial=a.GreedyState(m,prompt,draft=True)
            test=a.GreedyState(m,prompt,draft=True)
            pos=0
            while pos<16:
                result=test.speculate() if pos+2<=16 else test.single(canonical=True)
                for _ in range(result.size(1)):serial.single(canonical=True)
                pos+=result.size(1)
                compare_state(serial,test)
            observed.append((stats['accepted'],stats['offered']))
    hits=sum(k[0] for k in observed)
    tries=sum(k[1] for k in observed)
    assert 0<hits<tries,observed
    return dict(synthetic=True,main_path_frozen=True,overfit_steps=48,accepted=hits,offered=tries,
                natural_pairs=observed,unforced=True,bitwise_after_each_step=True)


def mirror_faults():
    """Exercise both crash windows, before latest.pt and before the index rename."""
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        work=Path(tmp)/'source'
        dest=Path(tmp)/'mirror'
        work.mkdir()
        for file in ('latest.pt','config.json','tokenizer.json'):
            (work/file).write_bytes(('initial-'+file).encode())
        train.sync_snapshot(work,dest,1,64)
        (work/'latest.pt').write_bytes(b'new synthetic training state')
        commit=Path.replace
        for name in ('.latest.pt.partial','snapshot.pending.json'):
            def fail(self,other):
                if self.name==name:
                    raise OSError('interrupted before '+name)
                return commit(self,other)
            with patch.object(Path,'replace',fail):
                try:
                    train.sync_snapshot(work,dest,2,128)
                except OSError:pass
                else:raise AssertionError('fault injection did not run')
            train.verify_snapshot(dest/'latest.pt')
            expected=b'initial-latest.pt' if name.startswith('.') else b'new synthetic training state'
            assert (dest/'latest.pt').read_bytes()==expected
        train.sync_snapshot(work,dest,2,128)
        train.verify_snapshot(dest/'latest.pt')
        assert not (dest/'snapshot.pending.json').exists()
        assert json.loads((dest/'snapshot.json').read_text())['step']==2
    return dict(before_payload=True,before_manifest=True,verified_recovery=True)


def optimizer_math():
    gen=torch.Generator().manual_seed(9981)
    result={}
    for rows,cols in ((768,768),(512,768),(768,2560),(5120,768)):
        x=torch.randn(rows,cols,generator=gen)
        r=min(rows,cols)
        record={}
        for dtype in (torch.float32,torch.bfloat16):
            with FlopCounterMode(display=False) as counter:
                u=a.polar5(x,dtype=dtype).float()
            assert counter.get_total_flops()==5*(4*r*r*max(rows,cols)+2*r**3)
            gram=u@u.T if rows<=cols else u.T@u
            error=(gram-torch.eye(r)).norm()/math.sqrt(r)
            assert torch.isfinite(u).all() and error<.2
            record[str(dtype)]=error.item()
        assert math.isclose(a.muon_multiplier(rows,cols)*a.ADAM_PEAK,
                            .02*math.sqrt(max(1.,rows/cols)))
        result[f'{rows}x{cols}']=record
    assert not a.polar5(torch.zeros(8,17)).any()
    return dict(steps=5,relative_frobenius=result,zero_preserved=True)


def guard_math():
    base=torch.tensor([12.,3.,5.],requires_grad=True,dtype=torch.float64)
    p=torch.tensor([0.,.50,.95],requires_grad=True,dtype=torch.float64)
    gate=torch.tensor([0.,3.,1.],requires_grad=True,dtype=torch.float64)
    valid=torch.ones_like(gate,dtype=torch.bool)
    combined=a.mix_nll(base,p,gate,valid)+.08*base
    gb,gp,gg=torch.autograd.grad(combined.sum(),(base,p,gate))
    left=(-base.detach()).exp()*(-gate.detach()).sigmoid()
    expected=left/(left+gate.detach().sigmoid()*p.detach())+.08
    assert (gb-expected).abs().max()<1e-12 and gp[0]==0 and gb.min()>=.08
    assert all(torch.isfinite(v).all() for v in (gp,gb,gg))
    logits=torch.tensor([0.,-2.,-20.],requires_grad=True)
    weight=torch.tensor(-.35,requires_grad=True)
    probe=dict(enabled=valid,gate_logit=torch.zeros(3),pre_gate=torch.zeros(3),guard_weight=weight)
    _,_,lam=a.apply_confidence(probe,logits)
    assert lam[0]<lam[1]<lam[2] and float(probe['log_p_max'].min())==-12.
    assert torch.autograd.grad(lam.sum(),logits,allow_unused=True)[0] is None
    return dict(anchor_derivative_error=float((gb-expected).abs().max()),detached=True,clip=[-12.,0.])


def resolution_checks():
    base=['--config','test','--session','mock']
    for extra,stage in [(['--init','/content/p/pretrain/model_bf16.pt'],'sft'),
                        (['--weights','/content/p/sft/model_bf16.pt','--tasks','speed'],'eval'),
                        (['--resume-checkpoint','/content/snapshot/sft/latest.pt'],'sft'),
                        (['--resume-checkpoint','/content/snapshot/pretrain/latest.pt'],'pretrain')]:
        args=driver.options([*base,*extra])
        plan=driver.job_plan(args,'mock')
        assert len(plan)==1 and plan[0]['stage']==stage
        if args.resume_checkpoint:
            assert '--resume' in plan[0]['argv'] and '--init' not in plan[0]['argv']
    opts=driver.options([*base,'--probe-speed','--probe-sources','--attn','flex','--probe-batches','8','16',
                         '--probe-chunks','1024','2048','--probe-compile','off','--tok-mib','128'])
    plan=driver.job_plan(opts,'mock')
    assert len(plan)==1 and plan[0]['stage']=='probe'
    parsed=train.cli(plan[0]['argv'])
    train.resolve(parsed)
    assert parsed.probe_sources and parsed.probe_speed and parsed.tokenizer_mib==128
    assert parsed.sync_dir=='/content/drive/MyDrive/Kora-150M/mock'
    assert train.probe_grid(parsed)==[(8,1024,False),(16,1024,False),(8,2048,False),(16,2048,False)]
    def candidate(c,settings,b,chunk,comp,dev):
        if b==16:raise RuntimeError('synthetic OOM')
        return dict(safe=True,tok_s=chunk)
    with patch.object(train,'time_candidate',candidate),patch.object(torch.cuda,'empty_cache'):
        rows=[]
        best=train.speed_probe(Config(),parsed,CPU,lambda name,row,results:rows.append(row) if name=='measured' else None)
        assert len(rows)==4 and best['ce_chunk']==2048 and best['micro_batch']==8
    opts=driver.options([*base,'--stage','both','--target-tokens','10000000000','--mtp-weight','.29',
                         '--ce-chunk','2048','--base-anchor','.07','--plateau-snapshots','2975000000','8500000000'])
    before,after=driver.job_plan(opts,'mock')
    x=train.cli(before['argv'])
    original=train.resolve(x)
    y=train.cli(after['argv'])
    fresh=train.resolve(y,dict(config=train.asdict(original),format=a.FORMAT))
    assert x.plateau_snapshots==[2975000000,8500000000] and y.plateau_snapshots==[]
    assert y.target_tokens==100000000 and fresh.base_anchor==.12 and fresh.mtp_weight==.10
    assert original.chunk_tokens==fresh.chunk_tokens==2048 and original.base_anchor==.07 and original.mtp_weight==.29
    return dict(weights_select_eval=True,sft_stage_inferred=True,monitor_distinct_from_training_resume=True,
                probe_grid_verified=True,oom_skipped=True,drive_default=True)



def flex_checks():
    """The deployed mask builder and FlexAttention GQA on Dynamo's offline eager backend."""
    torch.manual_seed(4493)
    x=sample(2,256)
    x[0,[1,41,42,110,240]]=BOS
    x[1,0]=12
    x[1,[126,131,200,255]]=BOS
    col=torch.arange(x.size(1))
    cuts=torch.where(x==BOS,col,0).cummax(1).values
    old=(col>=cuts[...,None])&(col<=col[:,None])
    rel,legal=a.masks(x,None,None)
    assert torch.equal(rel,col-cuts) and torch.equal(old,legal)
    model=Model(little(context=256,dropout=0.,pointer_dropout=0.)).train()
    fallback=a.configure_attention(model,'flex')
    assert fallback['attn']=='sdpa' and fallback['fallback']
    assert '.any(' not in __import__('inspect').getsource(a.masks)
    real=torch.compile
    with patch.object(torch,'compile',lambda fn,**kwargs:real(fn,backend='eager',**kwargs)):
        builder=a.flex_builder()
    packed=builder((x==BOS).cumsum(1,dtype=torch.int32))
    q,k,v=[torch.randn(2,h,256,16,requires_grad=True) for h in (4,2,2)]
    ref=a.tile_attention(q,k,v,False,legal[:,None])
    out=packed.attend(q,k,v)
    diff=(out-ref).abs().max().item()
    assert diff<1e-5
    vector=torch.randn_like(ref)*.1
    expected=torch.autograd.grad((vector*ref).sum(),(q,k,v))
    got=torch.autograd.grad((vector*out).sum(),(q,k,v))
    grad=max((aa-bb).abs().max().item() for aa,bb in zip(got,expected))
    assert grad<1e-5
    count=[]
    calls=[]
    def pack(docs):
        count.append(1)
        item=builder(docs)
        fn=item.run
        def run(*args,**kw):
            assert kw['enable_gqa'] and args[0].size(1)==2*args[1].size(1)
            calls.append(id(kw['block_mask']))
            return fn(*args,**kw)
        item.run=run
        return item
    model.pack_documents=pack
    y=x.roll(-1,1).masked_fill(x.roll(-1,1)==BOS,-100)
    loss,info=model(x,y)
    loss.backward()
    assert torch.isfinite(loss) and len(count)==1
    assert len(set(calls))==1 and len(calls)==model.c.layers+1
    assert not info['pointer']['alpha'].masked_select(~legal).any()
    assert model.mtp.fuse.weight.grad.norm()>0
    return dict(document_mask_diff=0.,flex_backend='torch.compile/eager CPU',gqa=True,
                max_diff=diff,grad_diff=grad,block_masks=len(count),shared_calls=len(calls),
                cpu_fallback=fallback['attn'],pointer_doc_isolation=True)


def schedule_checks(tok):
    torch.manual_seed(1818)
    p=train.cli([])
    c=train.resolve(p)
    assert c==Config() and c.semantic=='shared' and c.copydoc=='single' and c.optimizer=='muon'
    assert c.witness and c.static_engram and c.depth_route and c.mtp and c.confidence_guard
    assert (c.base_anchor,c.mtp_weight,c.chunk_tokens,c.z_loss)==(.08,.3,1024,.0001)
    assert (p.micro_batch,p.grad_accum,p.lr,p.tokenizer_mib,p.val_every_tokens)==(8,8,.00056,256,250000000)
    assert p.micro_batch*p.grad_accum*c.context==131072 and p.sync_dir=='/content/drive/MyDrive/Kora-150M'
    assert (p.probe_warmup,p.probe_steps,len(train.probe_grid(p)))==(20,40,16)
    assert p.probe_batches==[4,8,12,16] and p.probe_chunks==[1024,2048]
    s=lambda n:train.stage_schedule(n,10000,.15,'pretrain',.30)
    assert s(8500)==('A',.3,False) and s(8501)[0]=='B'
    assert abs(s(9250)[1]-.2)<1e-9 and s(10000)==('B',.10,True)
    assert not s(9924)[2] and s(9925)[2]
    small=little(dropout=0.,pointer_dropout=0.)
    model=Model(small).train()
    opt=a.optimizer(model,CPU)
    stats=a.Usage(model)
    x=sample(2,small.context+1).numpy().astype('<u2')
    x[:,0]|=data.MASK
    def buffers():
        return {n:t.detach().clone() for n,t in model.named_buffers() if n.endswith(('.b1','.b2','.ema1','.ema2'))}
    def step(n,stage='pretrain'):
        return train.update(model,model,opt,[x],n,10000,a.ADAM_PEAK if stage=='pretrain' else .0001,
                            .15,CPU,stats,stage=stage,anneal_anchor=.09)
    initial=buffers()
    assert len(initial)==12
    r=step(5000)
    assert any(not torch.equal(v,initial[k]) for k,v in buffers().items())
    assert r['z_loss']>0 and r['phase']=='A' and r['base_anchor']==.08
    assert math.isclose(min(r['muon_lr'].values()),.02)
    window=stats.window()
    assert all(1<=n<=64.0001 for h in window.values() for n in h['effective_slots'])
    assert all(1/64<=n<=1 for h in window.values() for n in h['top_one_pct'])
    assert not any(stats.window()['combined']['effective_slots'])
    assert step(9250)['base_anchor']==.09
    before=buffers()
    result=step(9950)
    assert result['sem_bias_frozen'] and equal_tree(before,buffers())
    sft_model=Model(a.replace(small,base_anchor=.12,mtp_weight=.1))
    sft_model.load_state_dict(model.state_dict())
    model=sft_model
    opt=a.optimizer(model,CPU)
    sft=step(3000,'sft')
    assert sft['sem_bias_frozen'] and equal_tree(before,buffers())
    assert sft['base_anchor']==.12 and sft['mtp_weight']==.1 and sft['phase']=='C'
    assert math.isclose(min(sft['muon_lr'].values()),.02*.0001/.00056)
    assert train.plateau_name(2975000000)=='plateau_2.98B.pt'
    assert train.plateau_name(8500000000)=='plateau_8.50B.pt'
    meta=dict(stage='pretrain',target=3500000000,decay=.15,warmup_tokens=105000000)
    stored=dict(format=a.FORMAT,config=train.asdict(c),meta=meta,tokens=2975000000,kind='training')
    override=train.cli(['--resume','demo','--mtp-weight','.21','--base-anchor','.11'])
    assert train.resolve(override,stored)==a.replace(c,base_anchor=.11,mtp_weight=.21)
    def extend(when,force=False):
        args=train.cli(['--resume','x','--target-tokens','10000000000','--extend']+
                       (['--force-reextend'] if force else []))
        train.resolve(args,{**stored,'tokens':when})
        return args
    ok=extend(2975000000)
    assert ok.warmup_tokens==105000000 and ok.data_boundary==8500000000
    try:extend(2975000001)
    except ValueError as e:assert 'force-reextend' in str(e)
    else:raise AssertionError('unsafe extension')
    assert extend(3500000000,True).data_boundary==2975000000
    fork=train.cli(['--resume','x','--target-tokens','3500000000','--fork-decay'])
    train.resolve(fork,{**stored,'meta':{**meta,'target':10000000000}})
    assert fork.data_boundary==2975000000
    with tempfile.TemporaryDirectory(dir=ROOT) as folder:
        tmp=Path(folder)
        (tmp/'latest.pt').write_bytes(b'checkpoint')
        frozen=train.preserve_plateau(tmp,tmp,42,2975000000)
        train.verify_snapshot(frozen)
        (tmp/'latest.pt').write_bytes(b'other')
        try:train.preserve_plateau(tmp,tmp,43,2975000000)
        except FileExistsError:pass
        else:raise AssertionError('plateau overwritten')
        assert frozen.read_bytes()==b'checkpoint'
        frozen.chmod(0o600)
        frozen.with_suffix('.json').chmod(0o600)
    return dict(positions=131072,lr=p.lr,muon=.02,mtp=[s(8500)[1],s(9250)[1],s(10000)[1]],
                bias_freeze_start=9925,ema_sft_equal=True,ema_decay_equal=True,window=window,
                sft_anchor=sft['base_anchor'],sft_mtp=sft['mtp_weight'],immutable=True,safe_extend=True,
                probe_grid=len(train.probe_grid(p)),fork=True)


def native_sources(tok):
    import gzip
    def fetch(url,params):
        assert url.startswith('https://huggingface.co/api/datasets/demo/model/tree/main/data')
        if url.endswith('?cursor=one'):
            assert params is None
            return [dict(type='file',path='data/train-001.parquet',size=101)],None
        assert params=={'recursive':'true'}
        return [dict(type='directory',path='data/x'),dict(type='file',path='data/notes.txt',size=2),
                dict(type='file',path='data/train-000.parquet',size=100),
                dict(type='file',path='data/test-000.parquet',size=100)],'?cursor=one'
    with patch.object(data,'cloud_only'):
        entries=data.tree_files('demo/model','data',get_page=fetch)
        assert [v['url'] for v in entries]==[f'https://huggingface.co/datasets/demo/model/resolve/main/data/train-00{i}.parquet' for i in range(2)]
        for payload in (dict(partial=True,parquet_files=entries),
                        dict(partial=False,parquet_files=[dict(url='a/partial-train/0.parquet')])):
            try:data.viewer_files(payload,'test','train')
            except RuntimeError as e:assert 'partial' in str(e)
            else:raise AssertionError('partial viewer accepted')
        assert data.viewer_files(dict(partial=False,parquet_files=entries),'test','train')==entries
        try:data.tree_files('demo/model','data',get_page=lambda *a:([], 'https://example.invalid/next'))
        except ValueError:pass
        else:raise AssertionError('invalid pagination')
        def files(url,params):
            return [dict(type='file',path='data/'+p,size=20) for p in
                     ('train_1M-000.parquet','train_2M-000.parquet','train-000.parquet','test-000.parquet')],None
        assert len(data.tree_files('demo/model','data','train_1M',get_page=files))==1
        seq=[dict(text='line '+str(i)) for i in range(17)]
        raw=b''.join((json.dumps(row)+'\n').encode() for row in seq)
        for name,compressed in [('algorithm',False),('stack',True)]:
            suffix='.json.gz' if compressed else '.jsonl'
            tree=data.tree_files('demo/model','data',get_page=lambda *args:([dict(type='file',path='data/0'+suffix,size=len(raw))],None))
            assert tree[0]['format']=='jsonl'
            with patch.object(data,'Ranges',lambda item:io.BytesIO(gzip.compress(raw) if compressed else raw)):
                complete=list(data.rows(name,manifest=tree))
                continued=list(data.rows(name,start=complete[6][0],manifest=tree))
                assert [row for pos,row in complete]==seq and continued==complete[7:]
    assert data.source_text('fm3',dict(text='zero',score=3.499))=='zero'
    assert data.source_text('fm3',dict(text='x',score=3.5)) is None
    assert data.source_text('fm3',dict(text='x',int_score=4)) is None
    assert data.source_text('fm3',dict(text='x'))=='x'
    assert data.source_text('en',dict(text='x',metadata={'int_score':3}),'B') is None
    assert data.source_text('en',dict(text='x',metadata={'score':4.0}),'B')=='x'
    assert data.source_text('code',dict(text='x',int_score=3),'B') is None
    assert not data.accepted_text('generated by jinja','opc',set())
    assert not data.accepted_text('generated by jinja','code',set())
    samples={
        'openmath':dict(problem='Find x.',generated_solution=r'Let x=3/4. The answer is $\boxed{\frac{3}{4}}$.'),
        'education':dict(instruction='increment',output='Use one.\n'+chr(96)*3+'python\nx+=1\n'+chr(96)*3),
        'oss':dict(instruction='increment',response='x+=1'),
        'reason':dict(problem='What is 9?',solution='Add 4 and 5.\n#### 9'),
        'math':dict(query='What is 3?',response='Add 1 and 2.\nThe final answer is 3.'),
        'talk':dict(messages=[dict(role='user',content='Hi'),dict(role='assistant',content='<think>private</think>Hi!')])}
    assert data.boxed_split(r'\boxed{3} then \boxed{\frac{1}{\sqrt{2}}}')[-1]==r'\frac{1}{\sqrt{2}}'
    assert data.boxed_split(r'bad \boxed{{1}') is None
    assert data.boxed_split(r'answer \boxed{\{x\}}')[-1]==r'\{x\}'
    for k,row in samples.items():
        assert data.validate_columns(k,row)
        msg=data.sft_messages(k,row,tok)
        payload,ids=data.record_ids(k,row,tok,set(),2048,'C')
        assert ids[0]==data.BOS|data.MASK and ids[-1]==data.END and any(i<data.MASK for i in ids)
        if k=='talk':assert data.THINK not in ids
        if k=='openmath':
            assert msg[-1]['content']==r'<think>Let x=3/4.</think>'+'\n'+r'Final answer: \frac{3}{4}'
            assert ids.index(data.END_THINK)-ids.index(data.THINK)-1<=256
    assert data.sft_messages('openmath',dict(problem='x',generated_solution='9'*401),tok)==[]
    assert data.sft_messages('reason',dict(problem='x',solution='9'*1025),tok)==[]
    value=data.sft_messages('openmath',dict(problem='x',generated_solution='8'*257+r'\boxed{42}'),tok)
    assert '<think>' not in value[-1]['content'] and value[-1]['content'].endswith('42')
    _,b=data.record_ids('talk',samples['talk'],tok,set(),2048,'B')
    assert b[0]==data.BOS|data.MASK and all(v<data.MASK for v in b[1:])
    leak=' '.join('w'+str(i) for i in range(16))
    blocked=set(data.grams(leak))
    for phase,weights in [('A',data.WEIGHTS),('B',data.ANNEAL),('C',data.SFT_WEIGHTS)]:
        for k in weights:
            if k in samples:
                row={**samples[k]}
                if k=='talk':row['messages']=[dict(role='user',content=leak),dict(role='assistant',content='ok')]
                else:row[next(iter(row))]=leak
            else:row=dict(text=leak,int_score=3 if k=='fm3' else 4)
            assert data.record_ids(k,row,tok,blocked,2048,phase) is None,(phase,k)
    def reader(k):
        for idx in range(1000):
            yield (0,0,idx),dict(text=f'{k} {idx} '+('word '+str(idx)+' ')*50,int_score=3 if k=='fm3' else 4)
    with patch.object(data,'rows',reader):
        texts=list(data.tokenizer_texts(set(),target=1<<16))
    for k,quota in data.WEIGHTS.items():
        chosen=[t for t in texts if t.startswith(k+' ')]
        assert (1<<16)*quota/100<=sum(len(t.encode()) for t in chosen)<(1<<16)*quota/100+1200
    hidden=set()
    docs=data.holdout(hidden,per_source=1,reader=reader)
    assert len(docs)==4 and all(data.contaminated(v,hidden) for k,v in docs)
    m=Model(little()).train()
    with torch.no_grad():m.emb.weight.zero_()
    m.pointer=None
    tiny=[(k,text[:72]) for k,text in docs]
    check=train.validation_bpb(m,tok,tiny)
    expected=sum(len(data.plain(tok,v)) for _,v in tiny)*9/sum(len(v.encode()) for _,v in tiny)
    assert abs(check['val_bpb']-expected)<1e-6 and m.training
    return dict(tree_pages=2,partial_rejected=True,schemas=list(samples),masked_chat=True,boxed=True,
                finemath_split=True,tokenizer_sources=list(data.WEIGHTS),gzip_resume=True,jsonl_resume=True,
                all_phases_decontaminated=True,validation_check=check)


def phase_checks(tok):
    c=little()
    n=96*c.context
    total=2*n
    source=fake_sources(tok,c,boundary=n)
    stable=source.fill(n)
    assert source.state['phase']=='A' and source.state['position']==n
    saved=source.snapshot()
    b=source.fill(n)
    assert source.state['phase']=='B' and source.state['position']==total
    assert stable[-1]==b[0]==data.MASK|BOS
    assert source.state['completed']['A']['totals']==saved['totals']
    assert source.state['completed']['A']['places']==saved['places']
    assert set(source.state['totals'])==set(data.ANNEAL)
    for k,w in data.ANNEAL.items():
        assert abs(source.state['totals'][k]/sum(source.state['totals'].values())-w/100)<.02
    assert source.state['duplicates']>0 and len(source.seen)==source.state['nseen']
    other=fake_sources(tok,c,state=saved,ledger=bytes(source.ledger[:16*saved['nseen']]),boundary=n)
    assert np.array_equal(b,other.fill(n)) and source.state==other.state
    longer=fake_sources(tok,c,state=saved,ledger=bytes(source.ledger[:16*saved['nseen']]),boundary=2*n)
    longer.fill(c.context)
    assert longer.state['phase']=='A' and not longer.state['completed']
    for offset in (n-9,n+17):
        m=fake_sources(tok,c,boundary=offset)
        ids=m.fill(2*n)
        assert ids[offset]==BOS|data.MASK
        assert m.state['phase']=='B'
    # The checkpoint sits inside a prefetched shard. Future reads straddle A/B.
    reset=resume_once(tok,'muon','pretrain',408)
    assert reset['strict_equal']
    return dict(separate_cursors=True,phase_A=saved['totals'],phase_B=source.state['totals'],
                balanced=True,dedup=source.state['duplicates'],boundary_token=n,extension_keeps_A=True,
                exact_resume=reset,unaligned_boundary=True)


def echo_checks(tok):
    ids=data.plain(tok,'abcdefghijklmnopqrstuvwxyabcdefghijklmnopqrstuvwxyz')
    limit=min(12,len(ids))
    prefix=[data.BOS,data.USER,*ids,data.END,data.ASSISTANT]
    guard=chat.EchoGuard(tok,prefix,limit)
    assert guard.scale(ids[:limit-1])==1 and guard.scale(ids[:limit])==.15
    code=data.plain(tok,chr(96)*3+'python\n')
    assert guard.scale(code+ids)==1. and guard.scale(code+ids+code+ids)==.15
    assert guard.scale(ids+[data.SYSTEM])==1.
    d=evaluation.echo_diagnostics(ids,ids)
    assert d['longest_prompt_echo']==len(ids) and d['echo_4']==1 and 0<d['distinct_2']<=1
    assert guard.factors(ids[:limit-1],torch.tensor([[ids[limit-1],data.BOS]])).tolist()[0][1]==[1.]
    p=dict(alpha=torch.ones(1,1,1),src=torch.tensor([[2]]),lam=torch.tensor([[.8]]))
    logits=torch.zeros(1,1,8)
    dist=a.full_probs(logits,p,.15)
    assert torch.allclose(dist.sum(-1),torch.ones(1,1)) and dist[0,0,2]<a.full_probs(logits,p)[0,0,2]
    m=Model(little(context=128)).eval()
    no=chat.EchoGuard(tok,prefix,1)
    one,_=a.generate(m,prefix,8,echo=no)
    two,_=a.generate(m,prefix,8,spec=True,echo=no)
    assert one==two
    return dict(code_fence_exempt=True,copy_damping=.15,prompt_only=True,greedy_spec_equal=True,**d)

def full_models():
    checks={k:{} for k in ('cost','optimizer_partition','causality','bos','kv','depth',
                           'chunked_mixture','activation_retention','mtp','speculation',
                           'balancing','bf16','training')}
    for name,c in presets().items():
        torch.manual_seed(1505)
        m=Model(c).eval()
        print('Profile',name,flush=True)
        checks['cost'][name]=profile(m,name)
        checks['optimizer_partition'][name]=optimization_groups(m)
        checks['depth'][name]=depth_and_mask(m)
        checks['causality'][name]={'initial':causal(m,96)}
        checks['bos'][name]={'initial':bos_isolation(m)}
        checks['kv'][name]={'initial':streaming(m),'full':streaming(m,True)}
        print(name,'initial KV max',max(v['max_diff'] for v in checks['kv'][name].values()),flush=True)
        if m.pointer:
            checks['chunked_mixture'][name]=explicit_chunk_test(m)
            if name=='default':
                for tile in (512,1024):
                    checks['chunked_mixture'][f'z_{tile}']=explicit_chunk_test(m,tile,.0001)
            checks['activation_retention'][name]=graph_retention(m)
            checks['balancing'][name]=balancing(m)
        if m.mtp:
            checks['mtp'][name]={'initial':mtp_causality(m)}
            checks['speculation'][name]={'initial':speculation(m)}
        checks['bf16'][name]=bf16_check(m)
        if m.mtp:
            checks['training'][name]=training(m)
            gc.collect()
            checks['causality'][name]['trained']=causal(m,96)
            checks['bos'][name]['trained']=bos_isolation(m)
            checks['kv'][name]['trained']=streaming(m)
            checks['mtp'][name]['trained']=mtp_causality(m)
            checks['speculation'][name]['trained']=speculation(m,brief=True)
        del m
        gc.collect()
        print('Passed full model',name,flush=True)
    return checks


def aggregate(checks):
    def maximum(group,key):
        return max(v[key] for levels in checks[group].values() for v in levels.values())
    all_specs=[v for stages in checks['speculation'].values() for cases in stages.values() for v in cases.values()]
    branches=[r for v in all_specs for r in v['cases'].values()]
    return dict(models=len(checks['cost']),optimizer_steps=sum(v['steps'] for v in checks['training'].values()),
                training_context=C,training_batch=1,max_prefix_diff=maximum('causality','logit_diff'),
                max_future_grad=maximum('causality','future_grad'),max_bos_diff=maximum('bos','prefix_change'),
                max_bos_grad=maximum('bos','cross_grad'),max_mtp_future_grad=maximum('mtp','future_grad'),
                max_mtp_bos_grad=maximum('mtp','cross_grad'),max_kv_diff=maximum('kv','max_diff'),
                max_draft_kv_diff=maximum('mtp','kv_diff'),
                max_depth_overhead_pct=max(v['depth_delta_pct'] for v in checks['cost'].values()),
                max_balanced_dead_head=max(v['worst_dead'] for v in checks['balancing'].values()),
                max_loss_diff=max(v['loss_diff'] for v in checks['chunked_mixture'].values()),
                max_mixture_mean_diff=max(v['mixture_mean_diff'] for v in checks['chunked_mixture'].values()),
                max_grad_diff=max(v['max_gradient_diff'] for v in checks['chunked_mixture'].values()),
                retained_vocab_tensors=sum(v['retained_vocab_tensors'] for v in checks['activation_retention'].values()),
                exact_state_comparisons=sum(v['checks'] for v in branches),
                accepted_verified=sum(v['accepted'] for v in branches),
                rejections_verified=sum(v['rejected'] for v in branches),
                natural_accepted=sum(v['natural_accepted'] for v in all_specs),
                natural_trials=sum(v['natural_trials'] for v in all_specs),
                bit_exact=all(v['bitwise_state'] for v in branches),
                toy_unforced_accepted=checks['positive_draft']['accepted'],
                toy_unforced_offered=checks['positive_draft']['offered'],
                assistant_mask_grad=checks['sft']['prompt_logit_gradient'],
                pointer_mask_grad=checks['sft']['prompt_target_gradient'],
                resume_cases=len(checks['resume']),
                resume_exact=all(v['strict_equal'] for v in checks['resume'].values()),
                sandbox=checks['sandbox']['outcomes'],kernel_seccomp_executed=checks['sandbox']['kernel_seccomp_executed'],
                driver_cases=len(checks['driver']),supervisor_cases=len(checks['supervisor']),
                doc_mask_diff=checks['flex']['document_mask_diff'],flex_max_diff=checks['flex']['max_diff'],
                flex_grad_diff=checks['flex']['grad_diff'],phase_resume_exact=checks['phases']['exact_resume']['strict_equal'],
                plateau_resume_exact=checks['stages']['plateau_to_final_exact'],
                frozen_ema=checks['schedule']['ema_sft_equal'] and checks['schedule']['ema_decay_equal'],
                heartbeat_s=driver.HEARTBEAT_SECONDS,vm_stop_calls=sum(v['vm_stop_calls'] for v in checks['driver'].values()))


def main():
    if not __debug__:raise RuntimeError('Python assertions must be enabled')
    start=time.monotonic()
    paths=(*driver.PAYLOAD,Path(__file__).name,Path(driver.__file__).name)
    fingerprints={name:driver.digest(ROOT/name) for name in paths}
    report=dict(status='RUNNING',cpu=True,device='cpu',cu=0,colab_cli_calls=0,network_calls=0,
                synthetic_only=True,python=sys.version.split()[0],torch=str(torch.__version__),numpy=np.__version__,
                seed=1505,threads=torch.get_num_threads(),sources=fingerprints)
    a_file=ROOT/'audit.json'
    train.save_json(a_file,report)
    attempts=[]
    def forbidden(*args,**kwargs):
        attempts.append(1)
        raise AssertionError('CPU audit forbids network, Colab and unapproved subprocesses')
    try:
        with contextlib.ExitStack() as guards:
            for module,key in ((socket.socket,'connect'),(socket.socket,'connect_ex'),(socket,'getaddrinfo'),
                               (socket,'create_connection'),(os,'system'),(driver,'command'),(data,'listing'),
                               (data.requests,'get'),(data.requests.sessions.Session,'request')):
                guards.enter_context(patch.object(module,key,forbidden))
            assert torch.get_default_device().type=='cpu' and os.environ['CUDA_VISIBLE_DEVICES']==''
            print('Kora-150M | CPU, offline, synthetic |',torch.__version__,flush=True)
            torch.manual_seed(1505)
            # Only fixed, local sandbox commands are allowed to start a child.
            real_popen=subprocess.Popen
            def fixed_only(command,*args,**kwargs):
                allowed=[sys.executable,'-I','-B','-S',str(Path(sandbox.__file__).resolve()),'--child']
                if list(command)!=allowed:forbidden()
                return real_popen(command,*args,**kwargs)
            with patch.object(subprocess,'Popen',fixed_only):
                sanity=sandbox_checks()
            with patch.object(subprocess,'Popen',forbidden):
                import pyarrow,tokenizers,requests
                report['packages']={v.__name__:v.__version__ for v in (pyarrow,tokenizers,requests)}
                checks=dict(sandbox=sanity,seccomp_contract=seccomp_contract(),switches=switches())
                tok=mini_tokenizer()
                checks['tokenizer']=tokenizer_checks()
                checks['data']=data_checks(tok)
                checks['parquet']=parquet_fixture()
                checks['sft']=sft_gradients(tok)
                checks['accumulation']=accumulation(tok)
                checks['resume']={stage+'_'+k:resume_once(tok,k,stage)
                                  for stage in ('pretrain','sft') for k in ('adamw','muon')}
                checks['stages']=stage_integration(tok)
                checks['eval']=eval_checks(tok)
                checks['chat']=chat_smoke(tok)
                checks['mirror_faults']=mirror_faults()
                checks['job_options']=resolution_checks()
                checks['guard_math']=guard_math()
                checks['optimizer_math']=optimizer_math()
                checks['positive_draft']=positive_draft()
                checks['driver']=driver_scenarios()
                checks['supervisor']=supervisor_checks()
                checks['compile']=compile_smoke()
                checks['flex']=flex_checks()
                checks['schedule']=schedule_checks(tok)
                checks['native_sources']=native_sources(tok)
                checks['phases']=phase_checks(tok)
                checks['echo_guard']=echo_checks(tok)
                print('Passed pipeline and driver checks.',flush=True)
                checks.update(full_models())
            assert not attempts
        assert all(driver.digest(ROOT/k)==v for k,v in fingerprints.items())
        table=list(checks['cost'].values())
        temp=ROOT/'costs.tmp'
        with temp.open('w',encoding='utf8',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
        temp.replace(ROOT/'costs.csv')
        summary=aggregate(checks)
        assert summary['optimizer_steps']==30 and summary['bit_exact'] and summary['resume_exact']
        assert summary['exact_state_comparisons']>=100 and summary['max_kv_diff']<1e-5
        report.update(status='PASS',tests=len(checks),summary=summary,checks=checks,
                      costs_sha256=driver.digest(ROOT/'costs.csv'),elapsed_s=time.monotonic()-start)
        train.save_json(a_file,report)
        driver.check_audit()
        print('PASS',len(checks),'groups',json.dumps(summary),round(report['elapsed_s'],2),'s',flush=True)
    except BaseException as exc:
        report.update(status='FAIL',failure=type(exc).__name__+': '+str(exc)[:680],elapsed_s=time.monotonic()-start)
        train.save_json(a_file,report)
        raise


if __name__=='__main__':main()
