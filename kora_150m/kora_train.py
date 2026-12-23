"""WSD training, loss-aware accumulation, atomic checkpoints and compact BF16 exports."""
from __future__ import annotations

import argparse
import gc
from decimal import Decimal,ROUND_HALF_UP
from dataclasses import asdict,replace
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import time

import numpy as np
import torch
from kora_model import (Config,Model,Usage,FORMAT,BOS,architecture_flags,config_for,budget,
                           optimizer,_SINGLE,ADAM_PEAK,MODEL_NAME,DEFAULT_PARAMS,SWITCHES,configure_attention)
from kora_data import (CLOUD,Buffer,Mix,MASK,TOK_MASK,blacklist,fit,tokenizer_texts,cloud_only,
                          cloud_path,decode_batch,Tokenizer,digest,validate_tokenizer,pinned_manifest,
                          SFT_WEIGHTS,MANIFEST,holdout,probe_sources,plain)


def decay_start(target,decay):
    return int(Decimal(target)*(1-Decimal(str(decay))))


def stage_schedule(tokens,target,decay,stage,initial,final=.10,freeze=.05):
    if stage=='sft':return 'C',initial,True
    start=decay_start(target,decay)
    fraction=min(1.,max(0.,(tokens-start)/max(1,target-start)))
    weight=final if fraction>=1 else initial+(final-initial)*fraction
    return ('B' if tokens>start else 'A'),weight,(freeze>0 and fraction>=1.-freeze)


def wsd(tokens,target,warmup=.03,decay=.15):
    if target<=0 or warmup<=0 or not 0<decay<1-warmup:
        raise ValueError('invalid WSD schedule')
    p=min(1.,max(0.,tokens/target))
    if p<warmup:
        return p/warmup
    if p<=1-decay:
        return 1.
    return .05+.95*(1+math.cos(math.pi*(p-1+decay)/decay))/2


def sha_file(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def atomic_file(path,write):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name('.'+path.name+'.partial')
    try:
        with tmp.open('wb') as f:
            write(f)
            f.flush()
            os.fsync(f.fileno())
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def save_json(path,data):
    raw=json.dumps(data,ensure_ascii=False,sort_keys=True,allow_nan=False,indent=2).encode()
    atomic_file(path,lambda out:out.write(raw))


def atomic(path,data):
    atomic_file(path,lambda out:torch.save(data,out))


def capture_rng(model):
    algo,keys,index,has_gauss,gauss=np.random.get_state()
    ptr=model.pointer
    return dict(cpu=torch.get_rng_state(),python=random.getstate(),
                numpy=(algo,torch.from_numpy(keys.astype(np.int64)),index,has_gauss,gauss),
                cuda=torch.cuda.get_rng_state(model.emb.weight.device) if model.emb.weight.is_cuda else None,
                pointer=ptr.rng.get_state() if ptr is not None and ptr.rng is not None else None,
                pointer_seed=ptr.dropout_seed if ptr is not None else None)


def restore_rng(model,snapshot):
    random.setstate(snapshot['python'])
    algo,keys,i,fg,g=snapshot['numpy']
    np.random.set_state((algo,keys.cpu().numpy().astype(np.uint32),i,fg,g))
    torch.set_rng_state(snapshot['cpu'])
    dev=model.emb.weight.device
    if snapshot['cuda'] is not None:
        if dev.type!='cuda':
            raise ValueError('cannot exactly resume a CUDA job on CPU')
        torch.cuda.set_rng_state(snapshot['cuda'],dev)
    elif dev.type=='cuda':
        raise ValueError('cannot exactly resume a CPU job on CUDA')
    if model.pointer is not None:
        model.pointer.dropout_seed=snapshot['pointer_seed']
        model.pointer.rng=None
        if snapshot['pointer'] is not None:
            model.pointer.rng=torch.Generator(device=dev)
            model.pointer.rng.set_state(snapshot['pointer'])


def checkpoint(dest,model,opt,step,tokens,source,meta,usage,frequency):
    cursor,ledger=source.checkpoint()
    if cursor['source']['nseen']*16!=len(ledger):
        raise ValueError('dedup snapshot inconsistent')
    state=dict(format=FORMAT,kind='training',model=model.state_dict(),config=asdict(model.c),
               opt=opt.state_dict(),step=int(step),tokens=int(tokens),shard_cursor=cursor,
               ledger=torch.from_numpy(np.frombuffer(ledger,dtype=np.uint8).copy()),
               rng=capture_rng(model),usage=usage.state_dict(),frequency=frequency.cpu(),meta=dict(meta))
    atomic(dest,state)


def restore(filename,model,opt,usage,expected_meta=None,extend=False,force_reextend=False,fork_decay=False):
    # No mmap: a subsequent atomic save may replace the same file.
    state=torch.load(filename,map_location='cpu',weights_only=True)
    saved=state['meta']
    original=Config(**state['config'])
    transition=state['tokens']==decay_start(saved['target'],saved.get('decay',.15))
    if transition:
        original=replace(original,mtp_weight=model.c.mtp_weight,base_anchor=model.c.base_anchor)
    if state.get('format')!=FORMAT or state.get('kind')!='training' or original!=model.c:
        raise ValueError('incompatible checkpoint')
    if extend and state['tokens']>decay_start(saved['target'],saved.get('decay',.15)) and not force_reextend:
        raise ValueError('cannot extend a decaying checkpoint without --force-reextend')
    if expected_meta is not None:
        for k,v in expected_meta.items():
            if k=='plateau_snapshots':continue
            if k=='target' and ((extend and v>=saved[k]) or (fork_decay and state['tokens']==decay_start(v,saved['decay']))):
                continue
            if k=='data_boundary' and (extend or fork_decay):continue
            if k in ('mtp_decay_weight','anneal_anchor') and transition:continue
            if saved.get(k)!=v:
                raise ValueError('resume mismatch: '+k)
    model.load_state_dict(state.pop('model'),strict=True)
    opt.load_state_dict(state.pop('opt'))
    usage.load_state_dict(state.pop('usage'))
    state['ledger']=state['ledger'].numpy().tobytes()
    if len(state['ledger'])!=16*state['shard_cursor']['source']['nseen']:
        raise ValueError('inconsistent restored ledger')
    restore_rng(model,state.pop('rng'))
    return state


def export_object(model,meta,frequency):
    keys=set(dict(model.named_parameters()))
    # Keep the address controller in FP32 so its offsets do not get quantized.
    weights={k:v.detach().to(device='cpu',dtype=torch.bfloat16 if k in keys else v.dtype)
             for k,v in model.state_dict().items()}
    return dict(format=FORMAT,kind='inference',model=weights,config=asdict(model.c),meta=dict(meta),
                frequency=frequency.detach().cpu().long())


def export(dest,model,meta,frequency):
    atomic(dest,export_object(model,meta,frequency))
    save_json(Path(dest).with_name('config.json'),asdict(model.c))


def counts(batch):
    y=batch[:,1:]
    valid=(y<MASK)&(y!=BOS)
    draft=valid & ((batch[:,:-1]&TOK_MASK)!=BOS)
    draft[:,0]=False
    return int(valid.sum()),int(draft.sum())


def update(forward,model,opt,batches,step_tokens,target,peak,decay,device,usage,frequency=None,
           *,stage='pretrain',mtp_decay=.10,freeze_frac=.05,warm_tokens=None,anneal_anchor=None):
    """Weight the two masked means by their own counts across all microbatches."""
    sizes=[counts(b) for b in batches]
    main_count=sum(n for n,_ in sizes)
    draft_count=sum(n for _,n in sizes)
    opt.zero_grad(set_to_none=True)
    if not main_count:
        return dict(skipped=True,mix_nll=0.,base_nll=0.,mtp_nll=0.,loss=0.,grad_norm=0.,lr=0.,targets=0)
    factor=wsd(step_tokens,target,warmup=warm_tokens/target if warm_tokens else .03,decay=decay)
    phase,weight,frozen=stage_schedule(step_tokens,target,decay,stage,model.c.mtp_weight,mtp_decay,freeze_frac)
    anchor=anneal_anchor if phase=='B' and anneal_anchor is not None and model.c.confidence_guard else model.anchor
    for group in opt.param_groups:
        group['lr']=peak*group['mult']*factor
    stats=Usage(model)
    totals=torch.zeros(4,device=device,dtype=torch.float64)
    for batch,(real,draft) in zip(batches,sizes):
        if not real:
            continue
        x,y=decode_batch(batch,device)
        is_single=not np.any((batch[:,1:-1]&TOK_MASK)==BOS)
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=device.type=='cuda'):
            terms,info=forward(x,y,return_terms=True,isolated=_SINGLE if is_single else False)
            loss=(terms[0]+anchor*terms[1])*(real/main_count)
            if model.mtp is not None:
                loss=loss+weight*terms[2]*(draft/max(draft_count,1))
        loss.backward()
        with torch.no_grad():
            stats.add(info,y>=0)
            totals[:2].add_(terms[:2].double()*(real/main_count))
            totals[3].add_(info['z_loss'].double()*(real/main_count))
            totals[2].add_(terms[2].double()*(draft/max(draft_count,1)))
            if frequency is not None:
                ids=batch[:,1:]
                ids=ids[(ids<MASK)&(ids!=BOS)]
                frequency.add_(torch.from_numpy(np.bincount(ids,minlength=model.c.vocab)))
        del terms,loss,info
    grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    stats.commit(model,freeze=frozen)
    usage.merge(stats)
    mix,base,mtp,z=totals.tolist()
    return dict(skipped=False,mix_nll=mix-z,base_nll=base,mtp_nll=mtp,
                phase=phase,mtp_weight=weight,base_anchor=anchor,sem_bias_frozen=frozen,z_loss=z,
                loss=mix+anchor*base+weight*mtp,grad_norm=float(grad),
                targets=main_count,draft_targets=draft_count if model.mtp else 0,lr=peak*factor,
                muon_lr={str(g['shape']):g['lr'] for g in opt.param_groups if g['group']=='muon'})


def sync_snapshot(work,mirror,step,tokens,final=False):
    """Bounded verified mirror. A crash can leave a valid prior or pending index.

    Prepare metadata first, then publish latest.pt last. While that final file
    changes, readers can verify either complete file against its own digest.
    """
    work,mirror=Path(work),Path(mirror)
    if work.resolve()==mirror.resolve():
        raise ValueError('sync destination must be separate from source')
    mirror.mkdir(parents=True,exist_ok=True)
    names=['tokenizer.json','config.json']
    if final:
        names.append('model_bf16.pt')
    names.append('latest.pt')
    records={n:dict(bytes=(work/n).stat().st_size,sha256=sha_file(work/n)) for n in names}
    record=dict(format=FORMAT,step=step,tokens=tokens,files=records)
    pending=mirror/'snapshot.pending.json'
    index=mirror/'snapshot.json'
    if pending.is_file() and (mirror/'latest.pt').is_file():
        previous=json.loads(pending.read_text(encoding='utf8'))
        if previous['files']['latest.pt']['sha256']==sha_file(mirror/'latest.pt'):
            pending.replace(index)
    save_json(pending,record)
    for name in names:
        src=work/name
        expected=records[name]['sha256']
        dest=mirror/name
        def write(out):
            with src.open('rb') as reader:
                shutil.copyfileobj(reader,out,8*1024**2)
            out.flush()
            if sha_file(Path(out.name))!=expected:
                raise OSError('checkpoint copy checksum mismatch')
        if not dest.exists() or name in ('latest.pt','model_bf16.pt') or sha_file(dest)!=expected:
            atomic_file(dest,write)
    pending.replace(index)
    return record


def plateau_name(tokens):
    billions=(Decimal(tokens)/Decimal(10**9)).quantize(Decimal('.01'),rounding=ROUND_HALF_UP)
    return f'plateau_{billions:.2f}B.pt' if tokens>=10000000 else f'plateau_{tokens}.pt'


def preserve_plateau(work,mirror,step,tokens):
    """Publish once. Exclusive create is authoritative on Drive, where chmod can be emulated."""
    source=Path(work)/'latest.pt'
    dest=Path(mirror)/plateau_name(tokens)
    meta=dest.with_suffix('.json')
    if meta.exists():raise FileExistsError(str(meta))
    size=source.stat().st_size
    sha=sha_file(source)
    with dest.open('xb') as out:
        with source.open('rb') as inp:shutil.copyfileobj(inp,out,8*1024**2)
        out.flush()
    if dest.stat().st_size!=size or sha_file(dest)!=sha:raise OSError('plateau copy mismatch')
    record=dict(format=FORMAT,step=step,tokens=tokens,files={dest.name:dict(bytes=size,sha256=sha)})
    with meta.open('x',encoding='utf8') as fp:json.dump(record,fp)
    for path in (dest,meta):
        try:path.chmod(0o444)
        except OSError:pass
    return dest


def verify_snapshot(path):
    path=Path(path)
    indexes=[f for f in (path.with_name('snapshot.json'),path.with_name('snapshot.pending.json')) if f.is_file()]
    if path.name.startswith('plateau_'):
        indexes=[path.with_suffix('.json')]
        if not indexes[0].is_file():raise ValueError('missing plateau checksum')
    if not indexes:
        return  # directly saved training artifact
    digest=None
    for f in indexes:
        doc=json.loads(f.read_text(encoding='utf8'))
        rec=doc.get('files',{}).get(path.name)
        if doc.get('format')!=FORMAT or not rec or rec['bytes']!=path.stat().st_size:
            continue
        digest=digest or sha_file(path)
        if digest==rec['sha256']:
            return
    raise ValueError('snapshot checksum mismatch')


def cli(argv=None):
    parser=argparse.ArgumentParser(description='Kora-150M cloud training')
    architecture_flags(parser)
    parser.add_argument('--stage',choices=('pretrain','sft'))
    parser.add_argument('--save-dir',default='/content/kora150m')
    parser.add_argument('--sync-dir',default='/content/drive/MyDrive/Kora-150M',help='checkpoint mirror')
    parser.add_argument('--attn',choices=('flex','sdpa','auto'))
    parser.add_argument('--probe-speed',action='store_true')
    parser.add_argument('--probe-sources',action='store_true')
    parser.add_argument('--probe-warmup',type=int,default=20)
    parser.add_argument('--probe-steps',type=int,default=40)
    parser.add_argument('--probe-chunks',nargs='+',type=int,choices=(512,1024,2048),default=[1024,2048])
    parser.add_argument('--probe-batches',nargs='+',type=int,default=[4,8,12,16])
    parser.add_argument('--probe-compile',choices=('both','on','off'),default='both')
    parser.add_argument('--plateau-snapshots',type=int,nargs='+')
    parser.add_argument('--val-every-tokens',type=int,default=250000000)
    parser.add_argument('--mtp-decay-weight',type=float)
    parser.add_argument('--freeze-sem-bias-frac',type=float)
    parser.add_argument('--anneal-base-anchor',type=float)
    parser.add_argument('--warmup-tokens',type=int)
    parser.add_argument('--sft-target-tokens',type=int)
    parser.add_argument('--force-reextend',action='store_true')
    parser.add_argument('--fork-decay',action='store_true')
    parser.add_argument('--resume',help='path to an optimizer checkpoint')
    parser.add_argument('--extend',action='store_true',help='intentionally remap WSD to a longer horizon')
    parser.add_argument('--init',help='pretraining export for a new SFT run')
    parser.add_argument('--tokenizer',help='exact tokenizer, defaults to the one beside --init/--resume')
    parser.add_argument('--target-tokens',type=int)
    parser.add_argument('--lr',type=float)
    parser.add_argument('--decay-frac',type=float)
    parser.add_argument('--seed',type=int)
    parser.add_argument('--micro-batch',type=int)
    parser.add_argument('--grad-accum',type=int)
    parser.add_argument('--shard-rows',type=int)
    parser.add_argument('--ahead',type=int,default=2)
    parser.add_argument('--tok-mib','--tokenizer-mib',dest='tokenizer_mib',type=int,default=256)
    parser.add_argument('--sft-config',choices=(*SFT_WEIGHTS,'blend'))
    parser.add_argument('--limit-s',type=int,default=0)
    parser.add_argument('--checkpoint-seconds',type=int,default=900)
    parser.add_argument('--save-every-steps',type=int,default=0)
    parser.add_argument('--compile',action=argparse.BooleanOptionalAction,default=None)
    args=parser.parse_args(argv)
    if args.force_reextend:args.extend=True
    if args.fork_decay and (not args.resume or args.extend or not args.target_tokens):
        parser.error('--fork-decay requires a plateau checkpoint and its new --target-tokens')
    if (args.probe_sources or args.probe_speed) and (args.resume or args.init or args.stage=='sft'):
        parser.error('probes use fresh models and do not resume training')
    if args.init and args.resume:
        parser.error('choose either --init or --resume')
    if args.init and args.stage=='pretrain':
        parser.error('--init starts a new SFT stage')
    if args.stage=='sft' and not (args.init or args.resume):
        parser.error('SFT requires --init or --resume')
    if args.extend and not args.resume:
        parser.error('--extend needs --resume')
    return args


def resolve(args,saved=None):
    prev=saved['meta'] if args.resume else {}
    stage=args.stage or prev.get('stage') or ('sft' if args.init else 'pretrain')
    args.stage=stage
    if stage=='sft' and args.sft_target_tokens is not None:args.target_tokens=args.sft_target_tokens
    default=dict(target_tokens=('target',3500000000 if stage=='pretrain' else 100000000),
                 lr=('lr',ADAM_PEAK if stage=='pretrain' else .0001), seed=('seed',1505),
                 micro_batch=('micro',8),grad_accum=('accum',8),decay_frac=('decay',.15),
                 sft_config=('sft','blend'),compile=('compile',False),attn=('attn','auto'),
                 mtp_decay_weight=('mtp_decay_weight',.10),freeze_sem_bias_frac=('freeze_frac',.05),
                 anneal_base_anchor=('anneal_anchor',None),warmup_tokens=('warmup_tokens',None))
    for k,(old,value) in default.items():
        if getattr(args,k) is None:
            setattr(args,k,prev.get(old,value))
    if args.shard_rows is None:
        args.shard_rows=prev.get('shard_rows',max(1,256//args.micro_batch)*args.micro_batch) if args.micro_batch>0 else 0
    if (min(args.target_tokens,args.micro_batch,args.grad_accum,args.shard_rows,args.ahead,
            args.checkpoint_seconds,args.tokenizer_mib)<1 or args.limit_s<0 or args.save_every_steps<0
            or args.shard_rows%args.micro_batch or not 0<args.lr<1 or not 0<=args.seed<2**63):
        raise ValueError('invalid sizes, seed, shard stride or learning rate')
    if not 0<=args.mtp_decay_weight<=1 or not 0<=args.freeze_sem_bias_frac<=1:
        raise ValueError('invalid decay parameters')
    if args.anneal_base_anchor is not None and not 0<=args.anneal_base_anchor<=1:
        raise ValueError('invalid anchor')
    if min(args.probe_steps,*args.probe_batches)<1 or min(args.probe_warmup,args.val_every_tokens)<0:
        raise ValueError('invalid intervals')
    if args.warmup_tokens is None:
        args.warmup_tokens=min(105000000,max(1,round(.03*args.target_tokens)))
    wsd(1,args.target_tokens,warmup=args.warmup_tokens/args.target_tokens,decay=args.decay_frac)
    boundary=decay_start(args.target_tokens,args.decay_frac)
    args.data_boundary=boundary
    if args.resume:
        old=decay_start(prev['target'],prev['decay'])
        spent=saved['tokens']
        if args.extend and spent>old and not args.force_reextend:
            raise ValueError('decay has started, use a plateau or explicitly --force-reextend')
        if args.fork_decay and (spent!=boundary or spent>old):
            raise ValueError('--fork-decay needs the exact pre-decay token count')
        if (args.force_reextend and spent>old) or not (args.extend or args.fork_decay):
            args.data_boundary=prev.get('data_boundary',old)
    if args.plateau_snapshots is None:
        args.plateau_snapshots=[n for n in (2975000000,8500000000) if n<=boundary] if stage=='pretrain' else []
        if args.resume and not args.force_reextend:
            args.plateau_snapshots=sorted(set(args.plateau_snapshots) |
                                    {n for n in prev.get('plateau_snapshots',[]) if n<=boundary})
    if any(n<1 or n>boundary or stage!='pretrain' for n in args.plateau_snapshots):
        raise ValueError('plateau snapshots must be positive and no later than the decay boundary')
    if len(set(map(plateau_name,args.plateau_snapshots)))!=len(args.plateau_snapshots):
        raise ValueError('plateau snapshot filename collision')
    if args.init:
        if args.base_anchor is None:args.base_anchor=.12
        if args.mtp_weight is None:args.mtp_weight=.10
        if args.optimizer is None:args.optimizer='muon'
    if saved is not None and saved.get('format')!=FORMAT:
        raise ValueError('Kora checkpoint required')
    if args.resume and saved.get('kind')!='training':
        raise ValueError('resume requires optimizer and cursor state')
    return config_for(args,saved['config'] if saved is not None else None,allow_optimizer_change=bool(args.init),
                      allow_anneal_change=bool(args.resume and saved['tokens']==decay_start(prev['target'],prev['decay'])))


def check_model(model):
    spec=budget(model)
    actual=sum(p.numel() for p in model.parameters())
    greedy=actual-(sum(p.numel() for p in model.mtp.parameters()) if model.mtp else 0)
    flags={name:getattr(model.c,name) for name in SWITCHES}
    defaults=Config()
    relevant=tuple(k for k in SWITCHES if k not in ('chunk_tokens','z_loss','base_anchor','mtp_weight','optimizer'))
    canonical=all(getattr(model.c,k)==getattr(defaults,k) for k in relevant)
    if (actual,greedy)!=(spec['total_params'],spec['greedy_params']):raise RuntimeError('parameter accounting')
    if canonical and (model.c.layers,model.c.d,model.c.vocab)==(16,768,32768) and (actual,greedy)!=DEFAULT_PARAMS:
        raise RuntimeError('Kora-150M architecture mismatch')
    return dict(model=MODEL_NAME,flags=flags,parameters=actual,without_mtp=greedy,canonical=canonical)


@torch.inference_mode()
def validation_bpb(model,tok,docs):
    before=model.training
    model.eval()
    device=model.emb.weight.device
    by_source={}
    try:
        for k,text in docs:
            ids=plain(tok,text)
            nll=0.
            for i in range(0,len(ids),model.c.context):
                y=torch.tensor(ids[i:i+model.c.context],device=device,dtype=torch.long)[None]
                x=torch.empty_like(y)
                x[:,0]=BOS
                x[:,1:]=y[:,:-1]
                with torch.autocast('cuda',dtype=torch.bfloat16,enabled=device.type=='cuda'):
                    v,_,_=model.nll(x,y,isolated=_SINGLE)
                nll+=v.double().sum().item()
            item=by_source.setdefault(k,[0.,0])
            item[0]+=nll
            item[1]+=len(text.encode())
    finally:
        model.train(before)
    return dict(val_bpb=sum(v[0] for v in by_source.values())/math.log(2)/sum(v[1] for v in by_source.values()),
                val_sources={k:n/math.log(2)/b for k,(n,b) in by_source.items()},
                val_bytes=sum(v[1] for v in by_source.values()))


def probe_grid(args):
    modes={'both':(False,True),'on':(True,),'off':(False,)}[args.probe_compile]
    return [(b,chunk,comp) for comp in modes for chunk in args.probe_chunks for b in args.probe_batches]


def time_candidate(c,args,b,chunk,compile_model,device):
    # Real BF16 forward, backward, clip, hybrid update and address commit. Packed
    # synthetic token IDs remove HTTP variability and cannot advance a production cursor.
    torch.manual_seed(args.seed)
    model=Model(replace(c,chunk_tokens=chunk)).to(device).train()
    chosen=configure_attention(model,args.attn,batch=b)
    forward=torch.compile(model,dynamic=False,fullgraph=False) if compile_model else model
    opt=optimizer(model,device)
    usage=Usage(model)
    rng=np.random.default_rng(args.seed)
    batch=rng.integers(8,c.vocab,(b,c.context+1),dtype=np.uint16)
    batch[:,0]=BOS|MASK
    batch[::2,c.context//2]=BOS|MASK
    batch[:,128:192]=batch[:,32:96]
    batches=[batch]
    count=b*c.context
    torch.cuda.reset_peak_memory_stats(device)
    for i in range(args.probe_warmup+args.probe_steps):
        if i==args.probe_warmup:
            torch.cuda.synchronize(device)
            start=time.perf_counter()
        metrics=update(forward,model,opt,batches,(i+1)*count,100*count,args.lr,.15,device,usage)
    torch.cuda.synchronize(device)
    elapsed=time.perf_counter()-start
    rate=count*args.probe_steps/elapsed
    peak=torch.cuda.max_memory_allocated(device)
    capacity=torch.cuda.get_device_properties(device).total_memory
    return dict(**chosen,**check_model(model),seconds=elapsed,tok_s=rate,tokens_50h=int(rate*180000),
                peak_gib=peak/(1<<30),reserved_gib=torch.cuda.max_memory_reserved(device)/(1<<30),
                capacity_gib=capacity/(1<<30),safe=peak<.88*capacity,loss=metrics['loss'],optimizer_updates=args.probe_steps)


def speed_probe(c,args,device,report):
    rows=[]
    for b,chunk,compiled in probe_grid(args):
        row=dict(micro_batch=b,ce_chunk=chunk,compile=compiled,grad_accum=1,synthetic_packed=True)
        report('warming',row,rows)
        try:row.update(time_candidate(c,args,b,chunk,compiled,device))
        except Exception as exc:
            row.update(error=type(exc).__name__+': '+str(exc)[:480],safe=False)
        rows.append(row)
        if hasattr(torch.compiler,'reset'):torch.compiler.reset()
        gc.collect()
        torch.cuda.empty_cache()
        report('measured',row,rows)
    good=[v for v in rows if v['safe']]
    if not good:raise RuntimeError('no safe speed candidate, see speed_probe.json')
    return max(good,key=lambda r:r['tok_s'])


def run(args):
    cloud_only()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('native BF16 GPU required')
    if torch.device('cuda').type=='cuda':torch.set_float32_matmul_precision('high')
    pinned_manifest()
    device=torch.device('cuda')
    begin=time.monotonic()
    input_file=cloud_path(args.resume or args.init) if (args.resume or args.init) else None
    initial=None
    if input_file is not None:
        verify_snapshot(input_file)
        initial=torch.load(input_file,weights_only=True,mmap=True,map_location='cpu')
    c=resolve(args,initial)
    stage=args.stage
    base=cloud_path(args.save_dir)
    work=base/stage
    work.mkdir(parents=True,exist_ok=True)
    latest=work/'latest.pt'
    if not args.resume and (latest.exists() or (work/'model_bf16.pt').exists()):
        raise FileExistsError('refusing to overwrite a previous job, choose a new save-dir or --resume')
    mirror=cloud_path(args.sync_dir)/stage if args.sync_dir else None
    if not (args.probe_sources or args.probe_speed) and mirror and mirror.is_relative_to(CLOUD/'drive') and not (CLOUD/'drive'/'MyDrive').is_dir():
        raise RuntimeError('mount Drive before requesting a persistent mirror')
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed%(2**32))
    deadline=begin+args.limit_s if args.limit_s else math.inf
    step=tokens=0
    usage=None
    latest_metrics={}
    diagnostics={}
    identity=dict(model=MODEL_NAME,flags={name:getattr(c,name) for name in SWITCHES})
    updates_start=begin
    prior=0
    def progress(status,**extra):
        now=time.monotonic()
        row=dict(status=status,stage=stage,step=step,tokens=tokens,target=args.target_tokens,
                 elapsed_s=now-begin,tokens_sec=(tokens-prior)/max(1e-4,now-updates_start),
                 peak_mib=torch.cuda.max_memory_allocated(device)/2**20,
                 mix_nll=None,base_nll=None,mtp_nll=None,copy_lambda=0.,semantic_dead={})
        if usage is not None:
            row.update(usage.report(model))
        row.update(identity)
        row.update(diagnostics)
        row.update(latest_metrics)
        row.update(extra)
        save_json(base/'progress.json',row)
        save_json(work/'progress.json',row)
        print(json.dumps(row,allow_nan=False,separators=(',',':')),flush=True)

    progress('preparing',gpu=torch.cuda.get_device_name(device))
    if args.probe_sources or args.probe_speed:
        if args.probe_sources:
            def source_report(name,results):
                save_json(base/'source_probe.json',results)
                progress('source_probe',source=name,source_result=results[name])
            checks=probe_sources(report=source_report)
            failed=[k for k,v in checks.items() if not v['ok']]
            if failed:raise RuntimeError('failed sources: '+', '.join(failed))
        if args.probe_speed:
            def report(phase,row,results):
                save_json(base/'speed_probe.json',dict(rows=results,warmup=args.probe_warmup,steps=args.probe_steps))
                progress('speed_'+phase,candidate=row)
            best=speed_probe(c,args,device,report)
            diagnostics['fastest']=best
        progress('complete')
        return 'complete'
    model=Model(c).to(device)
    identity.update(check_model(model))
    identity.update(configure_attention(model,args.attn,batch=args.micro_batch))
    progress('model_ready',lr=args.lr,effective_positions=args.micro_batch*args.grad_accum*c.context,
             decay_start=args.data_boundary,plateaus=args.plateau_snapshots)
    blocked,block_sha=blacklist()
    validation=holdout(blocked) if args.val_every_tokens else []
    val_sha=digest(json.dumps(validation,ensure_ascii=False).encode())
    diagnostics['val_set_sha256']=val_sha
    path=work/'tokenizer.json'
    supplied=cloud_path(args.tokenizer) if args.tokenizer else input_file.with_name('tokenizer.json') if input_file else None
    if supplied is None:
        progress('tokenizing',blocked_grams=len(blocked))
        tok=fit(tokenizer_texts(blocked,args.tokenizer_mib*1024**2),c.vocab)
        raw=tok.to_str().encode()
    else:
        raw=supplied.read_bytes()
        tok=Tokenizer.from_str(raw.decode('utf8'))
    validate_tokenizer(tok,c.vocab)
    fingerprint=digest(raw)
    if initial and fingerprint!=initial['meta']['tokenizer_sha256']:
        raise ValueError('tokenizer differs from the source weights')
    atomic_file(path,lambda f:f.write(raw))
    save_json(work/'config.json',asdict(c))
    meta=dict(stage=stage,tokenizer_sha256=fingerprint,target=args.target_tokens,seed=args.seed,
              micro=args.micro_batch,accum=args.grad_accum,shard_rows=args.shard_rows,sft=args.sft_config,
              lr=args.lr,decay=args.decay_frac,compile=args.compile,block_sha256=block_sha,
              manifest_sha256=sha_file(MANIFEST),attn=args.attn,active_attn=identity['attn'],
              warmup_tokens=args.warmup_tokens,mtp_decay_weight=args.mtp_decay_weight,
              freeze_frac=args.freeze_sem_bias_frac,anneal_anchor=args.anneal_base_anchor,
              data_boundary=args.data_boundary,validation_sha256=val_sha,plateau_snapshots=args.plateau_snapshots)
    frequency=torch.zeros(c.vocab,dtype=torch.long)
    if args.init:
        if initial['meta'].get('stage')!='pretrain':
            raise ValueError('initialize SFT from the pretraining artifact')
        model.load_state_dict(initial['model'])
        frequency.copy_(initial['frequency'])
    del initial
    opt=optimizer(model,device)
    usage=Usage(model)
    state=restore(input_file,model,opt,usage,meta,args.extend,args.force_reextend,args.fork_decay) if args.resume else {}
    if state:
        step,tokens=state['step'],state['tokens']
        frequency.copy_(state['frequency'])
    prior=tokens
    cursor=state.get('shard_cursor')
    mix=Mix(tok,blocked,stage,c.context,cursor['source'] if cursor else None,state.get('ledger',b''),args.sft_config,
            boundary=args.data_boundary if stage=='pretrain' else None)
    del state
    model.train()
    forward=torch.compile(model,dynamic=False,fullgraph=False) if args.compile else model
    progress('prefetch',budget=budget(model),source_signature=mix.state['signature'])
    updates_start=time.monotonic()
    next_save=updates_start+args.checkpoint_seconds
    last_log=0.
    wait_s=0.
    pause=base/'pause.request'
    milestones=sorted(n for n in args.plateau_snapshots if n>tokens)
    if milestones and not mirror:raise ValueError('plateau snapshots require --sync-dir')
    if mirror and any((mirror/plateau_name(n)).exists() for n in milestones):
        raise FileExistsError('a requested plateau already exists in the output directory')
    next_val=(tokens//args.val_every_tokens+1)*args.val_every_tokens if validation else math.inf
    with Buffer(mix,cursor,args.shard_rows,args.ahead) as stream:
        def save(final):
            checkpoint(latest,model,opt,step,tokens,stream,meta,usage,frequency)
            if final:
                export(work/'model_bf16.pt',model,{**meta,'tokens':tokens,'step':step},frequency)
            snapshot=None
            if mirror:
                for retry in range(3):
                    try:
                        snapshot=sync_snapshot(work,mirror,step,tokens,final)
                        break
                    except OSError:
                        if retry==2:
                            progress('sync_error',checkpoint=str(latest))
                            raise
                        time.sleep(2**retry)
            save_json(base/'checkpoint.json',dict(stage=stage,step=step,tokens=tokens,local=str(latest),
                                                  sync_dir=str(mirror) if mirror else None,
                                                  bytes=latest.stat().st_size,final=final,
                                                  sha256=snapshot['files']['latest.pt']['sha256'] if snapshot else None))
        while tokens<args.target_tokens and time.monotonic()<deadline and not pause.is_file():
            batches=[]
            count=0
            stop_at=min(args.target_tokens,milestones[0] if milestones else args.target_tokens)
            if stage=='pretrain' and tokens<args.data_boundary:
                stop_at=min(stop_at,args.data_boundary)
            for _ in range(args.grad_accum):
                remaining=stop_at-tokens-count
                if remaining<=0:break
                stamp=time.monotonic()
                batches.append(stream.next(args.micro_batch,timeout=600,limit=remaining))
                wait_s+=time.monotonic()-stamp
                count+=stream.last_take
            latest_metrics=update(forward,model,opt,batches,tokens+count,args.target_tokens,args.lr,
                                  args.decay_frac,device,usage,frequency if stage=='pretrain' else None,
                                  stage=stage,mtp_decay=args.mtp_decay_weight,freeze_frac=args.freeze_sem_bias_frac,
                                  warm_tokens=args.warmup_tokens,anneal_anchor=args.anneal_base_anchor)
            if not latest_metrics['skipped']:step+=1
            tokens+=count
            if step and step%500==0 and not latest_metrics['skipped']:
                diagnostics.update(semantic_window=usage.window(),semantic_window_step=step)
                progress('semantic_window')
            if tokens>=next_val:
                diagnostics.update(validation_bpb(model,tok,validation),val_at=tokens)
                progress('validation')
                next_val=(tokens//args.val_every_tokens+1)*args.val_every_tokens
            now=time.monotonic()
            if now-last_log>=10 or step==1:
                progress('training',wait_s=wait_s,queue_depth=stream.ready.qsize(),
                         source_epochs=stream.cursor['source']['epochs'],thinking_records=stream.cursor['source']['thoughts'])
                last_log=now
            due=now>=next_save or (args.save_every_steps and step and step%args.save_every_steps==0)
            plateau=bool(milestones and tokens==milestones[0])
            if plateau or (due and tokens<args.target_tokens and not pause.is_file()):
                progress('checkpointing')
                save(False)
                if plateau:
                    frozen=preserve_plateau(work,mirror,step,tokens)
                    milestones.pop(0)
                    progress('plateau',snapshot=str(frozen))
                next_save=time.monotonic()+args.checkpoint_seconds
        progress('exporting')
        save(True)
    phase='complete' if tokens>=args.target_tokens else 'paused'
    progress(phase,checkpoint=str(latest),export=str(work/'model_bf16.pt'),
             sync_dir=str(mirror) if mirror else None,wait_s=wait_s)
    return phase


if __name__=='__main__':
    run(cli())
