"""Zero-shot likelihoods, base-vs-mixture diagnosis, document BPB, code and generation speed."""
from __future__ import annotations
import argparse
from collections import Counter
import json,math,re,time
from pathlib import Path
from statistics import median

import numpy as np
import torch
from torch.nn import functional as F
from kora_model import load_model,generate,apply_confidence
from kora_data import BOS,SPECIAL,plain,rows,cloud_only,cloud_path,chat_record,COUNTS
from kora_chat import STOPS,tokenizer_for,decode_text
from kora_sandbox import judge,self_test
from kora_train import save_json

TASKS=('arc_easy','arc_challenge','hella','piqa','boolq','lambada','wiki','human','mbpp','speed')


def multiple_choice(name,r):
    if name.startswith('arc'):
        return 'Question: '+r['question']+'\nAnswer:',r['choices']['text'],r['choices']['label'].index(r['answerKey'])
    if name=='hella':
        def clean(s): return re.sub(r'\[.*?\]','',s.strip().replace(' [title]','. ')).replace('  ',' ')
        p=clean(r['activity_label']+': '+r['ctx_a']+' '+r['ctx_b'].capitalize())
        return p,[clean(t) for t in r['endings']],int(r['label'])
    if name=='piqa': return 'Question: '+r['goal']+'\nAnswer:',[r['sol1'],r['sol2']],int(r['label'])
    if name=='boolq':
        return r['passage']+'\nQuestion: '+r['question'].rstrip('?')+'?\nAnswer:', ['no','yes'],int(r['answer'])
    raise ValueError(name)



@torch.inference_mode()
def continuation(model,h,info,y,greedy=False):
    """Return only scored positions. Never project a full prompt over the vocabulary."""
    which=(y>=0).nonzero(as_tuple=True)
    ptr=info['pointer']
    losses=torch.zeros_like(y,dtype=torch.float32)
    base=torch.zeros_like(losses)
    miss=torch.zeros_like(y,dtype=torch.bool)
    stride=model.c.chunk_tokens
    for start in range(0,len(which[0]),stride):
        row,col=(v[start:start+stride] for v in which)
        target=y[row,col]
        z=model.head(h[row,col]).float()
        lp=z.log_softmax(-1)
        b=F.nll_loss(lp,target,reduction='none')
        base[row,col]=b
        value=b
        if ptr is not None:
            from kora_model import mix_nll
            alpha=ptr['alpha'][row,col]
            src=ptr['src'][row]
            mass=(alpha*(src==target[:,None])).sum(-1)
            gate,enabled,lam=apply_confidence(ptr,lp.amax(-1),(row,col))
            value=mix_nll(b,mass,gate,enabled)
            if greedy:
                z=lp.exp().mul_(1.-lam[:,None])
                z.scatter_add_(-1,src.clamp_max(model.c.vocab-1),alpha*lam[:,None])
        losses[row,col]=value
        if greedy:
            miss[row,col]=z.argmax(-1)!=target
    return losses,base,miss


@torch.inference_mode()
def ll(model,examples,batch=4,greedy=False):
    """Tokenized (prefix, target) pairs. Truncate the left context, never the targets."""
    model.eval()
    context=model.c.context
    pieces=[]
    totals=np.zeros((len(examples),2),np.float64)
    exact=np.ones(len(examples),bool)
    for i,(left,right) in enumerate(examples):
        if not left or not right:
            raise ValueError('empty scoring input')
        history=list(left)
        for start in range(0,len(right),context//2):
            part=right[start:start+context//2]
            seq=history[-(context+1-len(part)):]+part[:-1]
            pieces.append((len(seq),i,seq,part))
            history.extend(part)
    pieces.sort(key=lambda x:x[0])
    dev=model.emb.weight.device
    for start in range(0,len(pieces),batch):
        group=pieces[start:start+batch]
        x=torch.full((len(group),group[-1][0]),BOS,dtype=torch.long)
        y=torch.full_like(x,-100)
        for j,(n,i,seq,part) in enumerate(group):
            x[j,:n]=torch.as_tensor(seq)
            y[j,n-len(part):n]=torch.as_tensor(part)
        x,y=x.to(dev),y.to(dev)
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=dev.type=='cuda'):
            h,info=model.features(x)
            mix,base,miss=continuation(model,h,info,y,greedy)
        sums=torch.stack((mix.double().sum(1),base.double().sum(1)),1).cpu().numpy()
        bad=miss.any(1).tolist()
        for j,(_,i,_,_) in enumerate(group):
            totals[i]+=sums[j]
            exact[i]&=not bad[j]
        del h,info
    return [(float(mix),float(base),bool(ok)) for (mix,base),ok in zip(totals,exact)]


def mc_score(m,tok,name,data,batch=4):
    examples,index=[],[]
    for row in data:
        prompt,options,label=multiple_choice(name,row)
        left=[BOS]+plain(tok,prompt)
        index.append((len(examples),options,label))
        examples.extend((left,plain(tok,' '+s)) for s in options)
    nll=ll(m,examples,batch)
    def grade(branch):
        result=[]
        for start,options,label in index:
            costs=np.array([nll[start+i][branch] for i in range(len(options))])
            lengths=[max(1,len(x)) for x in options]
            result.append([int(costs.argmin()==label),int((costs/lengths).argmin()==label)])
        return np.array(result,dtype=np.int8)
    mix,raw=grade(0),grade(1)
    result=dict(n=len(data),acc=float(mix[:,0].mean()),acc_norm=float(mix[:,1].mean()))
    if name in ('arc_easy','arc_challenge','hella'):
        result.update(mix={k:v for k,v in result.items() if k!='n'},
                      base_only=dict(acc=float(raw[:,0].mean()),acc_norm=float(raw[:,1].mean())),paired={})
        for j,key in enumerate(('acc','acc_norm')):
            diff=mix[:,j]-raw[:,j]
            hist=np.bincount(diff+1,minlength=3)
            draws=np.random.default_rng(4829).multinomial(len(diff),hist/len(diff),5000)
            sims=(draws[:,2]-draws[:,0])/len(diff)
            result['paired'][key]=dict(mix_minus_base=float(diff.mean()),gained=int(hist[2]),lost=int(hist[0]),
                                       ci95=np.quantile(sims,[.025,.975]).tolist(),draws=5000)
    return result


def word_score(m,tok,data,batch=4):
    queries=[]
    nbytes=0
    for r in data:
        p,w=r['text'].rstrip().rsplit(' ',1)
        nbytes+=len((' '+w).encode())
        queries.append(([BOS]+plain(tok,p),plain(tok,' '+w)))
    scores=ll(m,queries,batch,greedy=True)
    return dict(n=len(data),accuracy=sum(ok for _,_,ok in scores)/len(data),
                final_word_bpb=sum(v for v,_,_ in scores)/math.log(2)/nbytes)


def byte_table(tok):
    plain_bytes=set(range(33,127))|set(range(161,173))|set(range(174,256))
    inv={chr(i):i for i in plain_bytes}
    inv.update({chr(256+j):b for j,b in enumerate(i for i in range(256) if i not in plain_bytes)})
    return [b'' if i<len(SPECIAL) else bytes(inv[c] for c in tok.id_to_token(i))
            for i in range(tok.get_vocab_size())]


def articles(data):
    current=[]
    for row in data:
        line=row['text']
        title=line.strip()
        if title.startswith('= ') and title.endswith(' =') and not title.startswith('= =') and ''.join(current).strip():
            yield ''.join(current)
            current=[]
        current.append(line+'\n')
    if current and ''.join(current):
        yield ''.join(current)


def rare_ids(frequency):
    if frequency is None or int(frequency.sum())==0:
        raise ValueError('Repeat-Rare requires the pretraining frequency ledger from a v2 artifact')
    freq=frequency.detach().cpu().numpy().astype(np.int64)
    lexical=np.arange(len(SPECIAL),len(freq))
    order=lexical[np.argsort(-freq[lexical],kind='stable')]
    rare=np.zeros(len(freq),bool)
    rare[order[round(.2*len(lexical)):]]=True
    return rare


def repeats(doc,rare):
    mask=rare[doc].copy()
    mask[np.unique(doc,return_index=True)[1]]=False
    return mask


@torch.inference_mode()
def wiki_score(m,tok,data,batch=4):
    """Full-document repeat mask; only the model context resets at a window boundary."""
    m.eval()
    table=byte_table(tok)
    lengths=np.array(list(map(len,table)),dtype=np.int64)
    rare=rare_ids(m.frequency)
    ctx=m.c.context
    windows=[]
    n_docs=0
    total_bytes=0
    for doc in articles(data):
        ids=np.asarray(plain(tok,doc),dtype=np.int64)
        if not len(ids):continue
        if b''.join(table[i] for i in ids)!=doc.encode():
            raise ValueError('noninvertible document')
        mask=repeats(ids,rare)
        total_bytes+=len(doc.encode())
        for start in range(0,len(ids),ctx):
            windows.append((ids[start:start+ctx],mask[start:start+ctx]))
        n_docs+=1
    windows.sort(key=lambda pair:len(pair[0]))
    dev=m.emb.weight.device
    totals=np.zeros(6,np.float64)
    for j in range(0,len(windows),batch):
        group=windows[j:j+batch]
        y=np.full((len(group),len(group[-1][0])),-100,np.int64)
        mask=np.zeros_like(y,bool)
        for b,(ids,rep) in enumerate(group):
            y[b,:len(ids)]=ids
            mask[b,:len(rep)]=rep
        x=np.full_like(y,BOS)
        x[:,1:]=np.maximum(y[:,:-1],0)
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=dev.type=='cuda'):
            mix,_,_=m.nll(torch.from_numpy(x).to(dev),torch.from_numpy(y).to(dev))
        nll=mix.double().cpu().numpy()
        size=lengths[y.clip(min=0)]
        totals+=np.array([nll.sum(),size.sum(),nll[mask].sum(),size[mask].sum(),(y>=0).sum(),mask.sum()])
    total,nb,rloss,rbytes,count,nrare=totals
    if not nb or nb!=total_bytes:
        raise ValueError('Wiki denominator mismatch')
    return dict(n_docs=n_docs,tokens=int(count),bytes=int(nb),bpb=float(total/math.log(2)/nb),
                ppl=float(math.exp(total/count)),rare_bpb=float(rloss/math.log(2)/rbytes) if rbytes else None,
                rare_bytes=int(rbytes),rare_tokens=int(nrare))


def extract_answer(text,prompt,name):
    if '</think>' in text:
        text=text.rsplit('</think>',1)[-1].removeprefix('\n')
    elif '<think>' in text:
        return ''
    # A completion may start with four spaces. Never strip indentation here.
    match=re.search(r'\x60{3}(?:python)?\s*\n(.*?)(?:\x60{3}|\Z)',text,re.S)
    if match: text=match.group(1)
    text=text.split('\nif __name__')[0].split('\nassert ')[0]
    if name=='human' and not re.match(r'^(def |from |import |class )',text.lstrip()):
        text=prompt+re.split(r'\n(?=def |class |from |import |#)',text)[0]
    return text


def code_score(m,tok,name,data,chat=False,batch=4,spec=False):
    inputs=[]
    tasks=[]
    size=0
    for r in data:
        if name=='human':
            p=r['prompt']
            sol=r['canonical_solution']
            task='Complete this Python function. Return Python only.\n'+p
            tests=r['test']+'\ncheck('+r['entry_point']+')\n'
        else:
            task=r['text']+'\n'+ '\n'.join(r['test_list'])
            p='# '+r['text'].strip().replace('\n','\n# ')+'\n'
            sol=r['code']
            tests=(r.get('test_setup_code') or '')+'\n'+'\n'.join(r['test_list'])+'\n'
        size+=len(sol.encode())
        raw=[BOS]+plain(tok,p)
        inputs.append((raw,plain(tok,sol)))
        if chat:
            try:
                prefix=chat_record(tok,[dict(role='user',content=task)],m.c.context,True)
            except OverflowError:
                prefix=[BOS]+plain(tok,task)[-(m.c.context-2):]+[4]
        else:
            prefix=raw if name=='human' else [BOS]+plain(tok,'# '+task.replace('\n','\n# ')+'\n')
        tasks.append((prefix,p,tests))
    score=sum(nll for nll,_,_ in ll(m,inputs,batch))/math.log(2)/size
    counts=Counter()
    for i,(prefix,p,tests) in enumerate(tasks,1):
        room=min(384,m.c.context//2)
        ret,_=generate(m,prefix[-(m.c.context-room):],room,spec=spec,stops=STOPS)
        code=extract_answer(decode_text(tok,ret),p,name)
        result=judge(code,tests)
        counts[result['status']]+=1
        if i%10==0: print(name,i,counts,flush=True)
    return dict(n=len(data),canonical_bpb=score,pass1=counts['pass']/len(data),status=dict(counts),
                generation='chat' if chat else 'completion')


SPEED_PROMPTS=[
    'An engineer finds two clocks that drift in opposite directions. To estimate the true time, she',
    'The contrast between a coral reef and a desert is most clearly visible when',
    'In the margin of the 1927 train schedule someone had written a surprising note:',
    'Let a bag contain seven green marbles and three black ones. Without replacement, the probability',
    'def merge_sorted_lists(a, b):\n    """Return the sorted merge without modifying either input."""\n    ',
    'def parse_date(line: str):\n    parts = line.strip().split("-")\n    if len(parts) != 3:\n        ',
    'from collections import deque\n\ndef shortest_path(graph, start, goal):\n    queue = deque(',
    'Write a concise explanation of why reflected light can be polarized. Start with a practical example.\n']


def echo_diagnostics(prefix,generated):
    # Longest common contiguous subsequence, plus overlap and within-output diversity.
    prev={}
    longest=0
    positions={}
    for j,token in enumerate(prefix):
        positions.setdefault(token,[]).append(j)
    for token in generated:
        prev={j:prev.get(j-1,0)+1 for j in positions.get(token,())}
        longest=max(longest,max(prev.values(),default=0))
    summary=dict(longest_prompt_echo=longest)
    for n in (2,4):
        grams=list(zip(*(generated[i:] for i in range(n))))
        user=set(zip(*(prefix[i:] for i in range(n))))
        summary['distinct_'+str(n)]=len(set(grams))/max(1,len(grams))
        summary['echo_'+str(n)]=sum(g in user for g in grams)/max(1,len(grams))
    return summary


def rep4(ids):
    return 1-len(set(zip(ids,ids[1:],ids[2:],ids[3:])))/max(1,len(ids)-3)



@torch.inference_mode()
def benchmark(m,tok,n=128,prompts=None,repeats_n=3):
    dev=m.emb.weight.device
    if n<2 or repeats_n<1:
        raise ValueError('invalid speed test')
    records=[]
    def timed(prefix,spec):
        if dev.type=='cuda':torch.cuda.synchronize(dev)
        start=time.perf_counter()
        ids,stats=generate(m,prefix,n,spec=spec)
        if dev.type=='cuda':torch.cuda.synchronize(dev)
        return ids,stats,time.perf_counter()-start
    tests=(False,True) if m.mtp is not None else (False,)
    for spec in tests: timed([BOS,12,13],spec)
    for i,prompt in enumerate(prompts or SPEED_PROMPTS):
        prefix=[BOS]+plain(tok,prompt)
        if len(prefix)+n>m.c.context:
            raise ValueError('benchmark prefix too long')
        expected=None
        times={False:[],True:[]}
        verified={}
        for r in range(repeats_n):
            for spec in tests if (r+i)%2==0 else tests[::-1]:
                ids,stats,elapsed=timed(prefix,spec)
                if expected is None:expected=ids
                if ids!=expected:
                    raise AssertionError(f'greedy output mismatch at prompt {i}')
                if spec:verified=stats
                times[spec].append(elapsed)
        records.append(dict(index=i,generated=n,prefill=len(prefix),greedy_s=median(times[False]),
                            spec_s=median(times[True]) if times[True] else None,
                            repetition4=rep4(expected),**echo_diagnostics(prefix[1:],expected),identical=True if times[True] else None,**verified))
    def aggregate(group):
        if not group:return None
        count=sum(k['generated'] for k in group)
        greedy=count/sum(k['greedy_s'] for k in group)
        result=dict(prompts=len(group),greedy_tok_s=greedy)
        if m.mtp is not None:
            spec=count/sum(k['spec_s'] for k in group)
            offered=sum(k['offered'] for k in group)
            result.update(spec_tok_s=spec,speedup=spec/greedy,bit_exact=True,
                          acceptance=sum(k['accepted'] for k in group)/max(1,offered))
        return result
    return dict(all=aggregate(records),low_repetition=aggregate([k for k in records if k['repetition4']<=.2]),
                rows=records,batch=1,repeats=repeats_n,includes_prefill=True)


def evaluate(m,tok,name,data,*,batch=4,chat=False,spec=False):
    if name in ('arc_easy','arc_challenge','hella','piqa','boolq'):
        return mc_score(m,tok,name,data,batch)
    if name=='lambada':
        return word_score(m,tok,data,batch)
    if name=='wiki':
        return wiki_score(m,tok,data,batch)
    if name in ('human','mbpp'):
        return code_score(m,tok,name,data,chat,batch,spec)
    raise ValueError(name)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights',required=True)
    p.add_argument('--tokenizer',required=True)
    p.add_argument('--tasks',nargs='+',choices=TASKS,default=TASKS)
    p.add_argument('--chat',action='store_true',help='use assistant template for code generation')
    p.add_argument('--spec',action='store_true',help='verified MTP for code generation')
    p.add_argument('--batch',type=int,default=4)
    p.add_argument('--speed-tokens',type=int,default=128)
    p.add_argument('--device',choices=('cuda','cpu'),default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--out',default='/content/kora150m/eval.json')
    args=p.parse_args(argv)
    if args.batch<=0:p.error('batch must be positive')
    if set(args.tasks)-{'speed'}:
        cloud_only()
        dest=cloud_path(args.out)
    else:
        dest=Path(args.out)
    model=load_model(args.weights,args.device)
    tok=tokenizer_for(model,args.tokenizer)
    if args.spec and not model.c.mtp:p.error('no MTP in this model')
    report=dict(weights=Path(args.weights).name,tokenizer_sha256=model.export_meta['tokenizer_sha256'],
                stage=model.export_meta.get('stage'),tasks={})
    if {'human','mbpp'}&set(args.tasks):
        checks=self_test()
        if any(c['backend']!='linux-seccomp' for c in checks):
            raise RuntimeError('Linux seccomp self-test required before generated code')
        report['sandbox']=[s['status'] for s in checks]
    for name in args.tasks:
        if name=='speed':
            result=benchmark(model,tok,args.speed_tokens)
        else:
            data=[r for _,r in rows(name)]
            if name in COUNTS and len(data)!=COUNTS[name]:
                raise ValueError('incomplete split '+name)
            result=evaluate(model,tok,name,data,batch=args.batch,chat=args.chat,spec=args.spec)
        report['tasks'][name]=result
        save_json(dest,report)
        print(name,json.dumps(result,allow_nan=False),flush=True)
    return report


if __name__=='__main__':
    main()
