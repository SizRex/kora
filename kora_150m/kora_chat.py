"""Offline interactive chat. CPU by default on a CPU-only installation."""
from __future__ import annotations
import argparse
from pathlib import Path
import sys
import torch

from kora_model import generate,load_model
from kora_data import (Tokenizer,digest,validate_tokenizer,chat_record,plain,
                          SPECIAL,BOS,END,EOS,USER,SYSTEM,ASSISTANT)

STOPS=(BOS,EOS,SYSTEM,USER,ASSISTANT,END)


def tokenizer_for(model,path):
    raw=Path(path).read_bytes()
    if model.export_meta.get('tokenizer_sha256')!=digest(raw):
        raise ValueError('the tokenizer does not belong to these weights')
    return validate_tokenizer(Tokenizer.from_str(raw.decode('utf8')),model.c.vocab)


def decode_text(tok,ids):
    clean=[]
    for i in ids:
        if i in STOPS:
            break
        clean.append(i)
    return tok.decode(clean,skip_special_tokens=False)


def format_answer(text,show_think=True):
    """Separate a model-produced tagged span from its final answer."""
    if '<think>' not in text:
        return text.split('</think>')[-1].strip()
    before,_,tail=text.partition('<think>')
    thought,closed,answer=tail.partition('</think>')
    answer=answer.strip()
    if not closed:
        answer='[generation ended before the final answer]'
    body=before.strip()
    if show_think:
        body=(body+'\n<think>\n'+thought.strip()+'\n</think>').strip()
    return (body+'\n'+answer).strip()


def safe_terminal(text):
    return ''.join(c if c in '\n\t' or c.isprintable() else ascii(c)[1:-1] for c in text)


class EchoGuard:
    """Reduce lambda after an exact contiguous user span. Exempt fenced code."""
    def __init__(self,tok,prefix,limit=24):
        if limit<=0:raise ValueError('nonpositive echo run')
        self.limit,self.tok=limit,tok
        self.spans=set()
        start=None
        for i,v in enumerate(prefix):
            if v==USER:start=i+1
            elif v==END and start is not None:
                self.spans.update(tuple(prefix[j:j+limit]) for j in range(start,i-limit+1))
                start=None

    def scale(self,output):
        if len(output)<self.limit or tuple(output[-self.limit:]) not in self.spans:return 1.
        text=self.tok.decode(output,skip_special_tokens=False)
        if (text.count(chr(96)*3)+text.count('~~~'))%2:return 1.
        return .15

    def factors(self,output,ids):
        if not self.spans or len(output)+ids.size(1)<self.limit:return None
        candidate=output.copy()
        result=[]
        for token in ids[0].tolist():
            candidate.append(token)
            result.append(self.scale(candidate))
        return torch.tensor(result,device=ids.device,dtype=torch.float32).view(1,-1,1)


def reply(model,tok,history,max_new=160,temp=.7,spec=False,seed=42,top_p=.9,max_user_copy_run=24):
    history=list(history)
    while True:
        try:
            prefix=chat_record(tok,history,model.c.context-max_new,prompt=True)
            break
        except OverflowError:
            at=1 if history and history[0]['role']=='system' else 0
            if len(history)-at<3:
                raise ValueError('prompt too long even without prior turns') from None
            del history[at:at+2]
    guard=EchoGuard(tok,prefix,max_user_copy_run) if max_user_copy_run else None
    ids,stats=generate(model,prefix,max_new,spec=spec,temp=0. if spec else temp,
                       top_p=top_p,penalty=1.12,seed=seed,stops=STOPS,echo=guard)
    text=decode_text(tok,ids)
    clean=format_answer(text,False)
    # Keep only the final response in subsequent context, including after truncation.
    if clean:
        history.append(dict(role='assistant',content=clean))
    else:
        history.pop()
    return text,history,stats


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights',required=True)
    p.add_argument('--tokenizer',required=True)
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--system',default='You are a helpful assistant. Answer in English.')
    p.add_argument('--max-new',type=int,default=160)
    p.add_argument('--temperature',type=float,default=.7)
    p.add_argument('--top-p',type=float,default=.9)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--spec',action='store_true',help='verified greedy MTP, temperature is zero')
    p.add_argument('--base',action='store_true',help='raw completion, no chat formatting')
    p.add_argument('--prompt',help='generate once and exit')
    p.add_argument('--hide-think',action='store_true')
    p.add_argument('--bf16-kv',action='store_true',help='store KV in BF16, FP32 by default')
    p.add_argument('--max-user-copy-run',type=int,default=24,help='0 disables chat echo protection')
    p.add_argument('--stats',action='store_true')
    args=p.parse_args(argv)
    if args.max_user_copy_run<0:p.error('invalid echo run')
    if args.device=='cpu':
        torch.set_num_threads(min(6,torch.get_num_threads()))
    if args.device=='cuda' and not torch.cuda.is_available():
        p.error('CUDA is unavailable')
    model=load_model(args.weights,args.device,torch.bfloat16 if args.bf16_kv else torch.float32)
    tok=tokenizer_for(model,args.tokenizer)
    if args.spec and not model.c.mtp:
        p.error('this artifact has no MTP head')
    if not 0<args.max_new<model.c.context:
        p.error('invalid --max-new')
    temp=0. if args.spec else args.temperature
    history=[dict(role='system',content=args.system)] if args.system else []
    initial=list(history)
    if args.prompt is None:
        print('Enter prompts in English. /reset clears the dialogue, /quit exits.')
    turn=0
    while True:
        try:
            text=args.prompt if args.prompt is not None else input('You > ').strip()
        except (EOFError,KeyboardInterrupt):
            break
        if args.prompt is None:
            if not text: continue
            if text=='/quit': break
            if text=='/reset':
                history=list(initial)
                turn=0
                continue
        try:
            if args.base:
                prefix=[BOS]+plain(tok,text)
                ids,stats=generate(model,prefix,args.max_new,spec=args.spec,temp=temp,top_p=args.top_p,
                                   stops=STOPS,seed=args.seed+turn)
                answer=decode_text(tok,ids)
            else:
                answer,history,stats=reply(model,tok,history+[dict(role='user',content=text)],
                                            args.max_new,temp,args.spec,args.seed+turn,args.top_p,args.max_user_copy_run)
            print('Model >',safe_terminal(format_answer(answer,not args.hide_think)),flush=True)
            if args.stats:
                print(stats,file=sys.stderr,flush=True)
            turn+=1
        except ValueError as exc:
            if args.prompt is not None:
                raise
            print(exc,file=sys.stderr)
        if args.prompt is not None:
            break


if __name__=='__main__':
    main()
