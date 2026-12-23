"""Bounded Parquet streaming, an isolated-digit byte BPE and an exact consumer cursor.

No import-time network calls. The bundled manifest describes an earlier verified
snapshot. Only a Linux /content job may request a live list or any corpus bytes.
"""
from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from urllib.parse import urlsplit,quote,urljoin
import gzip, functools
import copy, hashlib, io, json, os, queue, re, sys, threading, time
import numpy as np

# Keep the active venv first, then permit locally installed tokenizer/Parquet wheels on Windows.
_extra = Path(sys.base_prefix)/'Lib'/'site-packages'
if os.name == 'nt' and _extra.is_dir() and str(_extra) not in sys.path:
    sys.path.append(str(_extra))

from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders, Regex
import requests

CLOUD = Path('/content')
MANIFEST = Path(__file__).with_name('hf_manifest.json')
HF={
 'en':('HuggingFaceTB/smollm-corpus','fineweb-edu-dedup','train'),
 'dclm':('HuggingFaceTB/dclm-edu','default','train'),
 'cosmo':('HuggingFaceTB/smollm-corpus','cosmopedia-v2','train'),
 'wikipedia':('wikimedia/wikipedia','20231101.en','train'),
 'pes':('allenai/dolmino-mix-1124','pes2o','train'),
 'code':('Avelina/python-edu-cleaned','default','train'),
 'opc':('OpenCoder-LLM/opc-fineweb-code-corpus','default','train'),
 'fm3':('HuggingFaceTB/finemath','finemath-3plus','train'),
 'fm4':('HuggingFaceTB/finemath','finemath-4plus','train'),
 'algorithm':('OpenCoder-LLM/opc-annealing-corpus','algorithmic_corpus','train'),
 'snippet':('OpenCoder-LLM/opc-annealing-corpus','synthetic_code_snippet','train'),
 'stack':('allenai/dolmino-mix-1124','stackexchange','train'),
 'talk':('HuggingFaceTB/smol-smoltalk','default','train'),
 'education':('OpenCoder-LLM/opc-sft-stage2','educational_instruct','train'),
 'oss':('bigcode/self-oss-instruct-sc2-exec-filter-50k','default','train'),
 'openmath':('nvidia/OpenMathInstruct-2','default','train_1M'),
 'reason':('project-numina/NuminaMath-CoT','default','train'),
 'math':('meta-math/MetaMathQA','default','train'),
 'arc_easy':('allenai/ai2_arc','ARC-Easy','test'),
 'arc_challenge':('allenai/ai2_arc','ARC-Challenge','test'),
 'hella':('Rowan/hellaswag','default','validation'),
 'piqa':('baber/piqa','default','validation'),
 'boolq':('google/boolq','default','validation'),
 'lambada':('EleutherAI/lambada_openai','en','test'),
 'wiki':('Salesforce/wikitext','wikitext-103-raw-v1','test'),
 'human':('openai/openai_humaneval','openai_humaneval','test'),
 'mbpp':('google-research-datasets/mbpp','full','test')}
WEIGHTS=dict(en=40,dclm=15,cosmo=10,wikipedia=3,pes=2,code=13,opc=5,fm3=12)
ANNEAL=dict(en=25,dclm=10,cosmo=10,wikipedia=5,code=15,algorithm=5,snippet=5,fm4=15,stack=5,talk=5)
SFT_WEIGHTS=dict(talk=40,education=15,oss=10,openmath=15,reason=10,math=10)
assert all(sum(w.values())==100 for w in (WEIGHTS,ANNEAL,SFT_WEIGHTS))
CHAT_SOURCES=frozenset(SFT_WEIGHTS)
CODE_SOURCES=frozenset(('opc','code'))
SPECIAL = ['<|bos|>','<|eos|>','<|system|>','<|user|>','<|assistant|>','<|end|>','<think>','</think>']
BOS,EOS,SYSTEM,USER,ASSISTANT,END,THINK,END_THINK = range(len(SPECIAL))
MASK = 1 << 15
TOK_MASK = MASK-1
CYR = re.compile(r'[\u0400-\u052f]')
COUNTS = dict(human=164, mbpp=500, arc_easy=2376, arc_challenge=1172, hella=10042,
              piqa=1838, lambada=5153, boolq=3270)


def digest(b):
    return hashlib.sha256(b).hexdigest()


def pinned_manifest():
    references = json.loads(MANIFEST.read_text(encoding='utf8'))
    if set(references) != set(HF):
        raise ValueError('manifest inventory mismatch')
    for k,(ds,cfg,sp) in HF.items():
        row=references[k]
        if ((row['dataset'],row['config'],row['split']) != (ds,cfg,sp)
                or row['status']!=200 or row.get('gated',False)
                or ('revision' in row and not re.fullmatch('[0-9a-f]{40}',row['revision']))
                or ('revision' not in row and (min(row['bytes'],row['files'])<=0 or sp not in row['splits']))):
            raise ValueError('unverified source '+k)
    return references


def cloud_only():
    if os.name!='posix' or Path.cwd().resolve()!=CLOUD:
        raise RuntimeError('HF access is confined to Linux /content. Use the offline CPU audit locally.')


def cloud_path(path):
    cloud_only()
    result=Path(path).resolve()
    if not result.is_relative_to(CLOUD) or result==CLOUD:
        raise ValueError('job paths must be below /content')
    return result


def _get_page(url,params=None):
    cloud_only()
    for attempt in range(5):
        try:
            r=requests.get(url,params=params,timeout=(8,45))
            r.raise_for_status()
            return r.json(),r.links.get('next',{}).get('url')
        except (requests.RequestException,ValueError):
            if attempt==4: raise
            time.sleep(2**attempt)


def viewer_files(payload,name,split):
    entries=payload.get('parquet_files',[])
    if payload.get('partial') or any('/partial-' in f['url'] for f in entries):
        raise RuntimeError(f'{name}: HF viewer partial=true, refusing a truncated corpus')
    if not any(f['split']==split and f['size']>0 for f in entries):
        raise ValueError('missing split '+name)
    return entries


def tree_files(repo,subdir,split='train',revision='main',*,get_page=None):
    """Enumerate every page. Some official trees only publish newline JSON or gzip."""
    cloud_only()
    get_page=get_page or _get_page
    prefix=f'https://huggingface.co/api/datasets/{repo}/tree/{revision}/'
    url=prefix+quote(subdir.strip('/'),safe='/')
    base='https://huggingface.co/datasets/'+repo+'/resolve/'+revision+'/'
    seen=set()
    entries={}
    while url:
        if url in seen or not url.startswith(prefix): raise ValueError('invalid HF pagination')
        page,nxt=get_page(url,{'recursive':'true'} if not seen else None)
        seen.add(url)
        for item in page:
            path=item['path']
            if item['type']!='file' or not path.endswith(('.parquet','.jsonl','.jsonl.gz','.json.gz')):
                continue
            if not path.startswith(subdir.rstrip('/')+'/') or '..' in path.split('/'):
                raise ValueError('invalid HF path')
            match=re.match(r'^(train(?:_\d+M)?|test|validation|prompt)(?:[.-]|$)',path.rsplit('/',1)[-1])
            if match and match[1]!=split:continue
            if split.startswith('train_') and not match:continue
            if item['size']<=0 or path in entries:raise ValueError('invalid HF entry '+path)
            entries[path]=dict(url=base+quote(path,safe='/'),size=item['size'],split=split,
                               format='parquet' if path.endswith('.parquet') else 'jsonl')
        url=urljoin(url,nxt) if nxt else None
    if not entries:raise ValueError(f'empty HF tree: {repo}/{subdir}/{split}')
    return [entries[p] for p in sorted(entries)]


@functools.lru_cache(maxsize=64)
def listing(name):
    cloud_only()
    ds,config,split=HF[name]
    record=pinned_manifest()[name]
    if record.get('tree'):
        return tree_files(ds,record['tree'],split,record['revision'])
    data,_=_get_page('https://datasets-server.huggingface.co/parquet',{'dataset':ds,'config':config})
    return viewer_files(data,name,split)


class Ranges(io.RawIOBase):
    """Seekable, read-only HF object. Block LRU caps network cache at ~32 MiB per open file."""
    block=8*1024**2
    def __init__(self,item):
        cloud_only()
        self.url=item['url']
        self.size=item['size']
        self.pos=0
        self.blocks=OrderedDict()
        self.http=requests.Session()
    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos
    def seek(self,offset,whence=0):
        if whence not in (0,1,2): raise ValueError(whence)
        self.pos=(0,self.pos,self.size)[whence]+offset
        if self.pos<0: raise ValueError('negative position')
        return self.pos
    def fetch(self,i):
        if i not in self.blocks:
            lo=i*self.block
            hi=min(lo+self.block,self.size)
            for attempt in range(5):
                try:
                    with self.http.get(self.url,headers={'Range':f'bytes={lo}-{hi-1}'},
                                       stream=True,timeout=(10,50)) as resp:
                        if not (resp.status_code==200 and lo==0 and hi==self.size):
                            if resp.status_code!=206 or not resp.headers.get('Content-Range','').startswith(f'bytes {lo}-{hi-1}/'):
                                raise OSError('invalid range response')
                        data=bytearray()
                        for part in resp.iter_content(1024**2):
                            data.extend(part)
                            if len(data)>hi-lo: raise OSError('oversized range')
                        if len(data)!=hi-lo: raise OSError('short range')
                        data=bytes(data)
                    self.blocks[i]=data
                    break
                except (OSError,requests.RequestException):
                    if attempt==4: raise RuntimeError('Range retries exhausted') from None
                    time.sleep(2**attempt)
            if len(self.blocks)>4: self.blocks.popitem(last=False)
        self.blocks.move_to_end(i)
        return self.blocks[i]
    def read(self,n=-1):
        end=self.size if n is None or n<0 else min(self.size,self.pos+n)
        parts=[]
        while self.pos<end:
            i,j=divmod(self.pos,self.block)
            a=self.fetch(i)[j:j+end-self.pos]
            parts.append(a)
            self.pos+=len(a)
        return b''.join(parts)
    def readinto(self,b):
        data=self.read(len(b))
        b[:len(data)]=data
        return len(data)
    def close(self):
        if not self.closed:
            self.blocks.clear()
            self.http.close()
        super().close()


def rows(name,split=None,start=(0,0,0),manifest=None):
    """Cursor is (file index, row group, row within group). No corpus saved to disk."""
    cloud_only()
    import pyarrow.parquet as pq
    files=[v for v in (manifest or listing(name)) if v['split']==(split or HF[name][2])]
    if not files: raise ValueError((name,split))
    columns=dict(en=['text','id','url','metadata','int_score','score'],cosmo=['text','prompt'],
                 code=['text','content','int_score','score','autogenerated'],fm3=['text','int_score','score'],
                 fm4=['text','int_score','score'],talk=['messages','source'],
                 education=['instruction','output','code'],oss=['instruction','response','prompt'],
                 openmath=['problem','generated_solution','expected_answer'],
                 reason=['problem','solution','messages'],math=['query','response','original_question'])
    for k in ('dclm','wikipedia','opc','algorithm','snippet','pes','stack'):
        columns[k]=['text','content','autogenerated']
    for i,item in enumerate(files):
        if i<start[0]:continue
        with Ranges(item) as source:
            if item.get('format')=='jsonl':
                gz=urlsplit(item['url']).path.endswith('.gz')
                stream=gzip.GzipFile(fileobj=source,mode='rb') if gz else source
                with io.BufferedReader(stream,buffer_size=1<<18) as buf:
                    skip=start[2] if i==start[0] else 0
                    for lineno,line in enumerate(buf,1):
                        if lineno>skip and line.strip():
                            yield (i,0,lineno),json.loads(line)
                continue
            pf=pq.ParquetFile(source,pre_buffer=False)
            have=set(pf.schema_arrow.names)
            cols=[k for k in columns[name] if k in have] if name in columns else None
            if cols==[]:raise ValueError(f'{name}: incompatible columns {sorted(have)}')
            for j in range(start[1] if i==start[0] else 0,pf.num_row_groups):
                skip=start[2] if (i,j)==tuple(start[:2]) else 0
                count=0
                for b in pf.iter_batches(batch_size=256,row_groups=[j],columns=cols):
                    if count+len(b)<=skip:
                        count+=len(b)
                        continue
                    for entry in b.to_pylist():
                        count+=1
                        if count>skip: yield (i,j,count),entry
            pf.close()


def grams(s):
    words=re.findall(r'\w+|[^\w\s]',s.lower())
    return zip(*(words[j:] for j in range(13)))


def blocked_strings(name,r):
    if name=='human':
        return [r['prompt'],r['canonical_solution'],r['prompt']+r['canonical_solution'],r['test']]
    if name=='mbpp':
        return [r['text'],r['code'],r.get('test_setup_code') or '',*r['test_list'],
                *(r.get('challenge_test_list') or [])]
    if name.startswith('arc'):
        prompt,answers=r['question'],r['choices']['text']
    elif name=='hella':
        prompt,answers=r['ctx_a']+' '+r['ctx_b'],r['endings']
    elif name=='piqa':
        prompt,answers=r['goal'],[r['sol1'],r['sol2']]
    elif name=='boolq':
        return [r['passage'],r['question'],r['passage']+' '+r['question']]
    elif name=='lambada':
        return [r['text']]
    else:
        raise KeyError(name)
    return [prompt,*answers,*[prompt+' '+o for o in answers]]


def blacklist():
    """One deterministic digest of the actual reference strings, independent of set order."""
    result=set()
    h=hashlib.sha256()
    for key,expected in COUNTS.items():
        total=0
        splits=('train','test','validation','prompt') if key=='mbpp' else (HF[key][2],)
        for split in splits:
            for _,r in rows(key,split):
                for text in blocked_strings(key,r):
                    encoded=(text or '').encode()
                    h.update(len(encoded).to_bytes(8,'little'))
                    h.update(encoded)
                    result.update(grams(text or ''))
                total+=1
        if total!=(974 if key=='mbpp' else expected):
            raise RuntimeError(f'incomplete reference split {key}: {total}')
    return result,h.hexdigest()


def contaminated(s,blocked):
    return any(g in blocked for g in grams(s))


def code_ok(s,autogenerated=False):
    if str(autogenerated).lower() not in ('false','0'): return False
    if not s or len(s.encode())>100000 or '\x00' in s: return False
    if re.search(r'auto.?generated|generated by|do not edit',s[:2000],re.I): return False
    if any(len(line)>500 for line in s.splitlines()): return False
    if re.search(r'0x[0-9a-f]{16,}|(?:\\x[0-9a-f]{2}){12,}',s,re.I): return False
    if len(re.findall(r'\b0x[0-9a-f]+',s,re.I))>=16: return False
    if re.search(r'[A-Za-z0-9+/]{100,}={0,2}',s): return False
    if re.search(r'(?:[A-Za-z0-9+/]{50,}={0,2}[\s\'"]+){3,}',s): return False
    if re.search(r'(?:\b\d+(?:\.\d+)?\s*,\s*){64,}',s): return False
    if len(re.findall(r'(?m)^\s*\[?\s*[-0-9.,\t ]{24,}\]?,?\s*$',s))>=15: return False
    return True



def validate_tokenizer(tok,vocab=32768):
    if tok.get_vocab_size()!=vocab or [tok.token_to_id(t) for t in SPECIAL]!=list(range(len(SPECIAL))):
        raise ValueError('wrong vocabulary or special IDs')
    if len(tok.encode('0123456789').ids)!=10:
        raise ValueError('tokenizer does not isolate digits')
    return tok


def fit(texts,vocab=32768):
    tok=Tokenizer(models.BPE())
    tok.pre_tokenizer=pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(r'\p{N}'),behavior='isolated'),
        pre_tokenizers.ByteLevel(add_prefix_space=False,use_regex=True)])
    tok.decoder=decoders.ByteLevel()
    tok.train_from_iterator(texts,trainers.BpeTrainer(vocab_size=vocab,special_tokens=SPECIAL,
         initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),show_progress=False,min_frequency=1))
    return validate_tokenizer(tok,vocab)


def plain(tok,text,allow_think=False):
    ids=tok.encode(text,add_special_tokens=False).ids
    limit=THINK if allow_think else len(SPECIAL)
    if any(i<limit for i in ids):
        raise ValueError('reserved dialogue token in ordinary text')
    return ids


def reasoning_text(message, source='talk'):
    text=message['content']
    if not isinstance(text,str):
        raise ValueError('invalid message')
    if '<think>' in text or '</think>' in text:
        if text.count('<think>')!=1 or text.count('</think>')!=1 or not text.lstrip().startswith('<think>'):
            raise ValueError('malformed reasoning span')
        if text.index('</think>') < text.index('<think>') or not text.split('</think>',1)[1].strip():
            raise ValueError('missing final answer')
        return text
    rationale=message.get('reasoning_content') or message.get('reasoning')
    if isinstance(rationale,str) and rationale.strip() and text.strip():
        return '<think>'+rationale.strip()+'</think>\n'+text.strip()
    if source in ('math','reason'):
        # Tag only an explicit rationale/final split. Never invent a rationale.
        markers=list(re.finditer(r'(?im)^(?:####\s+|(?:the\s+)?final answer(?:\s+is)?\s*[:=]?\s*|\\boxed\{)',text))
        if markers:
            j=markers[-1].start()
            if text[:j].strip() and text[j:].strip():
                return '<think>'+text[:j].strip()+'</think>\n'+text[j:].strip()
    return text


def chat_record(tok,messages,limit,prompt=False,source='talk'):
    """The high bit controls supervision only. All low 15 bits remain visible to memory."""
    items=[BOS|MASK]
    for r in messages:
        tag={'system':SYSTEM,'user':USER,'assistant':ASSISTANT}[r['role']]
        assistant=tag==ASSISTANT
        content=reasoning_text(r,source) if assistant else r['content']
        ids=plain(tok,content,allow_think=assistant)
        if assistant and not ids:
            raise ValueError('empty reply')
        flag=0 if assistant else MASK
        items.append(tag|MASK)
        items.extend(i|flag for i in ids)
        items.append(END|flag)
    if prompt:
        items.append(ASSISTANT|MASK)
        if len(items)>limit:
            raise OverflowError('prompt exceeds model context')
        return [i&TOK_MASK for i in items]
    if len(items)>limit or not any(i<MASK and i>END for i in items):
        return []
    return items


def decode_batch(packed,device):
    import torch
    device=torch.device(device)
    cpu=torch.from_numpy(np.asarray(packed,dtype=np.int64))
    if device.type=='cuda':
        pinned=torch.empty_like(cpu,device='cpu',pin_memory=True)
        pinned.copy_(cpu)
        row=pinned.to(device,non_blocking=True)
    else:
        row=cpu
    labels=row[:,1:]
    return row[:,:-1].bitwise_and(TOK_MASK),labels.masked_fill((labels>=MASK)|(labels==BOS),-100)


def accepted_text(text,source,blocked,generated=False):
    if not isinstance(text,str) or not text.strip() or CYR.search(text):
        return False
    if any(tag in text for tag in SPECIAL):
        return False
    if source in CODE_SOURCES and not code_ok(text,generated):
        return False
    return not contaminated(text,blocked)


def source_score(row):
    meta=row.get('metadata')
    for fields in (row,meta if isinstance(meta,dict) else {}):
        for key in ('int_score','score'):
            if fields.get(key) is not None:
                return key,float(fields[key])
    return None,None


def source_text(k,r,phase='A'):
    value=r.get('text') or r.get('content')
    if not isinstance(value,str): raise ValueError(f'{k}: text missing, fields={sorted(r)}')
    if k in ('fm3','code','en'):
        field,score=source_score(r)
        if k=='fm3' and score is not None and score>=(4 if field=='int_score' else 3.5):return None
        if k=='en' and phase=='B' and field is None:raise ValueError('missing FineWeb score')
        if phase=='B' and k in ('code','en') and score is not None and score<4:return None
    return value


def boxed_split(solution):
    """Find the last complete LaTeX box including nested fractions and escaped braces."""
    for match in reversed(list(re.finditer(r'\\boxed\s*\{',solution))):
        depth=1
        j=match.end()
        while j<len(solution):
            if solution[j]=='\\':
                j+=2
                continue
            depth+=(solution[j]=='{')-(solution[j]=='}')
            if not depth:
                answer=solution[match.end():j].strip()
                body=solution[:match.start()].rstrip(' \t\n$')
                body=re.sub(r'(?i)(?:the\s+)?(?:final\s+)?answer\s*(?:is|:|=)?\s*$', '',body).strip()
                if answer:return body,answer
                break
            j+=1
    return None


def sft_messages(k,r,tok=None):
    if k=='talk' or ('messages' in r and not (r.get('problem') or r.get('instruction') or r.get('query'))):
        messages=r['messages']
    else:
        if k in ('oss','education'):
            prompt=r.get('instruction') or r.get('prompt')
            answer=r.get('output') or r.get('response') or r.get('code')
        elif k in ('openmath','reason'):
            prompt=r['problem']
            answer=r.get('generated_solution') or r.get('solution')
        elif k=='math':
            prompt=r.get('query') or r.get('original_question')
            answer=r['response']
        else:raise ValueError('unknown SFT schema')
        if not isinstance(prompt,str) or not isinstance(answer,str) or not prompt.strip() or not answer.strip():
            raise ValueError('missing prompt/response')
        if k in ('openmath','reason') and tok is not None:
            length=len(plain(tok,answer,allow_think=True))
            if length>(400 if k=='openmath' else 1024):return []
        if k in ('openmath','reason','math') and '<think>' not in answer:
            parts=boxed_split(answer)
            if parts:
                body,final=parts
                # Keep long explanations verbatim but untagged. Never truncate a derivation.
                answer=(f'<think>{body}</think>\n' if body else '')+'Final answer: '+final
        if k in ('education','oss') and '<think>' not in answer:
            j=answer.find(chr(96)*3)
            if j>0 and answer[:j].strip():
                answer='<think>'+answer[:j].strip()+'</think>\n'+answer[j:]
        messages=[dict(role='user',content=prompt),dict(role='assistant',content=answer)]
    if not isinstance(messages,list) or not messages or messages[-1].get('role')!='assistant':
        raise ValueError('incomplete conversation')
    out=[]
    for msg in messages:
        role=msg['role']
        value=msg['content']
        if not isinstance(value,str) or not value.strip():raise ValueError('empty turn')
        if role=='assistant':
            value=reasoning_text(msg,k)
            if '<think>' in value:
                reasoning,final=value.split('</think>',1)
                reasoning=reasoning.split('<think>',1)[1].strip()
                if not reasoning:raise ValueError('empty reasoning')
                if k=='talk':
                    value=final.strip()
                elif tok is not None and len(plain(tok,reasoning))>256:
                    value=reasoning+'\n'+final.strip()
        elif role not in ('user','system'):raise ValueError('invalid role')
        out.append(dict(role=role,content=value))
    return out


def record_ids(k,r,tok,blocked,context,phase):
    if k not in CHAT_SOURCES:
        value=source_text(k,r,phase)
        if not accepted_text(value,k,blocked,r.get('autogenerated',False)):return None
        return value.encode(),None
    try:
        msgs=sft_messages(k,r,tok)
        if not msgs:return None
        text='\n'.join(msg['content'] for msg in msgs)
        # Check raw solutions too, since inserting template tokens can split 13-grams.
        original='\n'.join(v for v in r.values() if isinstance(v,str))
        if (CYR.search(text) or contaminated(text,blocked) or contaminated(original,blocked)
                or any(tag in text for tag in SPECIAL[:THINK])):return None
        ids=chat_record(tok,msgs,context,source='formatted')
        if not ids:return None
        if phase=='B':
            ids=[BOS|MASK]+[i&TOK_MASK for i in ids[1:]]
        payload=json.dumps([(msg['role'],msg['content']) for msg in msgs],
                           ensure_ascii=False,separators=(',',':')).encode()
        return payload,ids
    except (KeyError,TypeError,ValueError,AttributeError):
        return None


def tokenizer_texts(blocked,target=256*1024**2):
    seen=set()
    for k,percent in WEIGHTS.items():
        used=0
        for _,r in rows(k):
            s=source_text(k,r,'A')
            if not accepted_text(s,k,blocked,r.get('autogenerated',False)):
                continue
            raw=s.encode()
            key=hashlib.sha256(raw).digest()
            if key in seen:
                continue
            seen.add(key)
            yield s
            used+=len(raw)
            if used*100>=target*percent:
                break
        if used*100 < target*percent:
            raise RuntimeError('insufficient clean tokenizer data '+k)


def validate_columns(k,r):
    if k in CHAT_SOURCES:
        if k=='talk' and not isinstance(r.get('messages'),list):raise ValueError('missing messages')
        expected={'education':(('instruction',),('output','code')), 'oss':(('instruction','prompt'),('response',)),
                  'openmath':(('problem',),('generated_solution',)), 'reason':(('problem',),('solution',)),
                  'math':(('query','original_question'),('response',))}
        if k!='talk' and not all(set(keys)&r.keys() for keys in expected[k]):
            raise ValueError(f'{k}: incompatible schema {sorted(r)}')
    elif k in COUNTS:
        blocked_strings(k,r)
    elif k=='wiki':
        if 'text' not in r:raise ValueError('invalid wiki')
    else:
        source_text(k,r,'B' if k=='en' else 'A')
    return sorted(r)


def probe_sources(names=None,report=None):
    """Read metadata, ranges and sample records in /content only, never write a shard."""
    cloud_only()
    results={}
    for k in (names or HF):
        try:
            files=listing(k)
            selected=[f for f in files if f['split']==HF[k][2]]
            if not selected:raise ValueError('no files for expected split')
            first=selected[0]
            if first.get('format','parquet')=='parquet':
                for item in (first,selected[-1]) if len(selected)>1 else (first,):
                    with Ranges(item) as remote:
                        if remote.read(4)!=b'PAR1':raise ValueError('invalid Parquet header')
                        remote.seek(-4,2)
                        if remote.read(4)!=b'PAR1':raise ValueError('invalid Parquet footer')
            stream=rows(k,manifest=[first])
            try:_,r=next(stream)
            finally:stream.close()
            results[k]=dict(ok=True,files=len(selected),bytes=sum(f['size'] for f in selected),
                            format=first.get('format','parquet'),columns=validate_columns(k,r),
                            score_key=source_score(r)[0] if k in ('fm3','en','code') else None)
        except Exception as exc:
            results[k]=dict(ok=False,error=type(exc).__name__+': '+str(exc).split('?')[0][:280])
        if report:report(k,results)
    return results


def holdout(blocked,per_source=8,reader=None):
    """Reserve whole clean documents before BPE fitting, including all their 13-grams."""
    reader=reader or rows
    docs=[]
    for k in ('en','code','fm3','dclm'):
        count=0
        for _,r in reader(k):
            text=source_text(k,r)
            if not accepted_text(text,k,blocked,r.get('autogenerated',False)):continue
            if not 256<=len(text.encode())<=8000:continue
            keys=set(grams(text))
            if not keys:continue
            blocked.update(keys)
            docs.append((k,text))
            count+=1
            if count==per_source:break
        if count!=per_source:raise ValueError('incomplete validation set for '+k)
    return docs


def source_signature(files):
    # Signed download queries expire. Stable file identity, order, sizes and splits must match.
    table={key:[(urlsplit(f['url']).netloc,urlsplit(f['url']).path,f['size'],f['split'])
                for f in entries] for key,entries in files.items()}
    return digest(json.dumps(table,sort_keys=True,separators=(',',':')).encode())


class Mix:
    """Reproducible token-deficit sampler with per-file row-group cursors and a dedup ledger."""
    def __init__(self,tok,blocked,stage='pretrain',context=2048,state=None,ledger=b'',sft='blend',
                 *,files=None,reader=None,boundary=None):
        if stage not in ('pretrain','sft') or context<2:
            raise ValueError('invalid source stage or context')
        self.tok,self.blocked,self.context=tok,blocked,context
        self.pre=stage=='pretrain'
        if not self.pre and sft not in (*SFT_WEIGHTS,'blend'):
            raise ValueError('invalid SFT mix')
        self.boundary=boundary if self.pre else None
        self.reader=reader or rows
        self.quotas=({'A':WEIGHTS,'B':ANNEAL} if self.boundary is not None else {'A':WEIGHTS}) if self.pre else {
            'C':SFT_WEIGHTS if sft=='blend' else {sft:100}}
        keys=dict.fromkeys(k for mix in self.quotas.values() for k in mix)
        self.files=files if files is not None else {k:listing(k) for k in keys}
        if set(self.files)!=set(keys):
            raise ValueError('incompatible input streams')
        signature=source_signature(self.files)
        self.state=copy.deepcopy(state) if state else dict(
            signature=signature,stage=stage,context=context,quotas=copy.deepcopy(self.quotas),position=0,
            completed={},spill=[],nseen=0,filtered=0,duplicates=0,thoughts=0)
        if (self.state['signature']!=signature or self.state['stage']!=stage
                or self.state['context']!=context or self.state['quotas']!=self.quotas):
            raise RuntimeError('source stream changed')
        if len(ledger)!=self.state['nseen']*16:
            raise ValueError('inconsistent dedup ledger')
        self.ledger=bytearray(ledger)
        self.seen={ledger[i:i+16] for i in range(0,len(ledger),16)}
        self.iters={}
        self._phase(self.state.get('phase','A' if self.pre else 'C'),resume=state is not None)

    def _phase(self,phase,resume=False):
        st=self.state
        if not resume:
            if 'phase' in st:
                st['completed'][st['phase']]={k:st[k] for k in ('totals','places','epochs')}
            self.close()
            st.update(phase=phase,places={k:[0,0,0] for k in self.quotas[phase]},
                      totals=dict.fromkeys(self.quotas[phase],0),epochs=dict.fromkeys(self.quotas[phase],0),
                      spill=[])
        self.weights=self.quotas[phase]
        # Use fresh cursors from the other end for shared sources. The dedup ledger
        # also spans phases and catches overlaps, including FineMath-4+ inside 3+.
        self.iters={k:self.reader(k,start=st['places'][k],manifest=self.files[k][::-1]
                    if phase=='B' else self.files[k]) for k in self.weights}

    def close(self):
        for it in self.iters.values():
            if hasattr(it,'close'):it.close()

    def document(self,k):
        for _ in range(100000):
            rec=next(self.iters[k],None)
            if rec is None:
                raise RuntimeError(f'{k} exhausted at {self.state["position"]} tokens. No silent epoch replay.')
            cursor,r=rec
            self.state['places'][k]=list(cursor)
            pair=record_ids(k,r,self.tok,self.blocked,self.context,self.state['phase'])
            if pair is None:
                self.state['filtered']+=1
                continue
            payload,ids=pair
            fingerprint=hashlib.sha256(payload).digest()[:16]
            if fingerprint in self.seen:
                self.state['duplicates']+=1
                continue
            if ids is None:
                ids=[BOS|MASK,*plain(self.tok,payload.decode()),EOS]
            self.seen.add(fingerprint)
            self.ledger.extend(fingerprint)
            self.state['nseen']+=1
            self.state['totals'][k]+=len(ids)
            self.state['thoughts']+=int(THINK in ids)
            return ids
        raise RuntimeError('no eligible records in '+k)

    def pick(self):
        return self.document(min(self.weights,key=lambda k:self.state['totals'][k]/self.weights[k]))

    def snapshot(self):
        return copy.deepcopy(self.state)

    def fill(self,n):
        if n<1 or n%self.context:
            raise ValueError('fill whole windows')
        if self.pre:
            st=self.state
            left=n
            chunks=[]
            # Preserve the one-token overlap. A boundary at an arbitrary token
            # becomes a masked BOS, even if it falls inside a packed window.
            if st['phase']=='A' and self.boundary is not None and st['position']+n>=self.boundary:
                take=self.boundary-st['position']
                if take<0:raise ValueError('cannot move decay behind consumed tokens')
                while len(st['spill'])<take:st['spill'].extend(self.pick())
                chunks.extend(st['spill'][:take])
                st['position']+=take
                left-=take
                if not left:
                    # A snapshot on a shard edge can still extend A without using any B cursor.
                    st['spill']=st['spill'][take:]
                    return np.asarray([*chunks,BOS|MASK],dtype='<u2')
                self._phase('B')
            spill=st['spill']
            while len(spill)<left+1:spill.extend(self.pick())
            chunks.extend(spill[:left+1])
            st['spill']=spill[left:]
            st['position']+=left
            return np.asarray(chunks,dtype='<u2')
        self.state['position']+=n
        # Keep a supervised reply together with its prompt. A masked BOS is the
        # overlap between adjacent windows, never a target of the previous one.
        output=np.full(n+1,EOS|MASK,dtype='<u2')
        pending=self.state['spill']
        for start in range(0,n,self.context):
            pos=start
            while pos<start+self.context:
                if not pending:
                    pending=self.pick()
                if len(pending)>start+self.context-pos:
                    break
                output[pos:pos+len(pending)]=pending
                pos+=len(pending)
                pending=[]
        output[-1]=BOS|MASK
        self.state['spill']=pending
        return output


class Buffer:
    """Bounded RAM prefetch. Only consumer progress and the matching ledger prefix are committed."""
    def __init__(self,mix,cursor=None,rows_per=256,ahead=2):
        if min(rows_per,ahead)<1:
            raise ValueError('invalid queue size')
        self.mix,self.rows=mix,rows_per
        self.ready=queue.Queue(ahead)
        self.stop=threading.Event()
        self.cursor=copy.deepcopy(cursor) if cursor else dict(source=mix.snapshot(),offset=0,index=0)
        if not 0<=self.cursor['offset']<rows_per*mix.context:
            raise ValueError('cursor outside a shard')
        self.first_index=self.cursor['index']
        self.current=None
        self.last_take=0
        self.worker=threading.Thread(target=self._produce,daemon=True)
        self.worker.start()

    def _put(self,item):
        while not self.stop.is_set():
            try:
                self.ready.put(item,timeout=.2)
                return
            except queue.Full:
                pass

    def _produce(self):
        try:
            index=self.first_index
            while not self.stop.is_set():
                before=self.mix.snapshot()
                data=self.mix.fill(self.rows*self.mix.context)
                after=self.mix.snapshot()
                self._put((index,before,after,data))
                index+=1
        except BaseException as exc:
            self._put(exc)

    def next(self,count,timeout=300,limit=None):
        c=self.mix.context
        if self.current is None:
            value=self.ready.get(timeout=timeout)
            if isinstance(value,BaseException):
                raise value
            index,before,self.end_state,self.current=value
            if index!=self.cursor['index'] or before!=self.cursor['source']:
                raise RuntimeError('prefetch sequence diverged from committed cursor')
        start=self.cursor['offset']
        take=min(count*c,self.rows*c-start,limit if limit is not None else count*c)
        if take<1:
            raise ValueError('empty batch requested')
        self.last_take=take
        a=self.current[start:start+take+1]
        if take%c:
            a=np.pad(a,(0,c-take%c),constant_values=EOS|MASK)
        batch=np.lib.stride_tricks.sliding_window_view(a,c+1)[::c].copy()
        self.cursor['offset']+=take
        if self.cursor['offset']==self.rows*c:
            self.cursor=dict(source=self.end_state,offset=0,index=self.cursor['index']+1)
            self.current=None
        return batch

    def checkpoint(self):
        pos=copy.deepcopy(self.cursor)
        n=16*pos['source']['nseen']
        return pos,bytes(self.mix.ledger[:n])

    def close(self):
        self.stop.set()
        self.worker.join(timeout=2.)
        if not self.worker.is_alive():self.mix.close()

    def __enter__(self):return self
    def __exit__(self,*args):self.close()
