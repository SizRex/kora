"""Local by default. Opt in to one existing idle GPU. No VM lifecycle operations."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import tempfile
import time
import uuid
import zipfile

HERE=Path(__file__).resolve().parent
PAYLOAD=('kora_model.py','kora_data.py','kora_train.py','kora_eval.py',
         'kora_chat.py','kora_sandbox.py','hf_manifest.json')
CHECK=HERE/'check_kora_cpu.py'
OPERATIONS=frozenset(('status','upload','exec','download'))
HEARTBEAT_SECONDS=300
HEARTBEAT_RETRY=30
FINAL_RETRIES=4
OUT=frozenset(('state.json','progress.json','checkpoint.json','eval.json','pretrain/config.json',
               'sft/config.json','pretrain/progress.json','sft/progress.json','speed_probe.json','source_probe.json'))
TASKS=('arc_easy','arc_challenge','hella','piqa','boolq','lambada','wiki','human','mbpp','speed')
MAX_ARCHIVE=16*1024**2


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def source_sha():
    h=hashlib.sha256()
    for name in PAYLOAD:
        h.update(name.encode())
        h.update(bytes.fromhex(digest(HERE/name)))
    return h.hexdigest()


def write_bundle(file):
    with zipfile.ZipFile(file,'w',zipfile.ZIP_DEFLATED) as z:
        for name in PAYLOAD:
            z.write(HERE/name,name)


# The notebook only unpacks a verified allowlist and starts a detached supervisor.
LAUNCH=r"""
def launch_kora(options,worker):
    import hashlib,json,subprocess,sys,zipfile
    from pathlib import Path
    root=Path('/content')/('kora150m_'+options['tag'])
    archive=root.with_suffix('.zip')
    if hashlib.sha256(archive.read_bytes()).hexdigest()!=options['archive_sha']:
        raise RuntimeError('payload checksum')
    with zipfile.ZipFile(archive) as z:
        if z.namelist()!=options['payload'] or z.testzip():
            raise RuntimeError('payload inventory')
        root.mkdir(exist_ok=False)
        h=hashlib.sha256()
        for name in options['payload']:
            if Path(name).name!=name:
                raise RuntimeError('not a flat payload')
            content=z.read(name)
            h.update(name.encode())
            h.update(hashlib.sha256(content).digest())
            (root/name).write_bytes(content)
        if h.hexdigest()!=options['source_sha']:
            raise RuntimeError('source identity')
    (root/'run.json').write_text(json.dumps(options),encoding='utf8')
    runner=root/'supervisor.py'
    runner.write_text(worker,encoding='utf8')
    with (root/'supervisor.log').open('wb') as log:
        subprocess.Popen([sys.executable,'-B','-u',str(runner)],cwd='/content',
                         stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,
                         start_new_session=True,close_fds=True)
    print('KORA_LAUNCHED_'+options['tag'],flush=True)
launch_kora(__OPTIONS__, __WORKER__)
"""


SUPERVISOR=r"""
import ctypes,hashlib,importlib.util,json,os,subprocess,sys,time,zipfile
from pathlib import Path
root=Path(__file__).resolve().parent
options=json.loads((root/'run.json').read_text(encoding='utf8'))
tag=options['tag']
art=root/'artifacts'
art.mkdir(exist_ok=True)
start=time.monotonic()
log_path=root/'worker.log'
def read_json(name):
    path=art/name
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding='utf8'))
def snapshot(final=False):
    dest=root/('compact.zip' if final else 'progress.zip')
    tmp=dest.with_suffix('.tmp')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        z.write(root/'state.json','state.json')
        for name in options['reports']:
            if name=='state.json':
                continue
            f=art/name
            if f.is_file():
                z.write(f,name)
    tmp.replace(dest)
def emit(status,stage,**extra):
    progress=read_json('progress.json')
    checkpoint=read_json('checkpoint.json')
    tail=''
    if log_path.exists():
        with log_path.open('rb') as f:
            f.seek(max(0,log_path.stat().st_size-4096))
            lines=f.read().decode('utf8','replace').strip().splitlines()
            if lines:
                tail=lines[-1][:1500]
    state=dict(tag=tag,status=status,stage=stage,source_sha=options['source_sha'],
               seconds=round(time.monotonic()-start,2),last_line=tail,progress=progress,
               checkpoint=checkpoint,workflow=options['workflow'],**extra)
    tmp=root/'state.tmp'
    tmp.write_text(json.dumps(state,ensure_ascii=False,allow_nan=False),encoding='utf8')
    tmp.replace(root/'state.json')
    try:
        snapshot()
    except Exception as exc:
        print('optional snapshot error',type(exc).__name__,flush=True)
    if status in ('complete','paused'):
        snapshot(True)
def expired():
    marker=root/'cancel.request'
    return ((options['timeout']>0 and time.monotonic()-start>=options['timeout'])
            or (marker.is_file() and marker.read_text(encoding='utf8').strip()==tag))
def run_child(command,stage):
    training=stage in ('pretrain','sft')
    with log_path.open('ab') as log:
        child=subprocess.Popen(command,cwd='/content',stdin=subprocess.DEVNULL,stdout=log,
                               stderr=subprocess.STDOUT)
        last=-20.
        grace=None
        try:
            while child.poll() is None:
                elapsed=time.monotonic()-start
                if expired():
                    if not training:
                        raise TimeoutError('non-training job deadline')
                    if grace is None:
                        (art/'pause.request').write_text(tag,encoding='utf8')
                        grace=elapsed+900
                    if elapsed>=grace:
                        raise TimeoutError('checkpoint grace expired')
                if elapsed-last>=15:
                    emit('running',stage,pid=child.pid,pause_requested=grace is not None)
                    last=elapsed
                time.sleep(2)
            if child.returncode:
                raise RuntimeError(stage+' exited '+str(child.returncode))
        finally:
            if child.poll() is None:
                child.terminate()
                try:child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait(timeout=10)
    if training:
        result=read_json('progress.json')
        if result.get('stage')!=stage or result.get('status') not in ('complete','paused'):
            raise RuntimeError('missing stage result')
        manifest=read_json('checkpoint.json')
        if not manifest.get('final') or manifest.get('stage')!=stage or not manifest.get('sync_dir'):
            raise RuntimeError('no final checkpoint mirror')
        for name in ('latest.pt','tokenizer.json','config.json','model_bf16.pt'):
            if not (art/stage/name).is_file():
                raise RuntimeError('missing '+name)
        return result['status']
    return 'complete'
def work():
    if root!=Path('/content')/('kora150m_'+tag):
        raise RuntimeError('wrong work directory')
    emit('running','preflight')
    missing=[p for p in ('numpy','tokenizers','pyarrow','requests') if importlib.util.find_spec(p) is None]
    if missing:
        run_child([sys.executable,'-m','pip','install','-q','--disable-pip-version-check',*missing],'dependencies')
    if set(options['tasks'])&{'human','mbpp'}:
        try:
            ctypes.CDLL('libseccomp.so.2')
        except OSError:
            run_child(['apt-get','update','-qq'],'seccomp-index')
            run_child(['apt-get','install','-y','-qq','libseccomp2'],'seccomp')
        run_child([sys.executable,'-B',str(root/'kora_sandbox.py'),'--self-test'],'sandbox-preflight')
    for job in options['jobs']:
        stage=job['stage']
        if expired():
            raise TimeoutError('deadline before '+stage)
        command=[sys.executable,'-B','-u',str(root/job['script']),*job['argv']]
        result=run_child(command,stage)
        if result=='paused':
            emit('paused',stage)
            return
        if stage=='probe':
            if read_json('progress.json').get('status')!='complete':raise RuntimeError('probe did not finish')
            for flag,path in [('--probe-speed','speed_probe.json'),('--probe-sources','source_probe.json')]:
                if flag in job['argv'] and not read_json(path):raise RuntimeError('missing '+path)
        if stage=='eval' and set(read_json('eval.json').get('tasks',{}))!=set(options['tasks']):
            raise RuntimeError('incomplete evaluation')
    emit('complete',options['jobs'][-1]['stage'])
try:
    work()
except BaseException as exc:
    emit('timeout' if isinstance(exc,TimeoutError) else 'error','failed',error=type(exc).__name__+': '+str(exc)[:260])
    raise
"""

def command(args):
    def call(op, *parts, timeout):
        if op not in OPERATIONS:
            raise ValueError('operation outside the existing-session allowlist')
        cli = str(Path.home()/'.local/bin/colab.cmd') if os.name == 'nt' else 'colab'
        cmd = [cli, '--config', args.config, op, '-s', args.session, *parts]
        result = subprocess.run(cmd, timeout=timeout, capture_output=True, encoding='utf8', errors='replace',
                                shell=False)
        if result.returncode:
            raise RuntimeError(f'{op} failed ({result.returncode})')
        return result.stdout+'\n'+result.stderr
    return call


def idle(text):
    ready = re.search(r'\bStatus:\s*(READY|IDLE)\b', text, re.I)
    hardware = re.search(r'(?:^|\s)gpu-(?:g4|a100|l4)(?=[\s|_-]|$)|'
                         r'\bHardware:[^|\n]*\b(?:G4|A100|L4|RTX[ -]+PRO[ -]+6000)\b', text, re.I)
    return bool(ready and hardware)



def remote_path(value):
    p=PurePosixPath(value)
    if (not p.is_absolute() or len(p.parts)<3 or p.parts[1]!='content' or '..' in p.parts
            or any(ord(c)<32 for c in value)):
        raise argparse.ArgumentTypeError('expected a path below /content')
    return str(p)


def options(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--execute',action='store_true')
    p.add_argument('--config',required=True)
    p.add_argument('-s','--session',required=True)
    p.add_argument('--keep-forever',action='store_true',default=True,help='always enabled')
    p.add_argument('--resume',help='reconnect to a running or completed task without launching')
    p.add_argument('--resume-checkpoint',type=remote_path,help='initialize a new monitored job from latest.pt')
    p.add_argument('--stage',choices=('pretrain','sft','both','eval'))
    p.add_argument('--init',type=remote_path,help='pretraining export for a new SFT job')
    p.add_argument('--weights',type=remote_path,help='export for evaluation only')
    p.add_argument('--tokenizer',type=remote_path)
    p.add_argument('--sync-dir',type=remote_path,default='/content/drive/MyDrive/Kora-150M')
    p.add_argument('--probe-speed',action='store_true')
    p.add_argument('--probe-sources',action='store_true')
    p.add_argument('--probe-warmup',type=int,default=20)
    p.add_argument('--probe-steps',type=int,default=40)
    p.add_argument('--probe-compile',choices=('both','on','off'),default='both')
    p.add_argument('--probe-chunks',type=int,nargs='+',choices=(512,1024,2048),default=[1024,2048])
    p.add_argument('--probe-batches',type=int,nargs='+',default=[4,8,12,16])
    p.add_argument('--attn',choices=('auto','flex','sdpa'))
    p.add_argument('--ce-chunk',type=int,choices=(512,1024,2048))
    p.add_argument('--z-loss',type=float)
    p.add_argument('--warmup-tokens',type=int)
    p.add_argument('--plateau-snapshots',type=int,nargs='+')
    p.add_argument('--val-every-tokens',type=int,default=250000000)
    p.add_argument('--freeze-sem-bias-frac',type=float)
    p.add_argument('--mtp-decay-weight',type=float)
    p.add_argument('--anneal-base-anchor',type=float)
    p.add_argument('--sft-base-anchor',type=float)
    p.add_argument('--sft-mtp-weight',type=float)
    p.add_argument('--force-reextend',action='store_true')
    p.add_argument('--fork-decay',action='store_true')
    p.add_argument('--target-tokens',type=int)
    p.add_argument('--sft-target-tokens',type=int)
    p.add_argument('--sft-lr',type=float)
    p.add_argument('--sft-config',choices=('blend','talk','reason','math','oss','education','openmath'))
    p.add_argument('--micro-batch',type=int)
    p.add_argument('--grad-accum',type=int)
    p.add_argument('--shard-rows',type=int)
    p.add_argument('--ahead',type=int,default=2)
    p.add_argument('--tok-mib','--tokenizer-mib',dest='tokenizer_mib',type=int,default=256)
    p.add_argument('--checkpoint-seconds',type=int,default=900)
    p.add_argument('--save-every-steps',type=int,default=0)
    p.add_argument('--lr',type=float)
    p.add_argument('--decay-frac',type=float)
    p.add_argument('--seed',type=int)
    p.add_argument('--extend',action='store_true')
    p.add_argument('--semantic',choices=('independent','shared','none'))
    p.add_argument('--copydoc',choices=('single','dual','none'))
    p.add_argument('--optimizer',choices=('adamw','muon'))
    for name in ('static-engram','depth-route','witness','confidence-guard','mtp','compile'):
        p.add_argument('--'+name,action=argparse.BooleanOptionalAction,default=None)
    p.add_argument('--base-anchor',type=float)
    p.add_argument('--mtp-weight',type=float)
    p.add_argument('--evaluate',action='store_true')
    p.add_argument('--tasks',nargs='+',choices=TASKS)
    p.add_argument('--eval-batch',type=int,default=4)
    p.add_argument('--eval-chat',action='store_true')
    p.add_argument('--spec',action='store_true',help='speculative greedy code generation')
    p.add_argument('--timeout-sec',type=int,default=0,help='deadline for this job only')
    p.add_argument('--poll-sec',type=int,default=30)
    p.add_argument('--progress-sec',type=int,default=240)
    args=p.parse_args(argv)
    if args.force_reextend:args.extend=True
    if args.fork_decay and (not args.resume_checkpoint or not args.target_tokens or args.extend):
        p.error('--fork-decay requires a plateau --resume-checkpoint and --target-tokens')
    if (args.probe_speed or args.probe_sources) and any((args.stage not in (None,'pretrain'),args.resume,
            args.resume_checkpoint,args.init,args.tasks,args.evaluate,args.weights)):
        p.error('probes are standalone jobs')
    if min(args.probe_steps,*args.probe_batches)<1 or min(args.probe_warmup,args.val_every_tokens)<0:
        p.error('invalid probe or validation settings')
    if args.stage is None:
        parent=PurePosixPath(args.resume_checkpoint).parent.name if args.resume_checkpoint else ''
        args.stage='sft' if args.init or parent=='sft' else 'eval' if args.weights else 'pretrain'
    if not re.fullmatch(r'[a-zA-Z0-9_.-]+',args.session) or re.search(r'[\r\n"&|<>^%]',args.config):
        p.error('invalid config or session')
    if args.resume:
        if not re.fullmatch('[a-zA-Z0-9_-]{1,64}',args.resume) or args.resume_checkpoint:
            p.error('invalid --resume or conflicting --resume-checkpoint')
    else:
        if args.stage=='eval' and not args.weights:
            p.error('eval requires --weights')
        if args.weights and args.stage!='eval':
            p.error('--weights is for --stage eval, use --init for SFT')
        if args.stage=='sft' and not (args.init or args.resume_checkpoint):
            p.error('sft needs --init or --resume-checkpoint')
        if args.init and (args.resume_checkpoint or args.stage!='sft'):
            p.error('use --init only for new SFT')
        if args.stage=='both' and args.resume_checkpoint and PurePosixPath(args.resume_checkpoint).parent.name=='sft':
            p.error('resume an SFT checkpoint with --stage sft')
        if args.extend and not args.resume_checkpoint:
            p.error('--extend requires --resume-checkpoint')
        if args.resume_checkpoint and args.stage=='eval':
            p.error('evaluation requires --weights')
        if args.spec and args.mtp is False:
            p.error('--spec needs MTP')
    if min(args.poll_sec,args.progress_sec,args.checkpoint_seconds,args.tokenizer_mib,args.ahead,args.eval_batch)<1:
        p.error('nonpositive size or interval')
    if min(args.timeout_sec,args.save_every_steps)<0:
        p.error('negative interval')
    for field in ('target_tokens','sft_target_tokens','micro_batch','grad_accum','shard_rows'):
        v=getattr(args,field)
        if v is not None and v<1:p.error('invalid '+field)
    if args.shard_rows and args.micro_batch and args.shard_rows%args.micro_batch:
        p.error('shard size must be a multiple of microbatch')
    if args.seed is not None and not 0<=args.seed<2**63:
        p.error('invalid seed')
    for field in ('lr','sft_lr','decay_frac'):
        v=getattr(args,field)
        if v is not None and not 0<v<(0.97 if field=='decay_frac' else 1.):
            p.error('invalid '+field)
    for v in (args.base_anchor,args.mtp_weight,args.z_loss,args.mtp_decay_weight,args.freeze_sem_bias_frac,
              args.anneal_base_anchor,args.sft_base_anchor,args.sft_mtp_weight):
        if v is not None and not 0<=v<=1:p.error('invalid regularization')
    args.tasks=list(dict.fromkeys(args.tasks or (TASKS if args.evaluate or args.stage=='eval' else [])))
    return args


def job_plan(args,tag):
    remote='/content/kora150m_'+tag
    save=remote+'/artifacts'
    mirror=args.sync_dir.rstrip('/')+'/'+tag
    stages=['pretrain','sft'] if args.stage=='both' else [] if args.stage=='eval' else [args.stage]
    jobs=[]
    for stage in stages:
        fresh_sft=stage=='sft' and args.stage=='both'
        argv=['--stage',stage,'--save-dir',save,'--sync-dir',mirror]
        for name in ('static_engram','depth_route','witness','confidence_guard','mtp','compile'):
            value=getattr(args,name)
            if value is not None:
                argv.append(('--' if value else '--no-')+name.replace('_','-'))
        for name in ('semantic','copydoc','optimizer','base_anchor','mtp_weight','seed','sft_config',
                     'micro_batch','grad_accum','shard_rows','ahead','tokenizer_mib','decay_frac',
                     'checkpoint_seconds','save_every_steps','val_every_tokens','attn','ce_chunk','z_loss',
                     'warmup_tokens','freeze_sem_bias_frac','mtp_decay_weight','anneal_base_anchor'):
            if fresh_sft and name in ('base_anchor','mtp_weight','warmup_tokens'):continue
            v=getattr(args,name)
            if v is not None:argv.extend(['--'+name.replace('_','-'),str(v)])
        if stage=='pretrain' and args.plateau_snapshots:
            argv+=['--plateau-snapshots',*map(str,args.plateau_snapshots)]
        if stage=='sft':
            if args.sft_base_anchor is not None:argv+=['--base-anchor',str(args.sft_base_anchor)]
            if args.sft_mtp_weight is not None:argv+=['--mtp-weight',str(args.sft_mtp_weight)]
        target=args.sft_target_tokens if fresh_sft else args.target_tokens
        lr=args.sft_lr if fresh_sft else args.lr
        if stage=='sft' and args.sft_target_tokens is not None:target=args.sft_target_tokens
        if stage=='sft' and args.sft_lr is not None:lr=args.sft_lr
        if target is not None:argv.extend(['--target-tokens',str(target)])
        if lr is not None:argv.extend(['--lr',str(lr)])
        if fresh_sft:
            argv.extend(['--init',save+'/pretrain/model_bf16.pt'])
        else:
            if args.resume_checkpoint:argv.extend(['--resume',args.resume_checkpoint])
            if args.extend:argv.append('--extend')
            if args.force_reextend:argv.append('--force-reextend')
            if args.fork_decay:argv.append('--fork-decay')
            if args.init:argv.extend(['--init',args.init])
            if args.tokenizer:argv.extend(['--tokenizer',args.tokenizer])
        if args.probe_sources:argv+=['--probe-sources']
        if args.probe_speed:
            argv+=['--probe-speed','--probe-warmup',str(args.probe_warmup),'--probe-steps',str(args.probe_steps),
                   '--probe-compile',args.probe_compile,'--probe-chunks',*map(str,args.probe_chunks),
                   '--probe-batches',*map(str,args.probe_batches)]
        jobs.append(dict(stage='probe' if args.probe_sources or args.probe_speed else stage,script='kora_train.py',argv=argv))
    if args.tasks:
        weights=save+'/'+stages[-1]+'/model_bf16.pt' if stages else args.weights
        tok=str(PurePosixPath(weights).with_name('tokenizer.json')) if stages or not args.tokenizer else args.tokenizer
        argv=['--weights',weights,'--tokenizer',tok,'--out',save+'/eval.json',
              '--batch',str(args.eval_batch),'--tasks',*args.tasks]
        if args.eval_chat or (stages and stages[-1]=='sft'):argv.append('--chat')
        if args.spec:argv.append('--spec')
        jobs.append(dict(stage='eval',script='kora_eval.py',argv=argv))
    return jobs


def validate_zip(path,final,args,tag):
    if path.stat().st_size>MAX_ARCHIVE:raise ValueError('archive too large')
    with zipfile.ZipFile(path) as z:
        names=set(z.namelist())
        if len(names)!=len(z.namelist()) or not names<=OUT or 'state.json' not in names:
            raise ValueError('unexpected archive members')
        if sum(i.file_size for i in z.infolist())>MAX_ARCHIVE or z.testzip():
            raise ValueError('invalid archive')
        state=json.loads(z.read('state.json'))
        if state.get('tag')!=tag or state.get('source_sha')!=source_sha():
            raise ValueError('stale result')
        if not final:return
        if state.get('status') not in ('complete','paused'):
            raise ValueError('no final result yet')
        workflow=state.get('workflow',[])
        if state['status']=='complete' and 'eval' in workflow and 'eval.json' not in names:
            raise ValueError('missing evaluation')
        if 'probe' in workflow:
            if not {'source_probe.json','speed_probe.json'}&names:raise ValueError('missing probe results')
            if state.get('progress',{}).get('status')!='complete':raise ValueError('unfinished probe')
        if any(k in workflow for k in ('pretrain','sft')):
            if not {'checkpoint.json','progress.json'}<=names:raise ValueError('missing checkpoint status')
            cp=json.loads(z.read('checkpoint.json'))
            if not cp.get('final') or not cp.get('sync_dir') or not cp.get('bytes'):
                raise ValueError('incomplete checkpoint')


def fetch(call,remote,dest,final,args,tag):
    tmp=dest.with_suffix('.part.zip')
    tmp.unlink(missing_ok=True)
    try:
        call('download',remote+'/'+dest.name,str(tmp),timeout=90 if final else 25)
        validate_zip(tmp,final,args,tag)
        tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)


def read_state(call, remote, root, tag, *, kernel=False):
    """Read actual supervisor state via the kernel on the five-minute health check."""
    tmp = root/'state.part.json'
    tmp.unlink(missing_ok=True)
    try:
        if kernel:
            marker = 'KORA_HEARTBEAT_'+tag+' '
            # A read-only query for this job's progress. Never launches another worker.
            code = ("from pathlib import Path as _m150_status_path\n"
                    f"print({marker!r} + _m150_status_path({remote+'/state.json'!r}).read_text(encoding='utf8'), flush=True)\n"
                    "del _m150_status_path\n")
            with tempfile.TemporaryDirectory(dir=root) as folder:
                probe = Path(folder)/'kernel_status.py'
                probe.write_text(code,encoding='utf8')
                reply = call('exec','-f',str(probe),'--timeout','20',timeout=30)
            if marker not in reply:
                raise RuntimeError('missing kernel heartbeat')
            body = reply.rsplit(marker,1)[1].lstrip()
            state,_ = json.JSONDecoder().raw_decode(body)
            tmp.write_text(json.dumps(state,ensure_ascii=False),encoding='utf8')
        else:
            call('download', remote+'/state.json', str(tmp), timeout=20)
        if tmp.stat().st_size > 64*1024:
            raise ValueError('state too large')
        state = json.loads(tmp.read_text(encoding='utf8'))
        if (state.get('tag')!=tag or state.get('source_sha')!=source_sha()
                or state.get('status') not in ('running','complete','paused','error','timeout')
                or not isinstance(state.get('workflow'),list) or not state['workflow']
                or any(k not in ('pretrain','sft','eval','probe') for k in state['workflow'])):
            raise ValueError('incompatible job state')
        tmp.replace(root/'state.json')
        return state
    finally:
        tmp.unlink(missing_ok=True)



def drive(args, call, root, clock=time.monotonic, sleep=time.sleep, tag=None):
    if args.keep_forever is not True:
        raise ValueError('keeping the assigned VM is mandatory')
    tag = args.resume or tag or uuid.uuid4().hex[:12]
    if not re.fullmatch('[a-zA-Z0-9_-]{1,64}', tag):
        raise ValueError('invalid run ID')
    root.mkdir(exist_ok=True)
    remote = '/content/kora150m_'+tag
    start = clock()
    deadline = start+args.timeout_sec if args.timeout_sec else None
    resume = bool(args.resume)
    attached = False

    def record(event, **extra):
        line = json.dumps(dict(event=event, run_id=tag, seconds=round(clock()-start, 2), **extra),
                          ensure_ascii=False)
        print(line, flush=True)
        with (root/'events.jsonl').open('a', encoding='utf8') as f:
            f.write(line+'\n')

    def snapshot():
        try:
            fetch(call, remote, root/'progress.zip', False, args, tag)
            record('progress')
        except Exception as exc:
            record('progress_download_error', error=str(exc)[:200])

    def cancel_job():
        # The supervisor checks both the per-run directory and marker content, then
        # terminates only its own subprocess. No process-name search and no VM action.
        try:
            marker = root/'cancel.request'
            marker.write_text(tag, encoding='utf8')
            call('upload', str(marker), remote+'/cancel.request', timeout=15)
            record('job_cancel_requested')
        except Exception as exc:
            record('job_cancel_unconfirmed', error=str(exc)[:180])

    record('resume' if resume else 'start', kept=True, billing_continues=True, timeout=args.timeout_sec)
    workflow=None
    if not resume:
        if not idle(call('status',timeout=20)):
            raise RuntimeError('choose an existing idle G4, A100 or L4')
        jobs=job_plan(args,tag)
        workflow=[job['stage'] for job in jobs]
        with tempfile.TemporaryDirectory(dir=root) as temp:
            package=Path(temp)/'source.zip'
            write_bundle(package)
            archive_sha=digest(package)
            call('upload',str(package),remote+'.zip',timeout=45)
        options_remote=dict(tag=tag,source_sha=source_sha(),archive_sha=archive_sha,payload=list(PAYLOAD),
                            jobs=jobs,workflow=workflow,timeout=args.timeout_sec,tasks=args.tasks,reports=sorted(OUT))
        code = LAUNCH.replace('__OPTIONS__', repr(options_remote)).replace('__WORKER__', repr(SUPERVISOR))
        with tempfile.TemporaryDirectory(dir=root) as directory:
            launcher = Path(directory)/'launch.py'
            launcher.write_text(code, encoding='utf8')
            try:
                text = call('exec', '-f', str(launcher), '--timeout', '60', timeout=80)
                if 'KORA_LAUNCHED_'+tag not in text:
                    raise RuntimeError('missing launch acknowledgement')
            except Exception as exc:
                # A timed-out transport may have executed the code already. Poll, never relaunch.
                record('launch_unconfirmed', error=str(exc)[:180])
    failures = 0
    next_progress = clock()+args.progress_sec
    next_heartbeat = clock()+HEARTBEAT_SECONDS
    retry_at = 0.
    active = False
    try:
        while True:
            if deadline is not None and clock() >= deadline:
                cancel_job()
                snapshot()
                raise TimeoutError('job deadline, assigned VM retained')
            try:
                state = None
                if active and clock() >= max(next_heartbeat,retry_at):
                    try:
                        state = read_state(call,remote,root,tag,kernel=True)
                        record('kernel_heartbeat', remote_status=state['status'],
                               elapsed=state.get('seconds'), stage=state.get('stage'))
                        while next_heartbeat <= clock():
                            next_heartbeat += HEARTBEAT_SECONDS
                        retry_at = 0.
                    except Exception as exc:
                        retry_at = clock()+HEARTBEAT_RETRY
                        record('kernel_heartbeat_error',error=str(exc)[:180],retry_in=HEARTBEAT_RETRY)
                if state is None:
                    state = read_state(call, remote, root, tag)
            except Exception as exc:
                failures += 1
                record('state_download_error', attempt=failures, error=str(exc)[:180])
                if failures >= 8:
                    raise RuntimeError('state unavailable, reconnect using --resume '+tag) from exc
                delay = min(args.poll_sec, 2**failures)
                if active:
                    delay = min(delay,max(0.,max(next_heartbeat,retry_at)-clock()))
                if deadline is not None:
                    delay = min(delay,max(0.,deadline-clock()))
                sleep(delay)
                continue
            failures = 0
            if resume and not attached:
                workflow=state['workflow']
                attached=True
                record('attached',workflow=workflow)
            if workflow!=state['workflow']:
                raise RuntimeError('job workflow changed')
            record('remote', remote_status=state['status'], elapsed=state.get('seconds'),
                   stage=state.get('stage'),latest=state.get('last_line',''),
                   progress=state.get('progress',{}),checkpoint=state.get('checkpoint',{}))
            if state['status'] in ('complete','paused'):
                break
            if state['status'] in ('timeout', 'error'):
                snapshot()
                kind = TimeoutError if state['status'] == 'timeout' else RuntimeError
                raise kind(state.get('error', 'remote task failed'))
            active = True
            due = max(next_heartbeat, retry_at)
            # Never start a potentially slow optional snapshot immediately before a kernel read.
            if clock() >= next_progress and due-clock() > 25:
                snapshot()
                next_progress = clock()+args.progress_sec
            delay = min(args.poll_sec, max(0., due-clock()))
            if deadline is not None:
                delay = min(delay, max(0., deadline-clock()))
            sleep(delay)
    except KeyboardInterrupt:
        record('monitor_interrupted', hint='training may still be running, use --resume '+tag)
        raise
    for attempt in range(1, FINAL_RETRIES+2):
        try:
            fetch(call, remote, root/'compact.zip', True, args, tag)
            break
        except Exception as exc:
            record('compact_download_error', attempt=attempt, error=str(exc)[:180])
            if attempt > FINAL_RETRIES:
                raise
            sleep(min(30, 2**attempt))
    record(state['status'], kept=True, billing_continues=True, compact_sha=digest(root/'compact.zip'))
    return root/'compact.zip'



def check_audit():
    report=json.loads((HERE/'audit.json').read_text(encoding='utf8'))
    names=(*PAYLOAD,CHECK.name,Path(__file__).name)
    if report['status']!='PASS' or any(report['sources'].get(k)!=digest(HERE/k) for k in names):
        raise RuntimeError('run the offline CPU audit on this exact source version')


def main(argv=None):
    args=options(argv)
    if not args.execute:
        print('Offline mode. No runtime contacted. The assigned VM is always retained.')
        return
    check_audit()
    tag=args.resume or uuid.uuid4().hex[:12]
    return drive(args,command(args),HERE/('run_'+tag),tag=tag)


if __name__=='__main__':
    main()
