"""Pass@1 subprocess runner. Only the embedded synthetic fixtures run on non-Linux.
Generated candidates require a disposable Linux environment plus seccomp.
"""
import ast
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

FIXTURES=[('def inc(x): return x+1','assert inc(2)==3'),
          ('def inc(x): return x-1','assert inc(2)==3'),
          ('def inc(x):\n while True: pass','assert inc(2)==3')]
ALLOWED={'math','itertools','collections','functools','operator','typing','heapq',
         're','bisect','string','statistics','fractions','decimal','copy','random',
         'datetime','array','cmath','numbers','sys'}
# sys is intentionally not exposed to candidate code.
ALLOWED.discard('sys')


def safe_source(source):
    if not isinstance(source,str) or len(source)>60000: return False
    try:
        tree=ast.parse(source)
    except (ValueError,SyntaxError,RecursionError): return False
    for a in ast.walk(tree):
        if isinstance(a,ast.Import) and any(v.name not in ALLOWED for v in a.names):return False
        if isinstance(a,ast.ImportFrom) and (a.module not in ALLOWED or a.level):return False
        if isinstance(a,ast.Attribute) and a.attr.startswith('__'): return False
        if isinstance(a,ast.Name) and (a.id.startswith('__') or a.id in {
                'eval','exec','compile','help','open','input','breakpoint','exit','quit',
                'globals','locals','vars','getattr','setattr','delattr'}):return False
    return True


ALLOW_SYSCALLS=('read','write','close','fstat','lseek','brk','mmap','mremap','munmap','mprotect',
                'madvise','futex','rt_sigreturn','rt_sigprocmask','rt_sigaction','sigaltstack',
                'clock_gettime','gettimeofday','getpid','gettid','getrandom','exit','exit_group')


def restrict_linux():
    import resource, ctypes
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    resource.setrlimit(resource.RLIMIT_FSIZE,(0,0))
    resource.setrlimit(resource.RLIMIT_AS,(384<<20,384<<20))
    resource.setrlimit(resource.RLIMIT_CPU,(4,4))
    resource.setrlimit(resource.RLIMIT_NPROC,(0,0))
    resource.setrlimit(resource.RLIMIT_STACK,(8<<20,8<<20))
    if os.getuid()==0:
        os.setgroups([])
        os.setgid(65534)
        os.setuid(65534)
    libc=ctypes.CDLL(None)
    if libc.prctl(38,1,0,0,0)!=0: raise RuntimeError('no_new_privs unavailable')
    lib=ctypes.CDLL('libseccomp.so.2')
    lib.seccomp_init.restype=ctypes.c_void_p
    lib.seccomp_init.argtypes=[ctypes.c_uint32]
    lib.seccomp_syscall_resolve_name.argtypes=[ctypes.c_char_p]
    lib.seccomp_rule_add.argtypes=[ctypes.c_void_p,ctypes.c_uint32,ctypes.c_int,ctypes.c_uint]
    lib.seccomp_load.argtypes=[ctypes.c_void_p]
    ctx=lib.seccomp_init(0x80000000)
    if not ctx: raise RuntimeError('Cannot initialize seccomp')
    for name in ALLOW_SYSCALLS:
        nr=lib.seccomp_syscall_resolve_name(name.encode())
        if nr>=0 and lib.seccomp_rule_add(ctx,0x7fff0000,nr,0)!=0: raise RuntimeError('seccomp rule error')
    resource.setrlimit(resource.RLIMIT_NOFILE,(3,3))
    if lib.seccomp_load(ctx)!=0: raise RuntimeError('Cannot enforce seccomp')


def child():
    import builtins, importlib
    code,tests,fixture=json.loads(sys.stdin.buffer.read())
    if fixture and (code,tests) not in FIXTURES: os._exit(90)
    if not isinstance(tests,str) or len(tests)>200000: os._exit(4)
    if not safe_source(code): os._exit(4)
    for name in ALLOWED: importlib.import_module(name)
    try:
        candidate=compile(code,'<answer>','exec')
        suite=compile(tests,'<tests>','exec')
    except BaseException: os._exit(3)
    allowed={k:v for k,v in vars(builtins).items() if k not in
             {'open','input','help','exec','eval','compile','globals','locals','vars','breakpoint'}}
    def restricted_import(name,globals=None,locals=None,fromlist=(),level=0):
        if level or name not in ALLOWED: raise ImportError(name)
        return builtins.__import__(name,globals,locals,fromlist,level)
    allowed['__import__']=restricted_import
    ns={'__builtins__':allowed,'__name__':'candidate'}
    if sys.platform.startswith('linux'):
        try: restrict_linux()
        except BaseException: os._exit(90)
    elif not fixture:
        os._exit(90)
    try:
        exec(candidate,ns)
        exec(suite,ns)
    except BaseException: os._exit(3)
    os._exit(0)


def judge(code,tests,timeout=2.5,*,synthetic=False):
    if synthetic and (code,tests) not in FIXTURES: raise ValueError('Only fixed fixtures allowed')
    if not synthetic and (not sys.platform.startswith('linux') or Path.cwd()!=Path('/content')):
        raise RuntimeError('Generated code requires disposable Linux /content with seccomp')
    if not 0<timeout<=3: raise ValueError('timeout must be <= 3 s')
    start=time.monotonic()
    env={k:os.environ[k] for k in ('SYSTEMROOT','WINDIR') if k in os.environ}
    payload=json.dumps([code,tests,synthetic]).encode()
    if not synthetic and not safe_source(code):return dict(status='rejected',elapsed=0.,backend='policy')
    with tempfile.TemporaryDirectory(dir='.') as cwd:
        opts=dict(cwd=cwd,env=env,close_fds=True,stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,
                  stderr=subprocess.DEVNULL)
        if os.name=='nt': opts['creationflags']=subprocess.CREATE_NO_WINDOW
        else: opts['start_new_session']=True
        with subprocess.Popen([sys.executable,'-I','-B','-S',str(Path(__file__).resolve()),'--child'],**opts) as p:
            try:
                p.communicate(input=payload,timeout=timeout)
                if p.returncode==90: raise RuntimeError('No verified isolation available')
                status={0:'pass',3:'fail',4:'rejected'}.get(p.returncode,'killed')
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
                status='timeout'
    return dict(status=status,elapsed=time.monotonic()-start,
                backend='linux-seccomp' if sys.platform.startswith('linux') else 'fixed-fixtures-only')


def self_test():
    results=[judge(code,tests,timeout=1.5 if i==2 else 2.5,synthetic=True)
             for i,(code,tests) in enumerate(FIXTURES)]
    if [r['status'] for r in results]!=['pass','fail','timeout']:
        raise RuntimeError('sandbox self-test failed: '+str(results))
    return results


if __name__=='__main__':
    if sys.argv[1:]==['--child']:
        child()
    elif sys.argv[1:]==['--self-test']:
        print(json.dumps(self_test()))
    else:
        raise SystemExit('use --self-test')


