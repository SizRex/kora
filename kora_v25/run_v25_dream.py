"""Offline by default. Launches Kora v2.5 Dream Portfolio runs only on an explicitly assigned idle G4 runtime."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import tempfile
import time
import uuid
import zipfile
from pathlib import Path

import v25_arms
from v25_pilot import REUSE_RE, TAG_RE, V25_PAYLOAD, V25_REPORTS, v25_source_sha

HERE = Path(__file__).resolve().parent
OPERATIONS = frozenset(("status", "upload", "exec", "download"))
READ_PROBES = frozenset(("exists.py", "kernel_heartbeat.py"))
MAX_RETRIES = 4
PROBE_DELAY = 3
HEARTBEAT_SECONDS = 300

GPU_GUARD = r"""
def v25_gpu_idle():
    import os, subprocess
    def query(field):
        return subprocess.check_output(
            ['nvidia-smi', '--query-' + field, '--format=csv,noheader,nounits'],
            text=True, timeout=6).strip()
    try:
        rows = query('gpu=name,utilization.gpu,memory.used').splitlines()
        if len(rows) != 1:
            return False
        name, activity, memory = (s.strip() for s in rows[0].split(','))
        if ('RTX PRO 6000' not in name.upper() or 'BLACKWELL' not in name.upper()
                or not 0 <= int(activity) <= 5 or not 0 <= int(memory) <= 2500):
            return False
        compute_apps = [int(p.strip()) for p in query('compute-apps=pid').splitlines() if p.strip()]
        return [p for p in compute_apps if p != os.getpid()] == []
    except (ValueError, OSError, subprocess.SubprocessError):
        return False
"""

LAUNCH = (
    GPU_GUARD
    + r"""
def v25_launch(opts, worker):
    from pathlib import Path
    import hashlib, json, os, subprocess, sys, zipfile, fcntl
    if os.name != 'posix' or Path.cwd() != Path('/content'):
        raise RuntimeError('wrong runtime directory')
    root = Path('/content') / ('v25_' + opts['tag'])
    archive = root.with_suffix('.zip')
    if archive.is_symlink() or hashlib.sha256(archive.read_bytes()).hexdigest() != opts['archive_sha']:
        raise RuntimeError('payload checksum')
    with zipfile.ZipFile(archive) as z:
        if z.namelist() != opts['payload'] or z.testzip():
            raise RuntimeError('payload inventory')
        files = {}
        h = hashlib.sha256()
        for name in opts['payload']:
            if Path(name).name != name:
                raise RuntimeError('payload must be flat')
            files[name] = z.read(name)
            h.update(name.encode())
            h.update(hashlib.sha256(files[name]).digest())
        if h.hexdigest() != opts['source_sha']:
            raise RuntimeError('payload identity')
    lock = os.open('/content/.kora_v25.lock', os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not v25_gpu_idle():
            raise RuntimeError('G4 became busy before launch')
        root.mkdir(exist_ok=False)
        for name, contents in files.items():
            (root / name).write_bytes(contents)
        (root / 'run.json').write_text(json.dumps(opts), encoding='utf8')
        state = dict(tag=opts['tag'], source_sha=opts['source_sha'], models=opts['models'],
                     status='running', stage='starting', seconds=0, completed=[])
        tmp = root / 'state.tmp'
        tmp.write_text(json.dumps(state), encoding='utf8')
        tmp.replace(root / 'state.json')
        runner = root / 'supervisor.py'
        runner.write_text(worker, encoding='utf8')
        with (root / 'supervisor.log').open('wb') as log:
            subprocess.Popen([sys.executable, '-B', '-u', str(runner)], cwd='/content', stdout=log,
                             stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                             start_new_session=True, close_fds=True, pass_fds=(lock,))
    finally:
        os.close(lock)
    print('V25_LAUNCHED_' + opts['tag'], flush=True)
v25_launch(__OPTIONS__, __WORKER__)
"""
)

SUPERVISOR = r"""
from pathlib import Path
import importlib.util, json, os, subprocess, sys
root = Path(__file__).resolve().parent
opts = json.loads((root / 'run.json').read_text(encoding='utf8'))
if os.name != 'posix' or Path.cwd() != Path('/content') or root != Path('/content') / ('v25_' + opts['tag']):
    raise RuntimeError('cloud-only supervisor')
try:
    missing = [k for k in ('numpy', 'tokenizers') if importlib.util.find_spec(k) is None]
    if missing:
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--disable-pip-version-check', *missing],
                       check=True, timeout=600)
    child = [sys.executable, '-B', '-u', str(root / 'v25_pilot.py'), *opts['argv']]
    env = dict(os.environ)
    env.setdefault('TORCHINDUCTOR_FX_GRAPH_CACHE', '1')
    env.setdefault('TORCHINDUCTOR_AUTOGRAD_CACHE', '1')
    env.setdefault('TORCHINDUCTOR_CACHE_DIR', '/content/.inductor_cache')
    subprocess.run(child, check=True, env=env)
    if not (root / 'compact.zip').is_file():
        raise RuntimeError('pilot returned without compact.zip')
except BaseException as exc:
    state = json.loads((root / 'state.json').read_text(encoding='utf8'))
    if state['status'] != 'error':
        state.update(status='error', error=str(exc)[:400])
        tmp = root / 'state.tmp'
        tmp.write_text(json.dumps(state), encoding='utf8')
        tmp.replace(root / 'state.json')
    raise
"""


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_bundle(path: Path):
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for name in V25_PAYLOAD:
            z.write(HERE / name, name)


def build_pilot_argv(a, tag: str) -> list[str]:
    return [
        "--run-id", tag,
        "--models", *a.models,
        "--mib", str(a.mib),
        "--batch", str(a.batch),
        "--seed", str(a.seed),
        "--reuse-data-from", a.reuse_data_from,
        "--dispatch", a.dispatch,
        "--compile" if a.compile else "--no-compile",
        "--benchmarks" if a.benchmarks else "--no-benchmarks",
        "--turbo", a.turbo,
        *(["--preload-results", a.preload_results] if a.preload_results else []),
    ]


def idle(text: str) -> bool:
    statuses = re.findall(r"\bStatus:\s*([^\s|]+)", text, re.I)
    gpu = re.search(
        r"\bgpu-g4(?=[\s|_-]|$)|\bHardware:[^|\n]*\b(?:G4|RTX[ -]+PRO[ -]+6000)\b", text, re.I
    )
    other = re.search(r"\b(?:A100|L4|V100|T4|H100|H200|B200|P100|TPU|CPU)\b", text, re.I)
    busy = re.search(r"\b(?:busy|running|unavailable|disconnected|terminated|pending)\b", text, re.I)
    return bool(len(statuses) == 1 and statuses[0].upper() in ("READY", "IDLE") and gpu and not other and not busy)


def make_caller(a):
    cli = shutil.which("colab")
    if not cli:
        raise FileNotFoundError("colab CLI was not found on PATH")

    def call(op, *parts, timeout):
        if not a.execute or not a.keep_forever or op not in OPERATIONS:
            raise ValueError("outside existing-session allowlist")
        readonly = (op == "status" and not parts) or (
            op == "exec" and len(parts) == 4 and parts[0] == "-f" and Path(parts[1]).name in READ_PROBES
        )
        argv = [cli, "--config", a.config, op, "-s", a.session, *parts]
        for attempt in range((MAX_RETRIES if readonly else 0) + 1):
            result = subprocess.run(
                argv, timeout=timeout, capture_output=True, encoding="utf8", errors="replace", shell=False
            )
            text = result.stdout + "\n" + result.stderr
            lost = "connection was lost" in text.casefold()
            if lost and attempt < (MAX_RETRIES if readonly else 0):
                time.sleep(PROBE_DELAY)
                continue
            if result.returncode or lost:
                raise RuntimeError(f"{op} failed: {text.strip()[:240]}")
            return text
        raise RuntimeError(f"{op} exhausted retries")

    return call


def exec_script(call, root: Path, filename: str, code: str, timeout: int = 30) -> str:
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        p = Path(tmp) / filename
        p.write_text(code, encoding="utf8")
        return call("exec", "-f", str(p), "--timeout", str(timeout), timeout=timeout + 15)


def directory_absent(call, root: Path, remote: str, tag: str) -> bool:
    marker = "V25_DIR_" + tag + " "
    code = GPU_GUARD + (
        "from pathlib import Path as _p\n"
        f"if _p({remote!r}).exists():\n"
        f"    print({marker!r} + 'PRESENT', flush=True)\n"
        "else:\n"
        f"    print({marker!r} + ('ABSENT' if v25_gpu_idle() else 'BUSY'), flush=True)\n"
    )
    reply = exec_script(call, root, "exists.py", code)
    matches = [line.strip() for line in reply.splitlines() if line.strip().startswith(marker)]
    if matches == [marker + "ABSENT"]:
        return True
    if matches == [marker + "BUSY"]:
        raise RuntimeError("an idle G4 with no active GPU workload is required")
    if matches == [marker + "PRESENT"]:
        return False
    raise RuntimeError(f"ambiguous directory probe: {reply[:200]}")


def launch_remote(a, call, root: Path, tag: str, remote: str):
    if not idle(call("status", timeout=20)):
        raise RuntimeError("choose an existing idle G4 runtime")
    if not directory_absent(call, root, remote, tag):
        raise FileExistsError("run already claimed; use --resume " + tag)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        bundle = Path(tmp) / "source.zip"
        write_bundle(bundle)
        opts = dict(
            tag=tag,
            source_sha=v25_source_sha(HERE),
            archive_sha=digest(bundle),
            models=a.models,
            payload=list(V25_PAYLOAD),
            argv=build_pilot_argv(a, tag),
        )
        call("upload", str(bundle), remote + ".zip", timeout=60)
    time.sleep(3)
    code = LAUNCH.replace("__OPTIONS__", repr(opts)).replace("__WORKER__", repr(SUPERVISOR))
    reply = exec_script(call, root, "launch.py", code, timeout=60)
    if [line.strip() for line in reply.splitlines()].count("V25_LAUNCHED_" + tag) != 1:
        raise RuntimeError("launch acknowledgement missing")
    print(f"[v25] launched {tag} on {a.session} ({len(a.models)} arms, {a.mib} MiB)", flush=True)


def pull_archive(call, root: Path, remote: str, filename: str):
    tmp = root / (filename + ".part")
    try:
        call("download", remote + "/" + filename, str(tmp), timeout=120)
        with zipfile.ZipFile(tmp) as z:
            if z.testzip():
                raise ValueError("corrupted archive CRC")
            for member in z.namelist():
                if member in V25_REPORTS:
                    (root / member).write_bytes(z.read(member))
        tmp.replace(root / filename)
    finally:
        tmp.unlink(missing_ok=True)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--execute", action="store_true", help="Actually connect to an existing idle G4 session.")
    p.add_argument("--config", help="Path to colab CLI config.")
    p.add_argument("-s", "--session", help="Existing idle G4 session ID.")
    p.add_argument("--keep-forever", action="store_true", help="Required with --execute.")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--resume", help="Reattach to an existing remote run tag.")
    g.add_argument("--tag", help="Unique run tag for /content/v25_<tag>.")
    p.add_argument(
        "--models",
        nargs="+",
        default=["F0", "G1", "G2", "G3", "G4", "C1", "H1", "H2", "H3", "H4", "H5", "N1", "N2", "N3", "N4", "N5"],
        help="Arm aliases, canonical names, F0r, or CUSTOM:f1+f2+...",
    )
    p.add_argument("--mib", type=int, choices=(64, 256, 512), default=64)
    p.add_argument("--batch", type=int, default=12)
    p.add_argument("--seed", type=int, default=4829)
    p.add_argument("--reuse-data-from", default="/content/shared_cache_v7")
    p.add_argument("--dispatch", choices=("auto", "grouped", "tiled", "padded", "exact"), default="auto")
    p.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--benchmarks", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--preload-results", default=None, help="Optional remote /content/.../results.json to preload F0 ref.")
    p.add_argument(
        "--turbo",
        choices=("none", "bf16_nocg", "bf16", "pass2", "pass2_neon", "fp8_rowwise", "fp8_gw_hp", "fp8_tensor"),
        default="none",
    )
    p.add_argument("--poll-sec", type=int, default=20)
    a = p.parse_args(argv)
    if a.execute and not (a.session and a.config and a.keep_forever):
        p.error("--execute requires --config, --session, and --keep-forever")
    if a.tag and not TAG_RE.fullmatch(a.tag):
        p.error("invalid --tag")
    if a.resume and not TAG_RE.fullmatch(a.resume):
        p.error("invalid --resume")
    if not REUSE_RE.fullmatch(a.reuse_data_from):
        p.error("invalid --reuse-data-from")
    for tok in a.models:
        v25_arms.resolve_arm("F0" if tok == "F0r" else tok)
    return a


def main(argv=None):
    a = parse_args(argv)
    tag = a.resume or a.tag or f"dream_{a.mib}m_{uuid.uuid4().hex[:6]}"
    if not a.execute:
        # Offline dry-run: print exact verified bundle inventory, source SHA, and argv.
        sha = v25_source_sha(HERE)
        resolved = [
            ("F0r", "F0_KoraV2_Freeze (seed=9059)")
            if t == "F0r"
            else (t, v25_arms.resolve_arm(t)[0])
            for t in a.models
        ]
        print(
            json.dumps(
                dict(
                    mode="offline_dry_run",
                    tag=tag,
                    source_sha=sha,
                    payload_files=len(V25_PAYLOAD),
                    mib=a.mib,
                    batch=a.batch,
                    compile=a.compile,
                    dispatch=a.dispatch,
                    benchmarks=a.benchmarks,
                    reuse_data_from=a.reuse_data_from,
                    arms=resolved,
                    pilot_argv=build_pilot_argv(a, tag),
                ),
                indent=2,
            )
        )
        return

    root = HERE / f"run_{tag}"
    root.mkdir(parents=True, exist_ok=True)
    remote = "/content/v25_" + tag
    call = make_caller(a)
    if not a.resume:
        launch_remote(a, call, root, tag, remote)

    last_completed = 0
    last_heartbeat = time.monotonic()
    while True:
        time.sleep(a.poll_sec)
        use_kernel = (time.monotonic() - last_heartbeat) >= HEARTBEAT_SECONDS
        tmp = root / "state.part.json"
        try:
            if use_kernel:
                marker = "V25_HB_" + tag + " "
                code = (
                    "from pathlib import Path as _p\n"
                    f"print({marker!r} + _p({remote + '/state.json'!r}).read_text(encoding='utf8'), flush=True)\n"
                )
                reply = exec_script(call, root, "kernel_heartbeat.py", code)
                state, _ = json.JSONDecoder().raw_decode(reply.rsplit(marker, 1)[1].lstrip())
                last_heartbeat = time.monotonic()
            else:
                call("download", remote + "/state.json", str(tmp), timeout=20)
                state = json.loads(tmp.read_text(encoding="utf8"))
        finally:
            tmp.unlink(missing_ok=True)
        (root / "state.json").write_text(json.dumps(state, indent=2) + "\n", encoding="utf8")
        done = len(state.get("completed", []))
        print(
            f"[v25 {state.get('seconds', 0):7.1f}s] {state.get('status')} | {state.get('stage')} "
            f"| completed {done}/{len(state.get('models', []))} | {state.get('detail', {})}",
            flush=True,
        )
        if done > last_completed:
            pull_archive(call, root, remote, "progress.zip")
            last_completed = done
        if state.get("status") == "complete":
            pull_archive(call, root, remote, "compact.zip")
            print(f"[v25] COMPLETE -> {root}", flush=True)
            return
        if state.get("status") == "error":
            raise RuntimeError(f"remote pilot failed: {state.get('error')}")


if __name__ == "__main__":
    main()
