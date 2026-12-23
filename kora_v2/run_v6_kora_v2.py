"""Offline by default. Launch only on an explicitly assigned existing idle runtime."""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time
import uuid
import zipfile

from v6_contract import (LOCAL, PAYLOAD, PLOTS, REPORTS, arena_options, check_arena,
                         checked_tag, digest, pilot_argv, select_models, source_sha)

HERE = Path(__file__).resolve().parent
OPERATIONS = frozenset(('status','upload','exec','download'))
HEARTBEAT_SECONDS = 300
RETRY_SECONDS = 30
MAX_RETRIES = 4
MAX_BYTES = 64 * 1024**2

# The directory itself is the unique claim. An ambiguous acknowledgement is
# resolved by a read-only existence probe. Never relaunch into an existing path.
LAUNCH = r"""
def v6_launch(opts, worker):
    from pathlib import Path
    import hashlib, json, os, subprocess, sys, zipfile
    if os.name != 'posix' or Path.cwd() != Path('/content'):
        raise RuntimeError('wrong runtime directory')
    root = Path('/content') / ('v6_' + opts['tag'])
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
    root.mkdir(exist_ok=False)
    for name, contents in files.items():
        (root/name).write_bytes(contents)
    (root/'run.json').write_text(json.dumps(opts), encoding='utf8')
    state = dict(tag=opts['tag'], source_sha=opts['source_sha'], models=opts['models'],
                 status='running', stage='starting', seconds=0)
    (root/'state.json').write_text(json.dumps(state), encoding='utf8')
    runner = root/'supervisor.py'
    runner.write_text(worker, encoding='utf8')
    with (root/'supervisor.log').open('wb') as log:
        subprocess.Popen([sys.executable,'-B','-u',str(runner)], cwd='/content', stdout=log,
                         stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                         start_new_session=True, close_fds=True)
    print('V6_LAUNCHED_' + opts['tag'], flush=True)
v6_launch(__OPTIONS__, __WORKER__)
"""

SUPERVISOR = r"""
from pathlib import Path
import importlib.util, json, os, subprocess, sys
root = Path(__file__).resolve().parent
opts = json.loads((root/'run.json').read_text(encoding='utf8'))
if os.name != 'posix' or Path.cwd() != Path('/content') or root != Path('/content')/('v6_'+opts['tag']):
    raise RuntimeError('cloud-only supervisor')
try:
    missing = [k for k in ('numpy','tokenizers','requests','pyarrow','matplotlib')
               if importlib.util.find_spec(k) is None]
    if missing:
        subprocess.run([sys.executable,'-m','pip','install','-q','--disable-pip-version-check',*missing],
                       check=True, timeout=600)
    child = [sys.executable,'-B','-u',str(root/'pilot_v6_kora_v2.py'),*opts['argv']]
    subprocess.run(child, check=True)
    if not (root/'compact.zip').is_file():
        raise RuntimeError('pilot returned without an archive')
except BaseException as exc:
    state = json.loads((root/'state.json').read_text(encoding='utf8'))
    if state['status'] != 'error':
        state.update(status='error', error=str(exc)[:400])
        temp = root/'state.tmp'
        temp.write_text(json.dumps(state), encoding='utf8')
        temp.replace(root/'state.json')
    raise
"""


def options(argv=None):
    p = arena_options(argparse.ArgumentParser(description=__doc__, allow_abbrev=False))
    p.add_argument("--execute", action="store_true")
    p.add_argument("--config")
    p.add_argument("-s", "--session")
    p.add_argument("--keep-forever", action="store_true", default=True, help="always enabled")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--resume", type=checked_tag, help="reattach without uploading or relaunching")
    g.add_argument("--tag", type=checked_tag)
    p.add_argument("--poll-sec", type=int, default=20)
    p.add_argument("--progress-sec", type=int, default=120)
    a = p.parse_args(argv)
    if a.execute and not (a.session and a.config):
        p.error("--execute requires --config and --session")
    if not 1 <= a.poll_sec <= 120 or a.progress_sec < 1:
        p.error("invalid polling interval")
    return check_arena(a)


def command(a):
    def call(op, *parts, timeout):
        if not a.execute or not a.keep_forever or op not in OPERATIONS:
            raise ValueError("outside the existing-session allowlist")
        cli = str(Path.home()/".local/bin/colab.cmd") if os.name == "nt" else "colab"
        result = subprocess.run([cli, "--config", a.config, op, "-s", a.session, *parts],
                                timeout=timeout, capture_output=True, encoding="utf8",
                                errors="replace", shell=False)
        if result.returncode:
            raise RuntimeError(f"{op} transport failed ({result.returncode})")
        return result.stdout + "\n" + result.stderr
    return call


def idle(text):
    ready = re.search(r"\bStatus:\s*(READY|IDLE)\b", text, re.I)
    gpu = re.search(r"(?:^|\s)gpu-(?:g4|a100|l4)(?=[\s|_-]|$)|"
                    r"\bHardware:[^|\n]*\b(?:G4|A100|L4|RTX[ -]+PRO[ -]+6000)\b", text, re.I)
    return bool(ready and gpu and not re.search(r"\bStatus:\s*(BUSY|RUNNING)\b", text, re.I))


def write_bundle(path):
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for name in PAYLOAD:
            z.write(HERE/name, name)


def execute_file(call, root, filename, code, timeout=20):
    with tempfile.TemporaryDirectory(dir=root) as temp:
        script = Path(temp)/filename
        script.write_text(code, encoding="utf8")
        return call("exec", "-f", str(script), "--timeout", str(timeout), timeout=timeout+15)


def directory_absent(call, root, remote, tag):
    marker = "V6_DIRECTORY_" + tag + " "
    code = ("from pathlib import Path as _v6_path\n"
            "try:\n"
            f"    _v6_path({remote!r}).lstat()\n"
            "except FileNotFoundError:\n"
            f"    print({marker!r}+'ABSENT',flush=True)\n"
            "else:\n"
            f"    print({marker!r}+'PRESENT',flush=True)\n")
    reply = execute_file(call, root, "exists.py", code)
    matches = [line.strip() for line in reply.splitlines() if line.strip().startswith(marker)]
    if matches == [marker+"ABSENT"]:
        return True
    if matches == [marker+"PRESENT"]:
        return False
    raise RuntimeError("no unambiguous directory probe")


def launch(a, call, root, tag, remote, sleep, record):
    if not idle(call("status", timeout=20)):
        raise RuntimeError("choose an existing idle GPU runtime")
    with tempfile.TemporaryDirectory(dir=root) as directory:
        path = Path(directory)/"source.zip"
        write_bundle(path)
        opts = dict(tag=tag, source_sha=source_sha(HERE), archive_sha=digest(path),
                    models=a.models, payload=list(PAYLOAD), argv=pilot_argv(a, tag))
        call("upload", str(path), remote+".zip", timeout=60)
    sleep(3)
    code = LAUNCH.replace("__OPTIONS__", repr(opts)).replace("__WORKER__", repr(SUPERVISOR))
    for attempt in range(MAX_RETRIES+1):
        try:
            reply = execute_file(call, root, "launch.py", code, timeout=60)
            if "V6_LAUNCHED_"+tag not in reply:
                raise RuntimeError("launch acknowledgement lost")
            record("launch", attempt=attempt+1)
            return
        except Exception as exc:
            record("launch_unconfirmed", attempt=attempt+1, error=str(exc)[:180])
        try:
            absent = directory_absent(call, root, remote, tag)
        except Exception as exc:
            record("unknown_directory", error=str(exc)[:180])
            return  # Poll state only. Unknown does not authorize another launch.
        if not absent:
            record("claimed_directory")
            return
        if attempt == MAX_RETRIES:
            raise RuntimeError("launch failed after four safe retries")
        sleep(3 * (attempt+1))


def check_state(state, tag, expected_sha, models=None):
    if (state.get("tag") != tag or state.get("source_sha") != expected_sha
            or state.get("status") not in ("running", "complete", "error")
            or not isinstance(state.get("models"), list)
            or select_models(state["models"]) != state["models"]
            or (models is not None and models != state["models"])):
        raise ValueError("unrelated or malformed job state")
    return state


def read_state(call, root, remote, tag, sha, models, kernel=False):
    tmp = root/"state.part.json"
    try:
        if kernel:
            marker = "V6_HEARTBEAT_"+tag+" "
            code = ("from pathlib import Path as _v6_status\n"
                    f"print({marker!r}+_v6_status({remote+'/state.json'!r}).read_text(encoding='utf8'),flush=True)\n")
            reply = execute_file(call, root, "kernel_heartbeat.py", code)
            if marker not in reply:
                raise RuntimeError("kernel heartbeat missing")
            state, _ = json.JSONDecoder().raw_decode(reply.rsplit(marker, 1)[1].lstrip())
            tmp.write_text(json.dumps(state), encoding="utf8")
        else:
            call("download", remote+"/state.json", str(tmp), timeout=20)
        if tmp.stat().st_size > 64*1024:
            raise ValueError("oversized job state")
        state = check_state(json.loads(tmp.read_text(encoding="utf8")), tag, sha, models)
        tmp.replace(root/"state.json")
        return state
    finally:
        tmp.unlink(missing_ok=True)



def validate_zip(path, final, tag, sha, models):
    if path.stat().st_size > MAX_BYTES:
        raise ValueError("archive too large")
    with zipfile.ZipFile(path) as z:
        names = set(z.namelist())
        if (len(names) != len(z.namelist()) or not names <= set(REPORTS) or "state.json" not in names
                or sum(i.file_size for i in z.infolist()) > MAX_BYTES or z.testzip()):
            raise ValueError("unexpected archive inventory")
        state = check_state(json.loads(z.read("state.json")), tag, sha, models)
        if not final:
            return
        if names != set(REPORTS) or state["status"] != "complete":
            raise ValueError("incomplete final archive")
        meta = json.loads(z.read("manifest.json"))
        results = json.loads(z.read("results.json"))
        ci = json.loads(z.read("bootstrap.json"))
        costs = list(csv.DictReader(io.StringIO(z.read("costs.csv").decode("utf8"))))
        if (meta["run_id"] != tag or meta["source_sha"] != sha or meta["models"] != models
                or set(results) != set(models) or [row["model"] for row in costs] != models
                or ci["draws"] != 5000 or len(ci["comparisons"]) != len(models)*(len(models)-1)//2):
            raise ValueError("inconsistent results")
        for model in models:
            result = results[model]
            if (result["train"]["tokens"] != meta["train_tokens"]
                    or set(result["benchmarks"]) != {"arc", "hella", "piqa", "lambada", "human", "mbpp"}
                    or set(result["bayes"]["domains"]) != {"en", "cosmo", "code", "wiki", "overwrite"}
                    or bool(result.get("state_probe")) != meta["state_probe"]):
                raise ValueError("incomplete model result")
        for name in PLOTS:
            img = z.read(name)
            if not img.startswith(b"\x89PNG\r\n\x1a\n") or img[-8:-4] != b"IEND":
                raise ValueError("invalid plot")


def fetch(call, root, remote, final, tag, sha, models):
    dest = root/("compact.zip" if final else "progress.zip")
    tmp = dest.with_suffix(".part.zip")
    try:
        call("download", remote+"/"+dest.name, str(tmp), timeout=90 if final else 25)
        validate_zip(tmp, final, tag, sha, models)
        tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)
    return dest


def drive(a, call, root, *, clock=time.monotonic, sleep=time.sleep, tag=None):
    if a.keep_forever is not True:
        raise ValueError("keep-forever is mandatory")
    tag = checked_tag(a.resume or tag or a.tag or uuid.uuid4().hex[:12])
    remote = "/content/v6_"+tag
    sha = source_sha(HERE)
    start = clock()
    root.mkdir(exist_ok=True, parents=True)

    def record(event, **extra):
        line = json.dumps(dict(event=event, tag=tag, elapsed=round(clock()-start, 3), **extra))
        print(line, flush=True)
        with (root/"events.jsonl").open("a", encoding="utf8") as log:
            log.write(line+"\n")

    record("resume" if a.resume else "start", kept=True, billing_continues=True)
    models = None if a.resume else a.models
    if not a.resume:
        launch(a, call, root, tag, remote, sleep, record)
    next_beat = clock()+HEARTBEAT_SECONDS
    retry_at = 0.
    next_progress = clock()+a.progress_sec
    failures = 0

    def snapshot():
        try:
            fetch(call, root, remote, False, tag, sha, models)
            record("progress")
        except Exception as exc:
            record("progress_download_error", error=str(exc)[:180])

    while True:
        state = None
        if clock() >= max(next_beat, retry_at):
            try:
                state = read_state(call, root, remote, tag, sha, models, kernel=True)
                record("kernel_heartbeat", stage=state.get("stage"))
                while next_beat <= clock():
                    next_beat += HEARTBEAT_SECONDS
            except Exception as exc:
                retry_at = clock()+RETRY_SECONDS
                record("kernel_heartbeat_error", error=str(exc)[:180])
        if state is None:
            try:
                state = read_state(call, root, remote, tag, sha, models)
            except Exception as exc:
                failures += 1
                record("state_download_error", attempt=failures, error=str(exc)[:180])
                if failures >= 8:
                    raise RuntimeError("no valid status, reconnect with --resume "+tag) from exc
                sleep(min(2**failures, a.poll_sec, max(0., max(next_beat, retry_at)-clock())))
                continue
        failures = 0
        if models is None:
            models = state["models"]
            record("attached", models=models)
        record("remote", status=state["status"], stage=state.get("stage"), detail=state.get("detail"))
        if state["status"] == "complete":
            break
        if state["status"] == "error":
            snapshot()
            raise RuntimeError(state.get("error", "pilot failed"))
        if clock() >= next_progress and max(next_beat, retry_at)-clock() > 25:
            snapshot()
            next_progress = clock()+a.progress_sec
        sleep(min(a.poll_sec, max(0., max(next_beat, retry_at)-clock())))
    for attempt in range(MAX_RETRIES+1):
        try:
            path = fetch(call, root, remote, True, tag, sha, models)
            record("complete", kept=True, billing_continues=True, compact_sha=digest(path))
            return path
        except Exception as exc:
            record("compact_download_error", attempt=attempt+1, error=str(exc)[:180])
            if attempt == MAX_RETRIES:
                raise
            sleep(2**(attempt+1))


def check_audit():
    report = json.loads((HERE/"audit.json").read_text(encoding="utf8"))
    if (report["status"] != "PASS" or report["source_sha"] != source_sha(HERE)
            or any(report["sources"].get(k) != digest(HERE/k) for k in (*PAYLOAD, *LOCAL))):
        raise RuntimeError("run the offline CPU audit on this version")


def main(argv=None):
    args = options(argv)
    if not args.execute:
        print("Offline dry run. Existing runtime retained. No transport.")
        print(json.dumps(dict(models=args.models, mib=args.mib, resume=args.resume,
                              keep_forever=args.keep_forever, compile=args.compile)))
        return
    check_audit()
    tag = args.resume or args.tag or uuid.uuid4().hex[:12]
    return drive(args, command(args), HERE/("run_"+tag), tag=tag)


if __name__ == "__main__":
    main()

