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
import sys
import tempfile
import time
import uuid
import zipfile

from v7_contract import (LOCAL, PAYLOAD, PLOTS, REPORTS, arena_options, check_arena,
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
def v7_launch(opts, worker):
    from pathlib import Path
    import hashlib, json, os, subprocess, sys, zipfile
    if os.name != 'posix' or Path.cwd() != Path('/content'):
        raise RuntimeError('wrong runtime directory')
    root = Path('/content') / ('v7_' + opts['tag'])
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
    initial = root/'state.tmp'
    initial.write_text(json.dumps(state), encoding='utf8')
    initial.replace(root/'state.json')
    runner = root/'supervisor.py'
    runner.write_text(worker, encoding='utf8')
    with (root/'supervisor.log').open('wb') as log:
        subprocess.Popen([sys.executable,'-B','-u',str(runner)], cwd='/content', stdout=log,
                         stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                         start_new_session=True, close_fds=True)
    print('V7_LAUNCHED_' + opts['tag'], flush=True)
v7_launch(__OPTIONS__, __WORKER__)
"""

SUPERVISOR = r"""
from pathlib import Path
import importlib.util, json, os, subprocess, sys
root = Path(__file__).resolve().parent
opts = json.loads((root/'run.json').read_text(encoding='utf8'))
if os.name != 'posix' or Path.cwd() != Path('/content') or root != Path('/content')/('v7_'+opts['tag']):
    raise RuntimeError('cloud-only supervisor')
try:
    missing = [k for k in ('numpy','tokenizers','requests','pyarrow','matplotlib')
               if importlib.util.find_spec(k) is None]
    if missing:
        subprocess.run([sys.executable,'-m','pip','install','-q','--disable-pip-version-check',*missing],
                       check=True, timeout=600)
    child = [sys.executable,'-B','-u',str(root/'pilot_v7_kora_v21.py'),*opts['argv']]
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
    if a.session and not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}", a.session):
        p.error("invalid existing session name")
    return check_arena(a)


def command(a):
    def call(op, *parts, timeout):
        if not a.execute or not a.keep_forever or op not in OPERATIONS:
            raise ValueError("outside the existing-session allowlist")
        cli = str(Path(sys.executable).with_name("colab.exe")) if os.name == "nt" else "colab"
        result = subprocess.run([cli, "--config", a.config, op, "-s", a.session, *parts],
                                timeout=timeout, capture_output=True, encoding="utf8",
                                errors="replace", shell=False)
        if result.returncode:
            raise RuntimeError(f"{op} transport failed ({result.returncode})")
        return result.stdout + "\n" + result.stderr
    return call


def idle(text):
    """Reject ambiguous, busy, non-G4 and CPU status responses."""
    statuses = re.findall(r"\bStatus:\s*([A-Z_]+)", text, re.I)
    gpu = re.search(r"\bgpu-g4(?=[\s|_-]|$)|\bHardware:[^|\n]*\b(?:G4|RTX[ -]+PRO[ -]+6000)\b",
                    text, re.I)
    other = re.search(r"\b(?:A100|L4|V100|T4|H100|TPU|CPU)\b", text, re.I)
    return bool(len(statuses) == 1 and statuses[0].upper() in ("READY", "IDLE") and gpu and not other)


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
    marker = "V7_DIRECTORY_" + tag + " "
    code = ("from pathlib import Path as _v7_path\n"
            "try:\n"
            f"    _v7_path({remote!r}).lstat()\n"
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
        raise RuntimeError("choose an existing idle G4 runtime")
    if not directory_absent(call, root, remote, tag):
        raise FileExistsError("run already claimed, use --resume "+tag)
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
            if [line.strip() for line in reply.splitlines()].count("V7_LAUNCHED_"+tag) != 1:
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
    prefix = state.get("completed", [])
    if not isinstance(prefix, list) or state["models"][:len(prefix)] != prefix:
        raise ValueError("invalid completed prefix")
    if state["status"] == "complete" and prefix != state["models"]:
        raise ValueError("premature completion")
    return state


def read_state(call, root, remote, tag, sha, models, kernel=False):
    tmp = root/"state.part.json"
    try:
        if kernel:
            marker = "V7_HEARTBEAT_"+tag+" "
            code = ("from pathlib import Path as _v7_status\n"
                    f"print({marker!r}+_v7_status({remote+'/state.json'!r}).read_text(encoding='utf8'),flush=True)\n")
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
        completed = state.get("completed", [])
        if not final and not completed:
            return 0
        if final and (names != set(REPORTS) or state["status"] != "complete"):
            raise ValueError("incomplete final archive")
        if not set(REPORTS[:5]) <= names:
            raise ValueError("missing snapshot payload")
        meta = json.loads(z.read("manifest.json"))
        results = json.loads(z.read("results.json"))
        ci = json.loads(z.read("bootstrap.json"))
        costs = list(csv.DictReader(io.StringIO(z.read("costs.csv").decode("utf8"))))
        if (meta["run_id"] != tag or meta["source_sha"] != sha or meta["models"] != models
                or list(results) != completed or [row["model"] for row in costs] != completed
                or ci["draws"] != 5000 or len(ci["comparisons"]) != len(completed)*(len(completed)-1)//2):
            raise ValueError("inconsistent results")
        for model, cost in zip(completed, costs):
            result = results[model]
            k = 2 if model.startswith("A4_") else 1
            if (result["train"]["tokens"] != meta["train_tokens"]
                    or set(result["benchmarks"]) != {"arc", "hella", "piqa", "lambada", "human", "mbpp"}
                    or set(result["bayes"]["domains"]) != {"en", "cosmo", "code", "wiki", "overwrite"}
                    or set(result["domains"]) != {"en", "cosmo", "code", "wiki"}
                    or int(cost["params"]) != 60310672 or int(cost["mtp_k"]) != k
                    or int(cost["matrix_plus_conv_token"]) != 119924866
                    or result["draft"]["k"] != k or result["draft"]["prefixes"] <= 0
                    or result["cost"]["model"] != model
                    or (meta["compile"] and result["train"]["attention"]["attn"] != "flex")):
                raise ValueError("incomplete model result")
        if not final:
            return len(completed)
        for name in PLOTS:
            img = z.read(name)
            if not img.startswith(b"\x89PNG\r\n\x1a\n") or img[-8:-4] != b"IEND":
                raise ValueError("invalid plot")
        return len(completed)


def fetch(call, root, remote, final, tag, sha, models, minimum=0):
    dest = root/("compact.zip" if final else "progress.zip")
    tmp = dest.with_suffix(".part.zip")
    try:
        call("download", remote+"/"+dest.name, str(tmp), timeout=90 if final else 25)
        count = validate_zip(tmp, final, tag, sha, models)
        if count < minimum:
            raise ValueError("stale snapshot")
        tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)
    return dest


def drive(a, call, root, *, clock=time.monotonic, sleep=time.sleep, tag=None):
    if a.keep_forever is not True:
        raise ValueError("keep-forever is mandatory")
    tag = checked_tag(a.resume or tag or a.tag or uuid.uuid4().hex[:12])
    remote = "/content/v7_"+tag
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
    failures = last_snapshot = 0

    def snapshot(expected):
        nonlocal last_snapshot
        try:
            fetch(call, root, remote, False, tag, sha, models, minimum=max(expected, last_snapshot))
            last_snapshot = max(expected, last_snapshot)
            record("progress", completed=last_snapshot)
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
        count = len(state.get("completed", []))
        if state["status"] == "complete":
            break
        if state["status"] == "error":
            snapshot(count)
            raise RuntimeError(state.get("error", "pilot failed"))
        if ((count > last_snapshot or clock() >= next_progress)
                and max(next_beat, retry_at)-clock() > 25):
            snapshot(count)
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
