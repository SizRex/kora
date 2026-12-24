"""Plan offline by default. Launch only on an explicitly selected, existing idle runtime."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time
import uuid
import zipfile

from rlvr_config import SFT, mirror_for, settings_from, training_options
from rlvr_paths import BASE, HERE, RS

OPERATIONS = frozenset({"status", "upload", "exec", "download"})
HEARTBEAT_SECONDS = 300
UPLOAD_DELAY = 3
MAX_ATTEMPTS = 3
REPORTS = frozenset({"source_probe.json", "summary.json", "checkpoint.json", "eval_sft.json",
                     "eval_rlvr.json", "comparison.json", "metrics.jsonl", "failure.json"})
LOCAL = ("rlvr_paths.py", "rlvr_config.py", "rlvr_data.py", "rlvr_manifest.json", "rlvr_verify.py",
         "rlvr_rollout.py", "rlvr_train.py", "rlvr_eval.py", "rlvr_worker.py")
UPSTREAM = ("kora_model.py", "kora_data.py", "kora_sandbox.py", "kora_eval.py", "kora_chat.py",
            "kora_train.py", "hf_manifest.json")
NATIVE = ("Cargo.toml", "Cargo.lock", "build.rs", "run_kora_rs_colab.py", "export_kora_bin.py",
          "tests/kernels_cpu.cpp", "tests/sample_cta.cpp")


def options(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true", help="use the selected existing assignment")
    mode.add_argument("--dry-run", action="store_true", help="print the offline plan (default)")
    p.add_argument("--keep-forever", required=True, action="store_true",
                   help="retain the existing runtime, including after errors")
    p.add_argument("--session", "-s")
    p.add_argument("--config")
    run = p.add_mutually_exclusive_group()
    run.add_argument("--run-id")
    run.add_argument("--resume", help="monitor an existing job without relaunching it")
    p.add_argument("--resume-from", help="load an earlier RLVR run's latest.pt into a fresh run")
    p.add_argument("--probe-rlvr-sources", action="store_true")
    p.add_argument("--poll-seconds", type=int, default=20)
    p.add_argument("--monitor-timeout", type=int, default=0, help="detach locally after N seconds, zero disables")
    training_options(p)
    a = p.parse_args(argv)
    if a.execute and not (a.session and a.config):
        p.error("--execute requires --config and --session")
    if a.session and not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}", a.session):
        p.error("invalid session label")
    if a.config and (a.config.startswith("-") or re.search(r'[\x00-\x1f&|<>^%!"\x60]', a.config)):
        p.error("invalid config path")
    if not 1 <= a.poll_seconds <= 60 or a.monitor_timeout < 0:
        p.error("invalid monitoring settings")
    a.run_id = a.resume or a.run_id or uuid.uuid4().hex[:12]
    try:
        mirror_for(a.run_id)
        if a.resume_from:
            mirror_for(a.resume_from)
            if a.resume or a.probe_rlvr_sources or a.run_id == a.resume_from:
                raise ValueError("resume training into a fresh run ID")
        settings_from(a)
    except ValueError as exc:
        p.error(str(exc))
    return a


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def inventory():
    files = {"kora_rlvr/" + name: HERE / name for name in LOCAL}
    files.update({"kora_150m/" + name: BASE / name for name in UPSTREAM})
    files.update({"kora_rs/" + name: RS / name for name in NATIVE})
    for pattern in ("src/**/*.rs", "src/**/*.wgsl", "cuda/*.cu", "cuda/*.cuh", "cuda/*.h"):
        for path in sorted(RS.glob(pattern)):
            files["kora_rs/" + path.relative_to(RS).as_posix()] = path
    if sum(p.stat().st_size for p in files.values()) > 8 * 1024**2:
        raise ValueError("unexpected source bundle size")
    return files


def fingerprint(files):
    return hashlib.sha256(json.dumps({name: digest(path) for name, path in files.items()},
                                     sort_keys=True).encode()).hexdigest()


def package(files, path):
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for name, source in files.items():
            z.writestr(zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0)), source.read_bytes(),
                       compress_type=zipfile.ZIP_DEFLATED)
    return digest(path)


def plan(args, files):
    if args.keep_forever is not True:
        raise ValueError("runtime retention is mandatory")
    return dict(run_id=args.run_id, keep_forever=True, source_sha256=fingerprint(files),
                settings=asdict(settings_from(args)), resume_from=args.resume_from,
                mode="probe" if args.probe_rlvr_sources else "train",
                remote="/content/kora_rlvr_" + args.run_id,
                mirror=str(mirror_for(args.run_id)), sft=str(SFT))


def command(args):
    def call(op, *parts, timeout):
        if not args.execute or args.keep_forever is not True or op not in OPERATIONS:
            raise ValueError("outside the existing-session allowlist")
        cli = str(Path.home() / ".local/bin/colab.cmd") if os.name == "nt" else "colab"
        cmd = [cli, "--config", args.config, op, "-s", args.session, *map(str, parts)]
        result = subprocess.run(cmd, encoding="utf8", errors="replace", timeout=timeout,
                                check=False, capture_output=True, shell=False)
        if result.returncode:
            raise RuntimeError(f"{op} transport failed ({result.returncode})")
        return result.stdout + "\n" + result.stderr
    return call


def idle(text):
    return bool(re.search(r"\bStatus:\s*(READY|IDLE)\b", text, re.I) and re.search(
        r"(?:^|\s)gpu-(?:g4|a100)(?=[\s|_-]|$)|\bHardware:[^|\n]*\b(?:G4|A100|RTX[ -]+PRO[ -]+6000)\b",
        text, re.I))


LAUNCH = r"""
def launch_rlvr(job, archive, checksum, names):
    import hashlib, json, os, subprocess, sys, zipfile
    from pathlib import Path, PurePosixPath
    root = Path(job["remote"])
    if root != Path("/content") / ("kora_rlvr_" + job["run_id"]) or job["keep_forever"] is not True:
        raise ValueError("invalid job")
    if hashlib.sha256(Path(archive).read_bytes()).hexdigest() != checksum:
        raise ValueError("incomplete upload")
    with zipfile.ZipFile(archive) as z:
        if z.namelist() != names or z.testzip():
            raise ValueError("source inventory mismatch")
        parts = {}
        for name in names:
            path = PurePosixPath(name)
            if path.is_absolute() or ".." in path.parts or path.parts[0] not in ("kora_150m", "kora_rs", "kora_rlvr"):
                raise ValueError("unexpected archive path")
            parts[name] = z.read(name)
    hashes = {name: hashlib.sha256(data).hexdigest() for name, data in parts.items()}
    if hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest() != job["source_sha256"]:
        raise ValueError("source checksum mismatch")
    root.mkdir(exist_ok=False)
    for name, data in parts.items():
        dest = root / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
    (root / "job.json").write_text(json.dumps(job), encoding="utf8")
    with (root / "worker.log").open("wb") as log:
        subprocess.Popen([sys.executable, "-B", "-u", str(root / "kora_rlvr/rlvr_worker.py")],
                         cwd="/content", stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                         close_fds=True, start_new_session=True)
    print("RLVR_LAUNCHED_" + job["run_id"], flush=True)
launch_rlvr(__JOB__, __ARCHIVE__, __CHECKSUM__, __FILES__)
"""


def execute_code(call, folder, name, code, limit=20):
    script = folder / (name + ".py")
    script.write_text(code, encoding="utf8")
    return call("exec", "-f", str(script), "--timeout", str(limit), timeout=limit + 20)


def directory_absent(call, folder, job):
    marker = "RLVR_EXISTS_" + job["run_id"] + " "
    code = ("import os as _rlvr_os\n"
            "try:\n"
            f"    _rlvr_os.lstat({job['remote']!r})\n"
            "except FileNotFoundError:\n"
            f"    print({marker!r} + '0', flush=True)\n"
            "else:\n"
            f"    print({marker!r} + '1', flush=True)\n"
            "del _rlvr_os\n")
    reply = execute_code(call, folder, "inspect", code)
    matches = re.findall(re.escape(marker) + r"([01])(?=\s|$)", reply)
    if len(matches) != 1:
        raise RuntimeError("unconfirmed remote directory state, refusing to launch")
    return matches[0] == "0"


def launch(call, folder, job, files, sleep):
    path = folder / "source.zip"
    checksum = package(files, path)
    remote_zip = job["remote"] + "_" + checksum[:12] + ".zip"
    body = (LAUNCH.replace("__JOB__", repr(job)).replace("__ARCHIVE__", repr(remote_zip))
            .replace("__CHECKSUM__", repr(checksum)).replace("__FILES__", repr(list(files))))
    for attempt in range(MAX_ATTEMPTS):
        # A previous exec may have succeeded despite a lost acknowledgement.
        if not directory_absent(call, folder, job):
            if attempt == 0:
                raise FileExistsError("run directory exists, reconnect with --resume " + job["run_id"])
            return "attach"
        try:
            call("upload", str(path), remote_zip, timeout=90)
            sleep(UPLOAD_DELAY)
            reply = execute_code(call, folder, "launch", body, 60)
            if "RLVR_LAUNCHED_" + job["run_id"] in reply:
                return "launched"
            raise RuntimeError("launch acknowledgement missing")
        except (RuntimeError, OSError, subprocess.SubprocessError) as error:
            sleep(UPLOAD_DELAY)
            if attempt + 1 == MAX_ATTEMPTS:
                if not directory_absent(call, folder, job):
                    return "attach"
                raise RuntimeError("launch failed while the job directory remained absent") from error
    raise AssertionError("unreachable launch state")


def check_state(state, job, attach):
    if (state.get("run_id") != job["run_id"] or state.get("keep_forever") is not True
            or state.get("status") not in {"running", "complete", "error"}
            or state.get("mode") not in {"probe", "train"}
            or not re.fullmatch("[0-9a-f]{64}", state.get("source_sha256", ""))):
        raise ValueError("invalid remote job identity")
    if not attach and (state["source_sha256"] != job["source_sha256"] or state["mode"] != job["mode"]
                       or state.get("nonce") != job.get("nonce")):
        raise ValueError("different job claimed this run ID")
    return state


def read_state(call, folder, job, attach, heartbeat=False):
    path = job["remote"] + "/state.json"
    if heartbeat:
        marker = "RLVR_HEARTBEAT_" + job["run_id"] + " "
        code = ("from pathlib import Path as _rlvr_path\n"
                f"print({marker!r} + _rlvr_path({path!r}).read_text(encoding='utf8'), flush=True)\n"
                "del _rlvr_path\n")
        text = execute_code(call, folder, "heartbeat", code)
        if marker not in text:
            raise RuntimeError("missing kernel heartbeat")
        state, _ = json.JSONDecoder().raw_decode(text.rsplit(marker, 1)[1].lstrip())
    else:
        tmp = folder / "state.part.json"
        tmp.unlink(missing_ok=True)
        call("download", path, str(tmp), timeout=20)
        if tmp.stat().st_size > 64 * 1024:
            raise ValueError("oversized job state")
        state = json.loads(tmp.read_text(encoding="utf8"))
    return check_state(state, job, attach)


def download_reports(call, folder, dest, job, state, sleep):
    files = state.get("files", {})
    required = {"source_probe.json", "summary.json"}
    if state["mode"] == "train":
        required |= {"checkpoint.json", "metrics.jsonl"}
        if state.get("evaluate"):
            required |= {"eval_sft.json", "eval_rlvr.json", "comparison.json"}
    if not required.issubset(files) or not set(files).issubset(REPORTS):
        raise ValueError("incomplete or unexpected report inventory")
    for name, desc in files.items():
        if not 0 < desc["bytes"] <= 32 * 1024**2:
            raise ValueError("unexpected report length")
        path = folder / (name + ".partial")
        for attempt in range(4):
            path.unlink(missing_ok=True)
            try:
                call("download", job["remote"] + "/out/" + name, str(path), timeout=90)
                if path.stat().st_size != desc["bytes"] or digest(path) != desc["sha256"]:
                    raise OSError("report checksum mismatch")
                path.replace(dest / name)
                break
            except (OSError, RuntimeError, subprocess.SubprocessError):
                if attempt == 3:
                    raise
                sleep(2**attempt)


def drive(args, call, dest, *, clock=time.monotonic, sleep=time.sleep):
    if args.keep_forever is not True or not args.execute:
        raise ValueError("explicit execution and retention required")
    files = inventory()
    job = plan(args, files)
    job["nonce"] = uuid.uuid4().hex
    start = clock()
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        folder = Path(tmp)
        attach = bool(args.resume)
        if not attach:
            if not idle(call("status", timeout=20)):
                raise RuntimeError("an existing, idle G4 or A100 is required")
            print(json.dumps({"run": args.run_id, "launch": launch(call, folder, job, files, sleep)}), flush=True)
        due = clock() + HEARTBEAT_SECONDS
        tries = 0
        while True:
            if args.monitor_timeout and clock() - start >= args.monitor_timeout:
                raise TimeoutError("monitor detached, reconnect with --resume " + args.run_id)
            state = None
            if clock() >= due:
                try:
                    state = read_state(call, folder, job, attach, heartbeat=True)
                    due += HEARTBEAT_SECONDS
                    print(json.dumps({"heartbeat": args.run_id, "stage": state["stage"]}), flush=True)
                except (RuntimeError, OSError, subprocess.SubprocessError, json.JSONDecodeError):
                    due = clock() + 30
            try:
                if state is None:
                    state = read_state(call, folder, job, attach)
            except (RuntimeError, OSError, subprocess.SubprocessError, json.JSONDecodeError) as error:
                tries += 1
                if tries >= 8:
                    raise RuntimeError("state unavailable, use --resume " + args.run_id) from error
                sleep(min(args.poll_seconds, 2**tries, max(0., due - clock())))
                continue
            tries = 0
            if attach:
                job.update(source_sha256=state["source_sha256"], mode=state["mode"], nonce=state.get("nonce"))
                attach = False
            (dest / "state.json").write_text(json.dumps(state, indent=2), encoding="utf8")
            print(json.dumps(state, allow_nan=False), flush=True)
            if state["status"] == "error":
                raise RuntimeError(state.get("error", "remote worker failed"))
            if state["status"] == "complete":
                download_reports(call, folder, dest, job, state, sleep)
                return dest / "summary.json"
            delay = min(args.poll_seconds, max(0., due - clock()))
            if args.monitor_timeout:
                delay = min(delay, max(0., args.monitor_timeout - (clock() - start)))
            sleep(delay)


def main(argv=None):
    args = options(argv)
    if not args.execute:
        print(json.dumps({**plan(args, inventory()), "launched": False, "cu": 0, "attach": bool(args.resume),
                          "operations": sorted(OPERATIONS), "heartbeat_s": HEARTBEAT_SECONDS,
                          "upload_delay_s": UPLOAD_DELAY}, indent=2))
        return
    print("The assignment is retained and may keep consuming compute units.", flush=True)
    return drive(args, command(args), HERE / ("run_" + args.run_id))


if __name__ == "__main__":
    main()
