"""Offline by default. Launch only on an explicitly assigned existing idle runtime."""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import re
import shutil
import subprocess
import tempfile
import time
import uuid
import zipfile
from pathlib import Path

from v11_timing import no_mtp_report
from v11_contract import (
    EXPECTED,
    EXPERTS,
    LOCAL,
    NAMES,
    PAYLOAD,
    PLOTS,
    REPORTS,
    ROUTED_WIDTHS,
    SITES,
    SPARSE,
    TOP_K,
    arena_options,
    check_arena,
    checked_tag,
    digest,
    pilot_argv,
    select_models,
    source_sha,
)

HERE = Path(__file__).resolve().parent
OPERATIONS = frozenset(("status", "upload", "exec", "download"))
HEARTBEAT_SECONDS = 300
RETRY_SECONDS = 30
MAX_RETRIES = 4
PROBE_DELAY = 3
READ_PROBES = frozenset(("exists.py", "kernel_heartbeat.py", "heartbeat.py"))
MAX_BYTES = 64 * 1024**2

# The directory itself is the unique claim. An ambiguous acknowledgement is
# resolved by a read-only existence probe. Never relaunch into an existing path.
# A detached pilot can leave the notebook kernel READY. Check the actual GPU
# before uploading, then recheck in the launch kernel just before claiming.
GPU_GUARD = r"""
def v11_gpu_idle():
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
        # The notebook kernel can retain an idle CUDA context between jobs.
        # Only that kernel's own PID is exempt. Any other compute PID vetoes launch.
        compute_apps = [int(p.strip()) for p in query('compute-apps=pid').splitlines()]
        return [p for p in compute_apps if p != os.getpid()] == []
    except (ValueError, OSError, subprocess.SubprocessError):
        return False
"""

LAUNCH = (
    GPU_GUARD
    + r"""
def v11_launch(opts, worker):
    from pathlib import Path
    import hashlib, json, os, subprocess, sys, zipfile
    if os.name != 'posix' or Path.cwd() != Path('/content'):
        raise RuntimeError('wrong runtime directory')
    root = Path('/content') / ('v11_' + opts['tag'])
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
    # Keep one non-blocking advisory lock alive through the supervisor.
    import fcntl
    lock = os.open('/content/.kora_v11.lock', os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not v11_gpu_idle():
            raise RuntimeError('G4 became busy before launch')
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
                             start_new_session=True, close_fds=True, pass_fds=(lock,))
    finally:
        os.close(lock)
    print('V11_LAUNCHED_' + opts['tag'], flush=True)
v11_launch(__OPTIONS__, __WORKER__)
"""
)

SUPERVISOR = r"""
from pathlib import Path
import importlib.util, json, os, subprocess, sys
root = Path(__file__).resolve().parent
opts = json.loads((root/'run.json').read_text(encoding='utf8'))
if os.name != 'posix' or Path.cwd() != Path('/content') or root != Path('/content')/('v11_'+opts['tag']):
    raise RuntimeError('cloud-only supervisor')
try:
    missing = [k for k in ('numpy','tokenizers','matplotlib')
               if importlib.util.find_spec(k) is None]
    if missing:
        subprocess.run([sys.executable,'-m','pip','install','-q','--disable-pip-version-check',*missing],
                       check=True, timeout=600)
    child = [sys.executable,'-B','-u',str(root/'pilot_v11_kora_v3_moe_freeze.py'),*opts['argv']]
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
    p.add_argument(
        "--keep-forever", action="store_true", help="required with --execute, including resume"
    )
    g = p.add_mutually_exclusive_group()
    g.add_argument("--resume", type=checked_tag, help="reattach without uploading or relaunching")
    g.add_argument("--tag", type=checked_tag)
    p.add_argument("--poll-sec", type=int, default=20)
    p.add_argument("--progress-sec", type=int, default=120)
    a = p.parse_args(argv)
    if a.execute and not (a.session and a.config and a.keep_forever):
        p.error("--execute requires --config, --session and --keep-forever")
    if not a.execute:
        a.keep_forever = True
    if not 1 <= a.poll_sec <= 120 or a.progress_sec < 1:
        p.error("invalid polling interval")
    if a.session and not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}", a.session):
        p.error("invalid existing session name")
    return check_arena(a)


def command(a, *, sleep=None):
    """Resolve the CLI on PATH at execution time. Retry only known read-only probes."""
    if not a.execute or not a.keep_forever or not a.config or not a.session:
        raise ValueError("execution needs a selected existing session")
    cli = shutil.which("colab")
    if not cli:
        raise FileNotFoundError("colab was not found on PATH")
    pause = time.sleep if sleep is None else sleep

    def call(op, *parts, timeout):
        if not a.execute or not a.keep_forever or op not in OPERATIONS:
            raise ValueError("outside the existing-session allowlist")
        readonly = (op == "status" and not parts) or (
            op == "exec"
            and len(parts) == 4
            and parts[0] == "-f"
            and Path(parts[1]).name in READ_PROBES
            and parts[2] == "--timeout"
        )
        argv = [cli, "--config", a.config, op, "-s", a.session, *parts]
        retries = MAX_RETRIES if readonly else 0
        for attempt in range(retries + 1):
            result = subprocess.run(
                argv,
                timeout=timeout,
                capture_output=True,
                encoding="utf8",
                errors="replace",
                shell=False,
            )
            text = result.stdout + "\n" + result.stderr
            lost = "connection was lost" in text.casefold()
            if lost and attempt < retries:
                pause(PROBE_DELAY)
                continue
            if result.returncode or lost:
                reason = "Connection was lost" if lost else f"exit {result.returncode}"
                raise RuntimeError(f"{op} transport failed ({reason})")
            return text

    return call


def idle(text):
    """Reject ambiguous, busy, non-G4 and CPU status responses."""
    statuses = re.findall(r"\bStatus:\s*([^\s|]+)", text, re.I)
    gpu = re.search(
        r"\bgpu-g4(?=[\s|_-]|$)|\bHardware:[^|\n]*\b(?:G4|RTX[ -]+PRO[ -]+6000)\b", text, re.I
    )
    other = re.search(r"\b(?:A100|L4|V100|T4|H100|H200|B200|P100|TPU|CPU)\b", text, re.I)
    busy = re.search(
        r"\b(?:busy|running|unavailable|disconnected|terminated|pending)\b", text, re.I
    )
    hardware = re.findall(r"\bHardware:\s*([^|\n]+)", text, re.I)
    if hardware and (
        len(hardware) != 1 or not re.search(r"\b(?:G4|RTX[ -]+PRO[ -]+6000)\b", hardware[0], re.I)
    ):
        return False
    return bool(
        len(statuses) == 1
        and statuses[0].upper() in ("READY", "IDLE")
        and gpu
        and not other
        and not busy
    )


def write_bundle(path):
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for name in PAYLOAD:
            z.write(HERE / name, name)


def execute_file(call, root, filename, code, timeout=20):
    with tempfile.TemporaryDirectory(dir=root) as temp:
        script = Path(temp) / filename
        script.write_text(code, encoding="utf8")
        return call("exec", "-f", str(script), "--timeout", str(timeout), timeout=timeout + 15)


def directory_absent(call, root, remote, tag):
    marker = "V11_DIRECTORY_" + tag + " "
    code = GPU_GUARD + (
        "from pathlib import Path as _v11_path\n"
        "try:\n"
        f"    _v11_path({remote!r}).lstat()\n"
        "except FileNotFoundError:\n"
        f"    print({marker!r}+('ABSENT' if v11_gpu_idle() else 'BUSY'),flush=True)\n"
        "else:\n"
        f"    print({marker!r}+'PRESENT',flush=True)\n"
    )
    reply = execute_file(call, root, "exists.py", code)
    matches = [line.strip() for line in reply.splitlines() if line.strip().startswith(marker)]
    if matches == [marker + "ABSENT"]:
        return True
    if matches == [marker + "BUSY"]:
        raise RuntimeError("an idle G4 with no active GPU workload is required")
    if matches == [marker + "PRESENT"]:
        return False
    raise RuntimeError("no unambiguous directory probe")


def launch(a, call, root, tag, remote, sleep, record):
    if not idle(call("status", timeout=20)):
        raise RuntimeError("choose an existing idle G4 runtime")
    if not directory_absent(call, root, remote, tag):
        raise FileExistsError("run already claimed, use --resume " + tag)
    with tempfile.TemporaryDirectory(dir=root) as directory:
        path = Path(directory) / "source.zip"
        write_bundle(path)
        opts = dict(
            tag=tag,
            source_sha=source_sha(HERE),
            archive_sha=digest(path),
            models=a.models,
            payload=list(PAYLOAD),
            argv=pilot_argv(a, tag),
        )
        call("upload", str(path), remote + ".zip", timeout=60)
    sleep(3)
    code = LAUNCH.replace("__OPTIONS__", repr(opts)).replace("__WORKER__", repr(SUPERVISOR))
    try:
        reply = execute_file(call, root, "launch.py", code, timeout=60)
        if [line.strip() for line in reply.splitlines()].count("V11_LAUNCHED_" + tag) != 1:
            raise RuntimeError("launch acknowledgement lost")
        record("launch", attempt=1)
        return
    except Exception as exc:
        record("launch_unconfirmed", attempt=1, error=str(exc)[:180])
    # Never replay launch.py. Only an observed claim, or a temporarily
    # unavailable directory probe, may transition to read-only polling.
    try:
        absent = directory_absent(call, root, remote, tag)
    except Exception as exc:
        record("unknown_directory", error=str(exc)[:180])
        return
    if absent:
        raise RuntimeError("launch not acknowledged and no job claimed; launch was not replayed")
    record("claimed_directory")


def check_state(state, tag, expected_sha, models=None):
    if (
        state.get("tag") != tag
        or state.get("source_sha") != expected_sha
        or state.get("status") not in ("running", "complete", "error")
        or not isinstance(state.get("models"), list)
        or select_models(state["models"]) != state["models"]
        or (models is not None and models != state["models"])
    ):
        raise ValueError("unrelated or malformed job state")
    prefix = state.get("completed", [])
    if not isinstance(prefix, list) or state["models"][: len(prefix)] != prefix:
        raise ValueError("invalid completed prefix")
    if state["status"] == "complete" and prefix != state["models"]:
        raise ValueError("premature completion")
    return state


def read_state(call, root, remote, tag, sha, models, kernel=False):
    tmp = root / "state.part.json"
    try:
        if kernel:
            marker = "V11_HEARTBEAT_" + tag + " "
            code = (
                "from pathlib import Path as _v11_status\n"
                f"print({marker!r}+_v11_status({remote + '/state.json'!r}).read_text(encoding='utf8'),flush=True)\n"
            )
            reply = execute_file(call, root, "kernel_heartbeat.py", code)
            if marker not in reply:
                raise RuntimeError("kernel heartbeat missing")
            state, _ = json.JSONDecoder().raw_decode(reply.rsplit(marker, 1)[1].lstrip())
            tmp.write_text(json.dumps(state), encoding="utf8")
        else:
            call("download", remote + "/state.json", str(tmp), timeout=20)
        if tmp.stat().st_size > 64 * 1024:
            raise ValueError("oversized job state")
        state = check_state(json.loads(tmp.read_text(encoding="utf8")), tag, sha, models)
        tmp.replace(root / "state.json")
        return state
    finally:
        tmp.unlink(missing_ok=True)


def validate_metrics(row, cost, meta):
    """Reject numerical garbage and mismatched denominators before publishing a snapshot."""
    if (
        meta.get("cache_schema") != "bytejepa-frontier-1"
        or meta.get("cache_status") != "verified_cache"
        or not re.fullmatch(r"[a-f0-9]{64}", meta.get("cache_sha256", ""))
        or meta.get("mib") not in (256, 512)
        or meta.get("train_bytes") != meta["mib"] * 2**20
    ):
        raise ValueError("invalid immutable cache evidence")
    for field in (
        "params",
        "active_params",
        "router_params",
        "all_expert_matrix_token",
        "main_params",
        "mtp_params",
        "flops_token",
        "matrix_plus_conv_token",
        "train_total_matrix_token",
        "kv_all_bf16_bytes",
        "mtp_k",
        "fast_bf16_bytes",
        "kv_local_bf16_bytes",
        "window_matrix_plus_conv_token",
        "window_train_matrix_token",
    ):
        if int(cost[field]) != row["cost"][field]:
            raise ValueError("metric and CSV costs disagree")
    for metric, field in (("bpb", "weighted_bpb"), ("rare_bpb", "rare_bpb")):
        values = {k: v[metric] for k, v in row["domains"].items()}
        if not all(
            isinstance(z, (int, float)) and math.isfinite(z) and z >= 0.0 for z in values.values()
        ):
            raise ValueError("missing or nonfinite BPB")
        expected = 0.45 * values["en"] + 0.30 * values["cosmo"] + 0.25 * values["code"]
        if not math.isclose(expected, row[field], rel_tol=1e-10, abs_tol=1e-12):
            raise ValueError("Mix BPB disagreement")
    opt = row["train"]["optimizer"]
    upgraded = row["cost"]["model"] != NAMES[0]
    expected_sinkhorn = (dict(gamma=0.98, base_lr=0.0004, engram_mult=5, steps=11,
                               momentum=0.95, tau=0.001, eps=1e-20, weight_decay=0.0)
                         if upgraded else None)
    if (any(opt[k] is not upgraded for k in ("headwise_qk", "normuon", "cwd"))
            or not opt["tied_head"] or opt["routers"] != "AdamW"
            or opt["router_weight_decay"] != 0.03 or opt["bias_norm_weight_decay"] != 0
            or opt["adam_peak"] != 0.0004 or opt["muon_peak"] != 0.02
            or opt["sinkhorn"] != expected_sinkhorn):
        raise ValueError("wrong optimizer recipe")
    draft = row["draft"]
    if row["cost"]["model"] == NAMES[4]:
        if (draft != {"applicable": False, "k": 0} or row["train"]["draft_loss_by_depth"]
                or row["train"]["main_anchor_mtp_gate_hit"][2] is not None):
            raise ValueError("unexpected draft data on E4")
    else:
        if draft.get("applicable") is not True or draft.get("k") != 1 or draft.get("prefixes", 0) <= 0:
            raise ValueError("missing one-draft acceptance")
        rate = draft["first_accepted"] / draft["prefixes"]
        if (not 0.0 <= rate <= 1.0 or draft["first_rate"] != rate
                or draft["mean_tokens_per_verification"] != 1.0 + rate
                or len(row["train"]["draft_loss_by_depth"]) != 1):
            raise ValueError("invalid one-draft acceptance")
    if row["train"]["tok_s"] <= 0.0 or not math.isfinite(row["train"]["tok_s"]):
        raise ValueError("invalid training speed")


def validate_curve(row, meta):
    t = row["train"]
    history = t["history"]
    if (
        t["steps"] != len(history)
        or not history
        or t["steps"] != meta["steps"]
        or t["compiled"] != meta["compile"]
        or t["tokens"] != meta["train_tokens"]
        or t["schedule_sha"] != meta["schedule_sha"]
        or not re.fullmatch(r"[a-f0-9]{64}", t["schedule_sha"])
        or not re.fullmatch(r"[a-f0-9]{64}", meta["validation_probe"]["sha256"])
        or not math.isfinite(t["seconds"])
        or t["seconds"] <= 0
    ):
        raise ValueError("unmatched training schedule or validation probe")
    previous = {"seconds": 0.0, "tokens": 0, "train_seconds": 0.0}
    for i, point in enumerate(history, 1):
        if (
            point["step"] != i
            or point.get("retries") not in (0, 1)
            or point["steps"] != t["steps"]
            or not all(
                math.isfinite(point[k]) and point[k] > previous[k]
                for k in ("seconds", "tokens", "train_seconds")
            )
            or not all(
                math.isfinite(point[k]) and point[k] >= 0
                for k in ("objective", "main", "gradient_norm")
            )
            or point["train_seconds"] > point["seconds"]
            or point["seconds"] > t["seconds"]
        ):
            raise ValueError("invalid step curve")
        previous = point
    if (not math.isclose(t["all_tok_s"], t["tokens"] / t["seconds"], rel_tol=1e-10)
            or not math.isclose(previous["train_seconds"], t["train_seconds"], rel_tol=1e-10)):
        raise ValueError("inconsistent wall-clock ledger")
    if previous["tokens"] != t["tokens"]:
        raise ValueError("incomplete curve coverage")
    validation = t["validation"]
    expected = sorted({round(i * t["steps"] / 20) for i in range(21)})
    if [v["step"] for v in validation] != expected:
        raise ValueError("incomplete fixed validation series")
    end = -1.0
    for point in validation:
        step = point["step"]
        domains = point["domains"]
        weighted = 0.45 * domains["en"] + 0.30 * domains["cosmo"] + 0.25 * domains["code"]
        if (
            point["tokens"] != (history[step - 1]["tokens"] if step else 0)
            or not end < point["seconds"] <= t["seconds"]
            or (step and point["seconds"] < history[step - 1]["seconds"])
            or (step < len(history) and point["seconds"] > history[step]["seconds"])
            or set(domains) != {"en", "cosmo", "code", "wiki"}
            or not all(math.isfinite(x) and x >= 0.0 for x in domains.values())
            or not math.isclose(weighted, point["mix_bpb"], rel_tol=1e-10)
        ):
            raise ValueError("invalid probe data or elapsed time")
        end = point["seconds"]
    validate_dispatch(row, meta)


def validate_dispatch(row, meta):
    """Match router evidence to the arm, exact valid count, batch and chosen backend."""
    train, name = row["train"], row["cost"]["model"]
    plan, health = train["dispatch"], train["moe_health"]
    path = plan["path"]
    if plan["requested"] != meta["dispatch"] or health["dropped"] != 0:
        raise ValueError("unexpected dispatch request or lost tokens")
    if name not in SPARSE:
        if path != "dense" or health["applicable"] or health["layers"] or plan["preflight"]:
            raise ValueError("dense arm must have no router")
        return
    if (
        path not in {"grouped", "tiled", "padded", "exact"}
        or not health["applicable"]
        or (plan["requested"] != "auto" and path != plan["requested"])
        or (path == "exact" and meta["compile"])
        or (plan["requested"] == "auto" and path not in {"grouped", "tiled"})
        or (plan["requested"] == "auto" and path == "tiled" and not plan["fallback"])
    ):
        raise ValueError("invalid sparse backend")
    layers = health["layers"]
    tokens = train["tokens"]
    if (
        set(layers) != {str(i) for i in SITES}
        or health["valid_assignments"] != TOP_K * len(SITES) * tokens
        or health["assignments"] != TOP_K * len(SITES) * train["steps"] * meta["batch"] * 1024
        or health["executed_rows"] < health["assignments"]
        or not math.isclose(
            health["padding_fraction"],
            health["executed_rows"] / health["assignments"] - 1.0,
            abs_tol=1e-12,
        )
        or health["retries"] != sum(pt["retries"] for pt in train["history"])
        or (path != "padded" and health["retries"])
        or not 0 <= health["router_churn"] <= 1
        or len(health["domain_probes"]) != 4 * len(train["validation"])
    ):
        raise ValueError("inconsistent assignment, padding, churn or retry counters")
    if path in ("exact", "grouped"):
        if (plan["layout"] != path or plan["capacity"] is not None or plan["initial_capacity"] is not None
                or plan["capacity_changes"] or health["discarded_candidate_rows"] or plan["fallback"]):
            raise ValueError("unexpected dispatch replay state")
        overhead = health["executed_rows"] - health["assignments"]
        if (path == "exact" and overhead != 0) or (path == "grouped" and (
                health["executed_rows"] % 16 or overhead > 16 * EXPERTS * len(SITES) * train["steps"])):
            raise ValueError("inconsistent physical row count")
    if path == "tiled":
        assignments = meta["batch"] * 1024 * TOP_K
        height = math.ceil(assignments / (4 * EXPERTS) / 16) * 16
        tiles = (assignments + (height - 1) * EXPERTS) // height
        if (plan["initial_capacity"] is not None or plan["capacity"] is not None
                or plan["capacity_changes"] or plan["layout"] != "tiled"
                or health["executed_rows"] != tiles * height * len(SITES) * train["steps"]
                or health["discarded_candidate_rows"] != 0):
            raise ValueError("inconsistent tiled BMM work ledger")
    if path == "padded":
        # Reconstruct the physical work from the known shape and retry history.
        # This is deliberately independent of the model's PyTorch implementation.
        n = meta["batch"] * 1024
        assignments = n * TOP_K
        capacity = min(n, math.ceil(1.25 * assignments / EXPERTS / 16) * 16)
        height = math.ceil(assignments / (4 * EXPERTS) / 16) * 16
        tiles = (assignments + (height - 1) * EXPERTS) // height
        changes, last_retry, expected = [], -100, 0
        for point in train["history"]:
            if point["retries"]:
                if changes:
                    raise ValueError("fixed tiles cannot overflow")
                expected += assignments
                if point["step"] - last_retry <= 32:
                    changes.append(
                        dict(
                            after_step=point["step"],
                            layout="tiled",
                            tiles=tiles,
                            rows_per_tile=height,
                        )
                    )
                last_retry = point["step"]
            else:
                expected += tiles * height if changes else capacity * EXPERTS
        if (
            plan["initial_capacity"] != capacity
            or plan["capacity_changes"] != changes
            or plan["layout"] != ("tiled" if changes else "per_expert")
            or plan["capacity"] != (None if changes else capacity)
            or health["executed_rows"] != expected * len(SITES)
            or health["discarded_candidate_rows"]
            != capacity * EXPERTS * len(SITES) * health["retries"]
        ):
            raise ValueError("inconsistent padded BMM work ledger")
    for d in layers.values():
        counts = d["counts"]
        if (
            len(counts) != EXPERTS
            or sum(counts) != tokens * TOP_K
            or not all(type(v) is int and 0 <= v <= tokens for v in counts)
            or d["dead_experts"] != counts.count(0)
            or not 1 - 1e-8 <= d["effective_experts"] <= EXPERTS + 1e-8
            or not math.isclose(d["max_mean"], max(counts) * EXPERTS / sum(counts))
            or not all(
                math.isfinite(d[k]) and d[k] >= 0.0
                for k in ("cv", "routed_rms", "shared_rms", "margin", "mean_step_max_mean")
            )
            or not 0.49999 <= d["top_probability"] <= 1.00001
            or len(d["bias"]) != EXPERTS
            or len(d["ema"]) != EXPERTS
            or not all(-6 <= z <= 6 for z in d["bias"])
            or not all(-1.00001 <= z <= 4.00001 for z in d["ema"])
        ):
            raise ValueError("invalid layer telemetry")
    for key in (
        "max_mean",
        "cv",
        "effective_experts",
        "shared_rms",
        "routed_rms",
        "mean_step_max_mean",
        "mean_step_cv",
        "mean_step_effective",
    ):
        if not math.isclose(health[key], sum(r[key] for r in layers.values()) / len(layers)):
            raise ValueError("expert health aggregate disagrees with layer telemetry")
    dead = sum(d["dead_after_warmup"] for d in layers.values())
    if health["dead_after_warmup"] != dead or health["review_required"] != bool(
        dead or any(d["consecutive_over_two"] >= 20 for d in layers.values())
    ):
        raise ValueError("inconsistent dead-expert or imbalance flag")
    if path != "grouped":
        if plan["preflight"] is not None:
            raise ValueError("unexpected grouped qualification")
        return
    report = plan["preflight"]
    expected = {
        (layout, backend)
        for layout in ("uneven", "collapsed", "balanced")
        for backend in (("eager", "inductor") if meta["compile"] else ("eager",))
    }
    if (
        not report
        or report["api"] != "torch.nn.functional.grouped_mm"
        or not report["native"]
        or report["device"] != "cuda"
        or report["dtype"] != "torch.bfloat16"
        or report["tokens"] != meta["batch"] * 1024
        or report["dim"] != 512
        or report["width"] != ROUTED_WIDTHS[name]
        or len(report["cases"]) != len(expected)
        or {(c["layout"], c["backend"]) for c in report["cases"]} != expected
    ):
        raise ValueError("missing grouped_mm qualification")
    base, rem = divmod(meta["batch"] * 1024 * TOP_K, EXPERTS)
    layout_sizes = {
        "uneven": (0, 1, 15, 16, 17, 0, 3, 31, 32, 0, 13, 0),
        "balanced": tuple(base + int(i < rem) for i in range(EXPERTS)),
        "collapsed": tuple(meta["batch"] * 1024 if i in (1, 8) else 0 for i in range(EXPERTS)),
    }
    for case in report["cases"]:
        lengths = case["lengths"]
        if (
            len(lengths) != EXPERTS
            or tuple(lengths) != layout_sizes[case["layout"]]
            or case["extent"] != 16 * ((sum(lengths) + 15) // 16 + EXPERTS + 1)
            or min(lengths) < 0
            or not 0 < case["last_offset"] < case["extent"]
            or case["last_offset"] != sum(max(16, ((n + 15) // 16) * 16) for n in lengths)
            or case["extent"] % 16
            or (case["layout"] == "collapsed" and lengths.count(0) != EXPERTS - TOP_K)
            or (case["layout"] == "uneven" and 0 not in lengths)
            or set(case["errors"]) != {"Y", "dX", "dW_up", "dW_down"}
            or not all(
                0 <= z["relative_l2"] <= 0.02 and math.isfinite(z["max_abs"]) and z["max_abs"] >= 0
                for z in case["errors"].values()
            )
        ):
            raise ValueError("unverified grouped_mm forward or backward")


def validate_zip(path, final, tag, sha, models):
    if path.stat().st_size > MAX_BYTES:
        raise ValueError("archive too large")
    with zipfile.ZipFile(path) as z:
        names = set(z.namelist())
        if (
            len(names) != len(z.namelist())
            or not names <= set(REPORTS)
            or "state.json" not in names
            or sum(i.file_size for i in z.infolist()) > MAX_BYTES
            or z.testzip()
        ):
            raise ValueError("unexpected archive inventory")
        state = check_state(json.loads(z.read("state.json")), tag, sha, models)
        completed = state.get("completed", [])
        if not final and not completed:
            return 0
        if final and (names != set(REPORTS) or state["status"] != "complete"):
            raise ValueError("incomplete final archive")
        if not set(REPORTS[:6]) <= names:
            raise ValueError("missing snapshot payload")
        meta = json.loads(z.read("manifest.json"))
        results = json.loads(z.read("results.json"))
        ci = json.loads(z.read("bootstrap.json"))
        if json.loads(z.read("wall_clock.json")) != no_mtp_report(results):
            raise ValueError("inconsistent E4/E1 timing report")
        costs = list(csv.DictReader(io.StringIO(z.read("costs.csv").decode("utf8"))))
        if (
            meta["run_id"] != tag
            or meta["dispatch"] not in ("auto", "grouped", "tiled", "padded", "exact")
            or not all(meta.get(k) for k in ("clock", "precision", "optimizer"))
            or not (1 <= meta["batch"] <= 64 and 0 <= meta["seed"] < 2**63)
            or "BLACKWELL" not in meta["gpu"].upper()
            or "RTX PRO 6000" not in meta["gpu"].upper()
            or not re.fullmatch(r"[a-f0-9]{64}", meta.get("tokenizer_sha", ""))
            or meta["source_sha"] != sha
            or meta["models"] != models
            or list(results) != completed
            or [row["model"] for row in costs] != completed
            or ci["draws"] != 5000
            or len(ci["comparisons"]) != len(completed) * (len(completed) - 1) // 2
        ):
            raise ValueError("inconsistent results")
        for comparison in ci["comparisons"].values():
            interval = comparison["weighted"]["bpb"]
            lo, hi = interval["ci95"]
            if (
                interval["valid_draws"] != 5000
                or lo > hi
                or not all(math.isfinite(z) for z in (lo, hi, interval["delta"]))
            ):
                raise ValueError("invalid paired interval")
        for model, cost in zip(completed, costs, strict=True):
            result = results[model]
            if result.get("synthetic"):
                raise ValueError("synthetic result in G4 snapshot")
            k = int(model != NAMES[4])
            total, active, matrix_canon, training = EXPECTED[model]
            guard = result["bayes"]
            if (
                guard.get("applicable") is not True
                or guard["mode"] != "copydoc"
                or set(guard["domains"]) != {"en", "cosmo", "code", "wiki", "overwrite"}
            ):
                raise ValueError("missing CopyDoc calibration")
            if (
                result["train"]["tokens"] != meta["train_tokens"]
                or set(result["benchmarks"]) != {"arc", "hella", "piqa", "lambada", "human", "mbpp"}
                or set(result["domains"]) != {"en", "cosmo", "code", "wiki"}
                or int(cost["params"]) != total
                or int(cost["active_params"]) != active
                or int(cost["router_params"]) != (49152 if model in SPARSE else 0)
                or int(cost["all_expert_matrix_token"])
                != matrix_canon - 98304 + 2 * (total - active)
                or int(cost["mtp_k"]) != k
                or int(cost["main_params"]) != total - k * 3672704
                or int(cost["mtp_params"]) != k * 3672704
                or int(cost["matrix_plus_conv_token"]) != matrix_canon
                or int(cost["flops_token"]) != matrix_canon - 98304
                or int(cost["kv_all_bf16_bytes"]) != (6815744 if model == NAMES[3] else 12845056 + k * 1048576)
                or int(cost["fast_bf16_bytes"]) != (16384 if model == NAMES[2] else 0)
                or int(cost["local_window"]) != (256 if model == NAMES[3] else 0)
                or int(cost["window_matrix_plus_conv_token"]) != matrix_canon - (14155776 if model == NAMES[3] else 0)
                or int(cost["window_train_matrix_token"]) != training - (42467328 if model == NAMES[3] else 0)
                or result["train"]["attention"]["window"] != (256 if model == NAMES[3] else None)
                or result["train"]["attention"]["local_layers"] != ([0, 1, 2, 4, 5, 6, 8, 9, 10] if model == NAMES[3] else [])
                or result["train"]["attention"]["block_masks"] != (int(meta["compile"]) * (1 + int(model == NAMES[3])))
                or result["train"]["optimizer"]["headwise_qk"] != (model != NAMES[0])
                or int(cost["train_total_matrix_token"]) != training
                or result["draft"]["k"] != k
                or result["cost"]["model"] != model
                or (meta["compile"] and result["train"]["attention"]["attn"] != "flex")
            ):
                raise ValueError("incomplete model result")
            validate_metrics(result, cost, meta)
            validate_curve(result, meta)
            if [x["tokens"] for x in results[completed[0]]["train"]["history"]] != [
                x["tokens"] for x in result["train"]["history"]
            ]:
                raise ValueError("unmatched per-step training exposure")
        if not final:
            return len(completed)
        for name in PLOTS:
            img = z.read(name)
            if not img.startswith(b"\x89PNG\r\n\x1a\n") or img[-8:-4] != b"IEND":
                raise ValueError("invalid plot")
        return len(completed)


def fetch(call, root, remote, final, tag, sha, models, minimum=0):
    dest = root / ("compact.zip" if final else "progress.zip")
    tmp = dest.with_suffix(".part.zip")
    try:
        call("download", remote + "/" + dest.name, str(tmp), timeout=90 if final else 25)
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
    remote = "/content/v11_" + tag
    sha = source_sha(HERE)
    start = clock()
    root.mkdir(exist_ok=True, parents=True)

    def record(event, **extra):
        line = json.dumps(dict(event=event, tag=tag, elapsed=round(clock() - start, 3), **extra))
        print(line, flush=True)
        with (root / "events.jsonl").open("a", encoding="utf8") as log:
            log.write(line + "\n")

    record("resume" if a.resume else "start", kept=True, billing_continues=True)
    models = None if a.resume else a.models
    if not a.resume:
        launch(a, call, root, tag, remote, sleep, record)
    next_beat = clock() + HEARTBEAT_SECONDS
    retry_at = 0.0
    next_progress = clock() + a.progress_sec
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
                retry_at = clock() + RETRY_SECONDS
                record("kernel_heartbeat_error", error=str(exc)[:180])
        if state is None:
            try:
                state = read_state(call, root, remote, tag, sha, models)
            except Exception as exc:
                failures += 1
                record("state_download_error", attempt=failures, error=str(exc)[:180])
                if failures >= 8:
                    raise RuntimeError("no valid status, reconnect with --resume " + tag) from exc
                sleep(min(2**failures, a.poll_sec, max(0.0, max(next_beat, retry_at) - clock())))
                continue
        failures = 0
        if models is None:
            models = state["models"]
            record("attached", models=models)
        record(
            "remote", status=state["status"], stage=state.get("stage"), detail=state.get("detail")
        )
        count = len(state.get("completed", []))
        if state["status"] == "complete":
            break
        if state["status"] == "error":
            snapshot(count)
            raise RuntimeError(state.get("error", "pilot failed"))
        if (count > last_snapshot or clock() >= next_progress) and max(
            next_beat, retry_at
        ) - clock() > 25:
            snapshot(count)
            next_progress = clock() + a.progress_sec
        sleep(min(a.poll_sec, max(0.0, max(next_beat, retry_at) - clock())))
    for attempt in range(MAX_RETRIES + 1):
        try:
            path = fetch(call, root, remote, True, tag, sha, models)
            record("complete", kept=True, billing_continues=True, compact_sha=digest(path))
            return path
        except Exception as exc:
            record("compact_download_error", attempt=attempt + 1, error=str(exc)[:180])
            if attempt == MAX_RETRIES:
                raise
            sleep(2 ** (attempt + 1))


def check_audit():
    report = json.loads((HERE / "audit.json").read_text(encoding="utf8"))
    if (
        report["status"] != "PASS"
        or report["source_sha"] != source_sha(HERE)
        or report.get("summary", {}).get("finite_updates", 0) < 60
        or report["summary"].get("m1_parity") is not True
        or report["summary"].get("cuda_executed") is not False
        or report.get("cu") != 0
        or report.get("cli_calls") != 0
        or report["summary"].get("dropped") != 0
        or report["summary"].get("dispatch_max", 1.0) > 1e-5
        or report["summary"].get("muon_max", 1.0) > 1e-6
        or report["summary"].get("leakage") != 0.0
        or report["summary"].get("cache_max", 1.0) > 1e-5
        or report["summary"].get("bf16_cache_max", 1.0) > 1e-5
        or report["summary"].get("native_compile_flex") is not True
        or report["summary"].get("torch214_grouped") is not True
        or report["summary"].get("associative_recall") != 64
        or report["summary"].get("failed") != 0
        or report.get("language", {}).get("cyrillic") != 0
        or any(report["sources"].get(k) != digest(HERE / k) for k in (*PAYLOAD, *LOCAL))
    ):
        raise RuntimeError("run the offline CPU audit on this version")


def main(argv=None):
    args = options(argv)
    if not args.execute:
        print("Offline dry run. Existing runtime retained. No transport.")
        print(
            json.dumps(
                dict(
                    models=args.models,
                    mib=args.mib,
                    resume=args.resume,
                    keep_forever=args.keep_forever,
                    compile=args.compile,
                    reuse_data_from=args.reuse_data_from,
                    batch=args.batch,
                    seed=args.seed,
                    tag=args.tag,
                    dispatch=args.dispatch,
                )
            )
        )
        return
    check_audit()
    tag = args.resume or args.tag or uuid.uuid4().hex[:12]
    return drive(args, command(args), HERE / ("run_" + tag), tag=tag)


if __name__ == "__main__":
    main()
