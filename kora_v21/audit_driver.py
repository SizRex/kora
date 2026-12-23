"""In-process transport and atomic snapshot fault tests. No runtime is contacted."""
from __future__ import annotations

import argparse
import ast
from contextlib import redirect_stdout, redirect_stderr
import io
import json
from pathlib import Path
import shutil
import zipfile
from unittest.mock import patch

import pilot_v7_kora_v21 as pilot
import run_v7_kora_v21 as driver
import v7_data as data
from v7_contract import NAMES, PAYLOAD, PLOTS, source_sha, checked_reuse
from v7_costs import write_csv
from v7_eval import bootstrap
from audit_protocol import rejects

ROOT = Path(__file__).resolve().parent


def driver_checks(tmp, results, ci, costs, figures):
    assert driver.OPERATIONS == frozenset(("status", "upload", "exec", "download"))
    assert driver.HEARTBEAT_SECONDS == 300 and driver.MAX_RETRIES == 4
    args = driver.options(["--models", *[n[:2] for n in results], "--progress-sec", "90"])
    alt = driver.options(["--models", "A1", "A5", "--mib", "512", "--no-compile",
                          "--reuse-data-from", "/content/shared_cache_v6"])
    parsed = pilot.options(driver.pilot_argv(alt, "abc"))
    assert not parsed.compile and parsed.mib == 512 and parsed.models == [NAMES[1], NAMES[-1]]
    assert args.keep_forever and args.compile and not args.execute
    rejects(ValueError, driver.select_models, ["A1", "A1"])
    rejects(ValueError, driver.select_models, ["A9"])
    rejects(argparse.ArgumentTypeError, driver.checked_tag, "../invalid")
    rejects(argparse.ArgumentTypeError, checked_reuse, "/content/v6_x/../redirect")
    with redirect_stderr(io.StringIO()):
        for flags in (["--no-keep-forever"], ["--execute"], ["--session", "--other"], ["--mib", "128"]):
            rejects(SystemExit, driver.options, flags)
    with patch.object(driver, "command", side_effect=AssertionError("dry run constructed transport")):
        driver.main(["--models", "A2"])
    args.keep_forever = False
    rejects(ValueError, driver.drive, args, None, tmp/"fail")
    args.keep_forever = True
    assert driver.idle("Status: READY | Hardware: G4")
    assert driver.idle("gpu-g4-s-fake | Status: IDLE")
    assert not driver.idle("Status: READY | Hardware: A100")
    assert not driver.idle("Status: READY | Hardware: G4 | Status: BUSY")
    ast.parse(driver.SUPERVISOR)
    sha, tag = source_sha(ROOT), "offline"
    remote = "/content/v7_"+tag
    names = list(results)
    server = tmp/"mock_server"
    server.mkdir(exist_ok=True)
    reporter = pilot.Reports(server, tag, sha, names)
    data.save(server/"manifest.json", dict(run_id=tag, source_sha=sha, models=names,
                                          train_tokens=next(iter(results.values()))["train"]["tokens"],
                                          compile=False))
    reporter.emit("training", step=1)
    states = [(server/"state.json").read_bytes()]
    archives = [(server/"progress.zip").read_bytes()]
    for i, name in enumerate(names, 1):
        subset = {n: results[n] for n in names[:i]}
        data.save(server/"results.json", subset)
        data.save(server/"bootstrap.json", bootstrap(subset))
        write_csv(server/"costs.csv", costs[:i])
        previous = (server/"progress.zip").read_bytes()
        saved_state = (server/"state.json").read_bytes()
        if i == 2:
            with patch.object(zipfile.ZipFile, "testzip", return_value="results.json"):
                rejects(ValueError, reporter.emit, "measured", model=name)
            assert (server/"progress.zip").read_bytes() == previous
            assert (server/"state.json").read_bytes() == saved_state
            assert not (server/"progress.part.zip").exists()
        reporter.emit("measured", model=name)
        assert driver.validate_zip(server/"progress.zip", False, tag, sha, names) == i
        states.append((server/"state.json").read_bytes())
        archives.append((server/"progress.zip").read_bytes())
        if i != len(names):
            reporter.emit("training", model=names[i])
            assert (server/"progress.zip").read_bytes() == archives[-1]
    assert ci == json.loads((server/"bootstrap.json").read_bytes())
    for name in PLOTS:
        shutil.copyfile(figures/name, server/name)
    reporter.emit("finished", status="complete")
    complete = (server/"state.json").read_bytes()
    rejects(ValueError, driver.validate_zip, server/"compact.zip", True, "stale", sha, names)
    rejects(ValueError, driver.validate_zip, server/"compact.zip", True, tag, "bad_sha", names)
    rejects(ValueError, driver.validate_zip, server/"progress.zip", True, tag, sha, names)

    class Wire:
        def __init__(self, mode):
            self.mode, self.now, self.claimed = mode, 0., mode == "collision"
            self.calls, self.launches, self.beats, self.probes = [], [], [], []
            self.progress = self.finals = self.polls = 0
            self.started = self.uploaded = 0.

        def pause(self, seconds):
            assert seconds >= 0
            self.now += seconds

        def count(self):
            return min(len(names), int((self.now-self.started)//100))

        def state(self):
            if self.mode == "stale":
                return complete.replace(b"offline", b"unrelated")
            if self.mode == "worker_error":
                return json.dumps(dict(json.loads(states[1]), status="error", error="worker failed")).encode()
            return complete if self.now-self.started >= 675 else states[self.count()]

        def __call__(self, op, *parts, timeout):
            assert op in driver.OPERATIONS and timeout > 0
            self.calls.append(op)
            if op == "status":
                return {"busy": "Status: BUSY | Hardware: G4",
                        "wrong_gpu": "Status: READY | Hardware: A100"}.get(
                            self.mode, "Status: READY | Hardware: G4")
            if op == "upload":
                assert parts[1] == remote+".zip"
                with zipfile.ZipFile(parts[0]) as z:
                    assert tuple(z.namelist()) == PAYLOAD and not z.testzip()
                    for name in PAYLOAD:
                        assert z.read(name) == (ROOT/name).read_bytes()
                self.uploaded = self.now
                if self.mode == "upload_glitch":
                    raise ConnectionError("interrupted upload")
                return ""
            if op == "exec":
                script = Path(parts[1])
                code = script.read_text(encoding="utf-8")
                parsed = ast.parse(code)
                assert parts[0] == "-f"
                if script.name == "exists.py":
                    assert remote in code and "lstat" in code and "mkdir" not in code
                    self.probes.append(self.now)
                    if self.mode == "unknown" and self.launches:
                        raise ConnectionError("read unavailable")
                    if self.mode == "ambiguous" and self.launches:
                        return f"V7_DIRECTORY_{tag} ABSENT\nV7_DIRECTORY_{tag} PRESENT"
                    return "V7_DIRECTORY_"+tag+(" PRESENT" if self.claimed else " ABSENT")
                if script.name == "kernel_heartbeat.py":
                    assert "read_text" in code and "Popen" not in code and "write_text" not in code
                    self.beats.append(self.now-self.started)
                    if self.mode == "beat_glitch" and len(self.beats) == 1:
                        raise ConnectionError("mock heartbeat")
                    return "V7_HEARTBEAT_"+tag+" "+self.state().decode()
                assert script.name == "launch.py" and not self.claimed
                opts = ast.literal_eval(parsed.body[-1].value.args[0])
                assert opts["source_sha"] == sha and opts["models"] == names and opts["tag"] == tag
                assert pilot.options(opts["argv"]).models == names and "mkdir(exist_ok=False)" in code
                assert len(self.probes) == len(self.launches)+1
                self.launches.append(self.now)
                if (self.mode in ("absent", "unknown", "ambiguous") or
                    (self.mode == "retry" and len(self.launches) == 1)):
                    raise ConnectionError("simulated disconnect before claim")
                self.claimed = True
                self.started = self.now
                if self.mode == "lost_ack":
                    raise ConnectionError("simulated disconnect after atomic mkdir")
                return "V7_LAUNCHED_"+tag
            assert op == "download"
            src, path = parts[0], Path(parts[1])
            if src == remote+"/state.json":
                self.polls += 1
                if self.mode == "state_glitch" and self.polls <= 2:
                    raise ConnectionError("temporary state error")
                payload = self.state()
            elif src == remote+"/progress.zip":
                self.progress += 1
                payload = archives[self.count() if self.mode != "worker_error" else 1]
                if self.progress == 2:
                    payload = payload[:19]
                if self.progress == 3:
                    assert (path.parent/"progress.zip").read_bytes() in archives
            else:
                assert src == remote+"/compact.zip"
                self.finals += 1
                payload = (server/"compact.zip").read_bytes()
                if self.finals == 1 or self.mode == "final_corrupt":
                    payload = payload[:-15]
            path.write_bytes(payload)
            return ""

    histories = {}
    all_ops = []
    for mode in ("retry", "lost_ack", "resume", "beat_glitch", "state_glitch"):
        wire, work = Wire(mode), tmp/("client_"+mode)
        opts = driver.options(["--resume", tag, "--progress-sec", "90"]) if mode == "resume" else args
        path = driver.drive(opts, wire, work, clock=lambda: wire.now, sleep=wire.pause, tag=tag)
        assert path.read_bytes() == (server/"compact.zip").read_bytes()
        assert (work/"progress.zip").read_bytes() == archives[-1]
        assert not list(work.glob("*.part.*"))
        events = [json.loads(line)["event"] for line in (work/"events.jsonl").read_text().splitlines()]
        assert (events.count("progress_download_error") == 1 and events.count("compact_download_error") == 1
                and events[-1] == "complete")
        if mode == "resume":
            assert not wire.launches and not wire.probes and "status" not in wire.calls and "upload" not in wire.calls
            assert "attached" in events
        else:
            assert wire.launches[0]-wire.uploaded == 3.
            assert len(wire.launches) == (2 if mode == "retry" else 1)
        if mode == "lost_ack":
            assert "claimed_directory" in events and len(wire.probes) == 2
        assert wire.beats == ([300., 330., 600.] if mode == "beat_glitch" else [300., 600.]), wire.beats
        histories[mode] = dict(launch_seconds=wire.launches, probes=wire.probes,
                               heartbeat_seconds=wire.beats, final_attempts=wire.finals,
                               interrupted_progress_recovered=True)
        all_ops.extend(wire.calls)
    for mode in ("absent", "unknown", "ambiguous", "busy", "wrong_gpu", "collision", "upload_glitch"):
        wire, work = Wire(mode), tmp/("client_"+mode)
        work.mkdir()
        def start():
            driver.launch(args, wire, work, tag, remote, wire.pause, lambda *args, **kw: None)
        if mode in ("unknown", "ambiguous"):
            start()
            assert len(wire.launches) == 1
        else:
            rejects((RuntimeError, OSError), start)
            assert len(wire.launches) == (5 if mode == "absent" else 0)
        if mode == "absent":
            assert wire.launches == [3., 6., 12., 21., 33.] and len(wire.probes) == 6
        if mode in ("busy", "wrong_gpu", "collision"):
            assert "upload" not in wire.calls
        histories[mode] = dict(launch_seconds=wire.launches, probes=wire.probes)
        all_ops.extend(wire.calls)
    for mode in ("worker_error", "stale", "final_corrupt"):
        wire, work = Wire(mode), tmp/("client_"+mode)
        rejects((RuntimeError, zipfile.BadZipFile), driver.drive, args, wire, work,
                clock=lambda: wire.now, sleep=wire.pause, tag=tag)
        assert not (work/"compact.zip").exists() and not list(work.glob("*.part.*"))
        if mode == "final_corrupt":
            assert wire.finals == 5
        if mode == "stale":
            assert wire.polls == 8
        histories[mode] = dict(launch_seconds=wire.launches, polls=wire.polls, finals=wire.finals)
        all_ops.extend(wire.calls)
    assert set(all_ops) == driver.OPERATIONS and not {"stop", "new"}.intersection(all_ops)
    return dict(operations=sorted(set(all_ops)), stop_calls=all_ops.count("stop"), new_calls=all_ops.count("new"),
                keep_forever=True, scenarios=histories, real_cli_calls=0,
                atomic_snapshots=len(names), crc_fault_preserved_prior=True)


def check(*args):
    with redirect_stdout(io.StringIO()):
        return driver_checks(*args)
