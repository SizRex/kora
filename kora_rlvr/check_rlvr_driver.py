"""Fault-inject the existing-session driver with a virtual clock and a memory-only runtime."""
from __future__ import annotations

import ast
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import zipfile
from unittest.mock import patch

import run_kora_rlvr as driver
from rlvr_paths import HERE


def expect(error, fn):
    try:
        fn()
    except error:
        return
    raise AssertionError(f"expected {error}")


class FakeRuntime:
    def __init__(self, mode="normal", *, finish=650):
        self.now = 0.0
        self.mode, self.finish = mode, finish
        self.calls, self.events = [], []
        self.exists = mode == "occupied"
        self.launches = self.uploads = self.inspections = self.started = 0
        self.job = None
        self.heartbeat = []
        self.fail_report = True
        self.last_upload = None
        self.last_inspected = None

    def clock(self):
        return self.now

    def sleep(self, seconds):
        assert seconds > 0
        self.now += seconds

    def state(self):
        assert self.exists and self.job
        j = self.job
        names = ["summary.json", "source_probe.json"]
        if j["mode"] == "train":
            names += ["checkpoint.json", "metrics.jsonl"]
            if j["settings"]["evaluate"]:
                names += ["comparison.json", "eval_sft.json", "eval_rlvr.json"]
        files = {name: {"bytes": 3, "sha256": hashlib.sha256(b"{}\n").hexdigest()} for name in names}
        if self.mode == "bad_inventory":
            files["../malicious"] = files["summary.json"]
        return dict(run_id=j["run_id"], status="complete" if self.now >= self.finish else "running",
                    stage="train", source_sha256=j["source_sha256"], keep_forever=True, files=files,
                    mode=j["mode"], evaluate=j["settings"]["evaluate"],
                    nonce="wrong" if self.mode == "foreign" else j["nonce"])

    def call(self, operation, *parts, timeout):
        assert operation in driver.OPERATIONS and timeout > 0
        self.calls.append(operation)
        if operation == "status":
            return "Status: READY | Hardware: NVIDIA RTX PRO 6000"
        if operation == "upload":
            assert not self.exists and self.last_inspected == self.uploads
            self.uploads += 1
            self.last_upload = self.now
            with zipfile.ZipFile(parts[0]) as z:
                assert not z.testzip() and z.namelist() == list(driver.inventory())
                assert all(not name.endswith((".pt", ".bin", ".exe")) for name in z.namelist())
            self.events.append("upload")
            if self.mode == "upload_timeout" and self.uploads == 1:
                raise subprocess.TimeoutExpired("synthetic transport", 1)
            return ""
        if operation == "exec":
            assert parts[0] == "-f"
            path = Path(parts[1])
            text = path.read_text(encoding="utf8")
            tree = ast.parse(text)
            if path.stem == "inspect":
                self.inspections += 1
                self.events.append("inspect")
                self.last_inspected = self.uploads
                if self.mode == "unconfirmed":
                    return ""
                return "RLVR_EXISTS_audit " + str(int(self.exists))
            if path.stem == "launch":
                assert self.now - self.last_upload >= 3 and not self.exists
                assert "root.mkdir(exist_ok=False)" in text and "z.testzip()" in text
                self.events.append("launch")
                self.launches += 1
                if self.mode == "lost_before" and self.launches == 1:
                    raise RuntimeError("delayed upload")
                if self.mode == "never_launched":
                    raise RuntimeError("synthetic transport failure")
                self.job = ast.literal_eval(tree.body[-1].value.args[0])
                assert self.job["keep_forever"] and self.job["mirror"] == "/content/drive/MyDrive/Kora-150M/audit/rlvr"
                self.exists = True
                self.started += 1
                if self.mode == "lost_after":
                    raise RuntimeError("lost launch acknowledgement")
                return "RLVR_LAUNCHED_audit"
            assert path.stem == "heartbeat" and "read_text" in text and "Popen" not in text
            self.heartbeat.append(self.now)
            if self.mode == "heartbeat_loss" and len(self.heartbeat) == 1:
                return ""
            return "RLVR_HEARTBEAT_audit " + json.dumps(self.state())
        assert operation == "download"
        if parts[0].endswith("/state.json"):
            Path(parts[1]).write_text(json.dumps(self.state()), encoding="utf8")
        elif self.fail_report:
            self.fail_report = False
            Path(parts[1]).write_bytes(b"corrupt")
        else:
            Path(parts[1]).write_bytes(b"{}\n")
        return ""


def unpack_test(home):
    """Run the actual unpacker against a temporary root. Intercept worker launch."""
    home.mkdir(parents=True, exist_ok=True)
    paths = driver.inventory()
    archive = home / "sources.zip"
    checksum = driver.package(paths, archive)
    args = driver.options(["--keep-forever", "--run-id", "bundle"])
    job = driver.plan(args, paths)
    root = home / "kora_rlvr_bundle"
    job.update(remote=str(root), nonce="synthetic")
    tree = ast.parse(driver.LAUNCH)
    tree.body.pop()  # The notebook invocation contains the four substitution markers.
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and node.value == "/content":
            node.value = str(home)
    scope = {}
    exec(compile(tree, "<trusted-local-unpacker>", "exec"), scope)
    launch = scope["launch_rlvr"]
    with patch.object(subprocess, "Popen") as spawn:
        expect(ValueError, lambda: launch(job, archive, "0" * 64, list(paths)))
        expect(ValueError, lambda: launch(job, archive, checksum, list(paths)[:-1]))
        assert not root.exists() and not spawn.called
        launch(job, archive, checksum, list(paths))
        assert spawn.call_count == 1
        assert spawn.call_args.args[0][-1] == str(root / "kora_rlvr/rlvr_worker.py")
        assert spawn.call_args.kwargs["start_new_session"] and spawn.call_args.kwargs["close_fds"]
        expect(FileExistsError, lambda: launch(job, archive, checksum, list(paths)))
        assert spawn.call_count == 1
    assert all((root / k).read_bytes() == p.read_bytes() for k, p in paths.items())
    # No local project root on sys.path. The archive must supply every Kora module.
    script = """
import sys
from pathlib import Path
root = Path.cwd()
sys.path.insert(0, str(root / 'kora_rlvr'))
import rlvr_worker as worker
import rlvr_train, rlvr_data, rlvr_eval, rlvr_verify, rlvr_rollout, kora_model, kora_data
import export_kora_bin, run_kora_rs_colab
for name, mod in sys.modules.copy().items():
    if name.startswith(('rlvr_', 'kora_', 'export_kora_bin', 'run_kora_rs_colab')):
        assert Path(mod.__file__).resolve().is_relative_to(root), name
assert worker.RS == root / 'kora_rs'
assert worker.ROOT == root
assert rlvr_data.manifest()['version'] == 1
try:
    worker.job_options()
except RuntimeError:
    pass
else:
    raise AssertionError('worker accepted a non-cloud directory')
"""
    subprocess.run([sys.executable, "-I", "-B", "-c", script], cwd=root,
                   check=True, timeout=90, encoding="utf8")
    isolated = subprocess.run(["cargo", "test", "--offline", "--release", "--locked", "--features", "cuda-sim"],
                              cwd=root / "kora_rs", capture_output=True, timeout=300, encoding="utf8")
    if isolated.returncode or "test result: ok. 19 passed" not in isolated.stdout:
        raise AssertionError("isolated native bundle failed: " + isolated.stderr[-500:])
    return dict(python_imports=True, isolated_sim_tests=19, files=len(paths), checksum_rejected=True,
                second_launch_rejected=True)


def audit(home):
    base = ["--execute", "--config", "test.json", "-s", "existing", "--run-id", "audit", "--keep-forever"]
    with redirect_stderr(io.StringIO()), redirect_stdout(io.StringIO()):
        bundle = unpack_test(home / "unpacked")
        expect(SystemExit, lambda: driver.options(base[:-1]))
        expect(SystemExit, lambda: driver.options([*base, "--no-keep-forever"]))
        expect(SystemExit, lambda: driver.options(["--keep-forever", "--run-id", "../x"]))
        expect(SystemExit, lambda: driver.options([*base, "--cuda-arch", "999"]))
        expect(SystemExit, lambda: driver.options([*base, "--top-p", "nan"]))
        assert driver.OPERATIONS == {"status", "upload", "exec", "download"}
        args = driver.options(base)
        for op in ("new", "stop", "delete", "shell"):
            expect(ValueError, lambda: driver.command(args)(op, timeout=1))
        args.keep_forever = False
        expect(ValueError, lambda: driver.drive(args, FakeRuntime().call, home))
        assert driver.idle("Status: IDLE gpu-a100-80gb")
        assert not driver.idle("Status: BUSY | Hardware: G4")
        assert not driver.idle("Status: READY | Hardware: CPU")
        for arch in ("auto", "80", "89", "90", "120"):
            dry = subprocess.run([sys.executable, "-B", str(HERE / "run_kora_rlvr.py"), "--keep-forever",
                                  "--dry-run", "--cuda-arch", arch, "--probe-rlvr-sources", "--run-id", "audit"],
                                 check=True, capture_output=True, encoding="utf8", timeout=30)
            doc = json.loads(dry.stdout)
            assert not doc["launched"] and doc["cu"] == 0 and doc["settings"]["cuda_arch"] == arch
            assert doc["heartbeat_s"] == 300 and doc["upload_delay_s"] == 3 and doc["mode"] == "probe"
            assert doc["mirror"] == "/content/drive/MyDrive/Kora-150M/audit/rlvr"
        scenarios = {}
        for mode in ("normal", "lost_before", "lost_after", "upload_timeout", "heartbeat_loss",
                     "occupied", "unconfirmed", "foreign", "bad_inventory", "never_launched", "probe"):
            fake = FakeRuntime(mode)
            args = driver.options([*base, *(["--probe-rlvr-sources"] if mode == "probe" else [])])
            dest = home / mode

            def execute():
                return driver.drive(args, fake.call, dest, clock=fake.clock, sleep=fake.sleep)

            if mode in ("occupied", "unconfirmed", "foreign", "bad_inventory", "never_launched"):
                expect({"occupied": FileExistsError, "unconfirmed": RuntimeError, "foreign": ValueError,
                        "bad_inventory": ValueError, "never_launched": RuntimeError}[mode], execute)
                if mode in ("occupied", "unconfirmed"):
                    assert fake.uploads == fake.started == 0
                if mode == "never_launched":
                    assert fake.uploads == 3 and fake.inspections == 4 and not fake.started
            else:
                summary = execute()
                assert summary.read_bytes() == b"{}\n" and fake.started == 1 and not fake.fail_report
                assert len(fake.heartbeat) >= 2
                if mode == "normal":
                    assert fake.heartbeat == [303., 603.]
                    fake.calls.clear()
                    resume = driver.options(["--resume", "audit", "--keep-forever", "--execute",
                                             "--config", "test.json", "-s", "existing"])
                    driver.drive(resume, fake.call, dest, clock=fake.clock, sleep=fake.sleep)
                    assert set(fake.calls) == {"download"} and fake.started == 1
                if mode == "heartbeat_loss":
                    assert fake.heartbeat[:2] == [303., 333.]
                if mode == "lost_after":
                    assert fake.uploads == fake.launches == 1 and fake.inspections == 2
                if mode in ("lost_before", "upload_timeout"):
                    assert fake.inspections == fake.uploads == 2
            assert not set(fake.calls) - driver.OPERATIONS
            scenarios[mode] = dict(started=fake.started, uploads=fake.uploads, inspections=fake.inspections)
        timeout = FakeRuntime()
        args = driver.options([*base, "--monitor-timeout", "18"])
        expect(TimeoutError, lambda: driver.drive(args, timeout.call, home / "timeout",
                                                clock=timeout.clock, sleep=timeout.sleep))
        assert timeout.now == 18 and timeout.started == 1
    return dict(unpacked=bundle, scenarios=scenarios, heartbeat_s=300, upload_delay_s=3, retained=True, dry_runs=5,
                attach_without_launch=True, timeout_detaches=True, corrupt_download_retried=True)
