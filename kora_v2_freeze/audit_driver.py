"""In-process transport and atomic snapshot fault tests. No runtime is contacted."""

from __future__ import annotations

import argparse
import ast
import copy
import io
import json
import os
import shutil
import zipfile
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import pilot_v11_kora_v3_moe_freeze as pilot
import run_v11_kora_v3_moe_freeze as driver
import v11_data as data
from audit_protocol import rejects
from v11_contract import NAMES, PAYLOAD, PLOTS, checked_reuse, source_sha
from v11_costs import write_csv
from v11_eval import bootstrap
from v11_timing import no_mtp_report, completed

ROOT = Path(__file__).resolve().parent


def cli_checks(tmp):
    """Inject failures below command() so the real retry and discovery rules run."""
    from subprocess import CompletedProcess

    args = driver.options(
        [
            "--execute",
            "--session",
            "sample_session",
            "--config",
            "test.json",
            "--keep-forever",
            "--tag",
            "test_cli",
        ]
    )
    path = str(tmp / "tools with spaces" / "colab.exe")
    cases = {}
    sleeps, calls = [], []
    with patch.object(driver.shutil, "which", return_value=None) as missing:
        rejects(FileNotFoundError, driver.command, args)
        missing.assert_called_once_with("colab")
    with patch.object(driver.shutil, "which", return_value=path) as where:
        call = driver.command(args, sleep=sleeps.append)
        where.assert_called_once_with("colab")
    cases["cli_path"] = dict(path_discovery=True, missing_cli_rejected=True)
    lost = "Connection was lost"

    def probe(op, *parts, failures=4, failure_text=lost, code=1, attempts=5, ok=True):
        calls.clear()
        sleeps.clear()

        def fake(argv, **kwargs):
            calls.append(argv)
            assert argv[:6] == [path, "--config", "test.json", op, "-s", "sample_session"]
            assert kwargs["shell"] is False and kwargs["capture_output"]
            assert kwargs["timeout"] == 10 and kwargs["encoding"] == "utf8"
            if len(calls) <= failures:
                return CompletedProcess(
                    argv,
                    code,
                    failure_text if len(calls) % 2 else "",
                    "" if len(calls) % 2 else failure_text,
                )
            return CompletedProcess(argv, 0, "OK", "")

        with patch.object(driver.subprocess, "run", side_effect=fake):
            if ok:
                assert call(op, *parts, timeout=10).strip() == "OK"
            else:
                rejects(RuntimeError, call, op, *parts, timeout=10)
        assert len(calls) == attempts and sleeps == [3] * (attempts - 1)
        return dict(mock_attempts=len(calls), delay_seconds=list(sleeps))

    def script(name):
        return ("-f", str(tmp / name), "--timeout", "10")

    cases["status_connection_lost"] = probe("status")
    cases["exists_connection_lost"] = probe("exec", *script("exists.py"))
    cases["heartbeat_connection_lost"] = probe("exec", *script("kernel_heartbeat.py"))
    cases["probe_retries_exhausted"] = probe("status", failures=5, ok=False)
    cases["zero_exit_disconnect"] = probe("status", failures=1, attempts=2, code=0)
    cases["non_transient_probe"] = probe(
        "status", failure_text="unauthorized", attempts=1, ok=False
    )
    cases["no_launch_replay"] = probe("exec", *script("launch.py"), attempts=1, ok=False)
    cases["no_upload_replay"] = probe("upload", "src", "dest", attempts=1, ok=False)
    cases["no_download_replay"] = probe("download", "src", "dest", attempts=1, ok=False)
    with patch.object(
        driver.subprocess, "run", side_effect=AssertionError("forbidden CLI operation")
    ):
        for op in ("new", "stop", "usage", "list", "arbitrary"):
            rejects(ValueError, call, op, timeout=10)
    cases["cli_allowlist"] = dict(rejected=5)
    namespace = {}
    exec(compile(driver.GPU_GUARD, "<mock-gpu-guard>", "exec"), namespace)
    device = "NVIDIA RTX PRO 6000 Blackwell Server Edition"
    good = device + ", 0, 40"
    me = str(os.getpid())
    foreign = str(os.getpid() + 10)
    devices = [
        (good, "", True),
        (good, me, True),
        (good, foreign, False),
        (device + ", 0, 1734", me, True),
        (device + ", 5, 2500", me, True),
        (device + ", 5, 2501", me, False),
        (device + ", 6, 2500", me, False),
        (device + ", 0, 1734", me + "\n" + foreign, False),
        (device + ", -1, 0", "", False),
        (device + ", 0, -1", "", False),
        (device + ", 0, 0", "", True),
        (device + ", 0, 8192", "", False),
        ("NVIDIA A100, 0, 0", "", False),
        ("", "", False),
        ("NVIDIA RTX PRO 6000, 0, 0", me, False),
        (device + ", N/A, 0", me, False),
        (good, "unknown", False),
        (good, "0", False),
        (good + "\n" + good, "", False),
    ]
    for row, pids, expected in devices:
        with patch.object(driver.subprocess, "check_output", side_effect=[row, pids]) as smi:
            assert namespace["v11_gpu_idle"]() is expected
            assert all(c.args[0][0] == "nvidia-smi" for c in smi.call_args_list)
    with patch.object(driver.subprocess, "check_output", side_effect=OSError("no device")):
        assert not namespace["v11_gpu_idle"]()
    cases["physical_idle_guard"] = dict(
        fake_devices=len(devices) + 1,
        real_queries=0,
        idle_kernel_1734=True,
        foreign_pid_rejected=True,
    )
    return cases


def mock_preflight():
    """Only for parsing tests. Never attached to measured results or release evidence."""
    from v11_dispatch import aligned, preflight_cases

    return dict(
        api="torch.nn.functional.grouped_mm",
        device="cuda",
        native=True,
        dtype="torch.bfloat16",
        width=576,
        dim=512,
        tokens=1024,
        cases=[
            dict(
                layout=layout,
                backend="eager",
                lengths=lengths,
                extent=aligned(sum(lengths)) + 13 * 16,
                last_offset=sum(max(16, aligned(n)) for n in lengths),
                errors={
                    k: dict(max_abs=0.001, relative_l2=0.001)
                    for k in ("Y", "dX", "dW_up", "dW_down")
                },
            )
            for layout, lengths in preflight_cases(1024).items()
        ],
    )


def driver_checks(tmp, results, ci, costs, figures):
    assert driver.OPERATIONS == frozenset(("status", "upload", "exec", "download"))
    assert driver.HEARTBEAT_SECONDS == 300 and driver.MAX_RETRIES == 4
    args = driver.options(["--models", *[n[:2] for n in results], "--progress-sec", "90"])
    alt = driver.options(
        [
            "--models",
            "E1",
            "E4",
            "--mib",
            "512",
            "--seed",
            "9059",
            "--no-compile",
            "--reuse-data-from",
            "/content/shared_cache_v6",
        ]
    )
    parsed = pilot.options(driver.pilot_argv(alt, "abc"))
    assert (
        not parsed.compile
        and parsed.mib == 512
        and parsed.seed == 9059
        and parsed.models == [NAMES[1], NAMES[-1]]
    )
    assert args.keep_forever and args.compile and not args.execute
    assert args.reuse_data_from == data.DEFAULT_REUSE == "/content/shared_cache_v7"
    assert pilot.options(driver.pilot_argv(args, "abc")).reuse_data_from == data.DEFAULT_REUSE
    rejects(ValueError, driver.select_models, ["E1", "E1"])
    rejects(ValueError, driver.select_models, ["E9"])
    rejects(ValueError, driver.options, ["--models", "E1", "--compile", "--dispatch", "exact"])
    assert (
        driver.options(["--models", "E1", "--no-compile", "--dispatch", "exact"]).dispatch
        == "exact"
    )
    rejects(argparse.ArgumentTypeError, driver.checked_tag, "../invalid")
    rejects(argparse.ArgumentTypeError, checked_reuse, "/content/v6_x/../redirect")
    with redirect_stderr(io.StringIO()):
        for flags in (
            ["--execute", "--session", "sample_session", "--config", "sample.json"],
            ["--no-keep-forever"],
            ["--execute"],
            ["--session", "--other"],
            ["--mib", "128"],
        ):
            rejects(SystemExit, driver.options, flags)
    with patch.object(
        driver, "command", side_effect=AssertionError("dry run constructed transport")
    ):
        driver.main(["--models", "E2"])
    args.keep_forever = False
    rejects(ValueError, driver.drive, args, None, tmp / "fail")
    args.keep_forever = True
    assert driver.idle("Status: READY | Hardware: G4")
    assert driver.idle("gpu-g4-s-fake | Status: IDLE")
    assert not driver.idle("Status: READY | Hardware: A100")
    assert not driver.idle("Status: READY | Hardware: G4 | Status: BUSY")
    assert not driver.idle("Status: READY2 | Hardware: G4")
    assert not driver.idle("Status: READY | Hardware: G4 | Hardware: unknown")
    assert not driver.idle("gpu-g4-s-fake | Status: IDLE | Hardware: unknown")
    ast.parse(driver.SUPERVISOR)
    sha, tag = source_sha(ROOT), "offline"
    remote = "/content/v11_" + tag
    names = list(results)
    # Synthetic metrics are copied only for the in-process wire schema tests.
    results = copy.deepcopy(results)
    for result in results.values():
        result.pop("synthetic", None)
    sample = results[names[0]]["train"]
    server = tmp / "mock_server"
    server.mkdir(exist_ok=True)
    reporter = pilot.Reports(server, tag, sha, names)
    data.save(
        server / "manifest.json",
        dict(
            run_id=tag,
            source_sha=sha,
            models=names,
            train_tokens=next(iter(results.values()))["train"]["tokens"],
            compile=False,
            dispatch="auto",
            precision="mock precision",
            clock="mock training clock",
            optimizer="mock Muon and AdamW",
            mib=256,
            train_bytes=256 * 2**20,
            seed=4829,
            batch=1,
            gpu="mock RTX PRO 6000 Blackwell device",
            torch="mock",
            tokenizer_sha="d" * 64,
            steps=sample["steps"],
            schedule_sha=sample["schedule_sha"],
            validation_probe=sample["probe"],
            cache_sha256="b" * 64,
            cache_schema=data.CACHE_SCHEMA,
            cache_status="verified_cache",
        ),
    )
    reporter.emit("training", step=1)
    states = [(server / "state.json").read_bytes()]
    archives = [(server / "progress.zip").read_bytes()]
    for i, name in enumerate(names, 1):
        subset = {n: results[n] for n in names[:i]}
        data.save(server / "results.json", subset)
        data.save(server / "bootstrap.json", bootstrap(subset))
        data.save(server / "wall_clock.json", no_mtp_report(subset))
        write_csv(server / "costs.csv", costs[:i])
        previous = (server / "progress.zip").read_bytes()
        saved_state = (server / "state.json").read_bytes()
        if i == 2:
            with patch.object(zipfile.ZipFile, "testzip", return_value="results.json"):
                rejects(ValueError, reporter.emit, "measured", model=name)
            assert (server / "progress.zip").read_bytes() == previous
            assert (server / "state.json").read_bytes() == saved_state
            assert not (server / "progress.part.zip").exists()
        reporter.emit("measured", model=name)
        assert driver.validate_zip(server / "progress.zip", False, tag, sha, names) == i
        states.append((server / "state.json").read_bytes())
        archives.append((server / "progress.zip").read_bytes())
        if i != len(names):
            reporter.emit("training", model=names[i])
            assert (server / "progress.zip").read_bytes() == archives[-1]
    assert ci == json.loads((server / "bootstrap.json").read_bytes())
    for name in PLOTS:
        shutil.copyfile(figures / name, server / name)
    reporter.emit("finished", status="complete")
    complete = (server / "state.json").read_bytes()
    rejects(ValueError, driver.validate_zip, server / "compact.zip", True, "stale", sha, names)
    rejects(ValueError, driver.validate_zip, server / "compact.zip", True, tag, "bad_sha", names)
    rejects(ValueError, driver.validate_zip, server / "progress.zip", True, tag, sha, names)

    class Wire:
        def __init__(self, mode):
            self.mode, self.now, self.claimed = mode, 0.0, mode == "collision"
            self.calls, self.launches, self.beats, self.probes = [], [], [], []
            self.progress = self.finals = self.polls = 0
            self.started = self.uploaded = 0.0

        def pause(self, seconds):
            assert seconds >= 0
            self.now += seconds

        def count(self):
            return min(len(names), int((self.now - self.started) // 100))

        def state(self):
            if self.mode == "stale":
                return complete.replace(b"offline", b"unrelated")
            if self.mode == "worker_error":
                return json.dumps(
                    dict(json.loads(states[1]), status="error", error="worker failed")
                ).encode()
            return complete if self.now - self.started >= 795 else states[self.count()]

        def __call__(self, op, *parts, timeout):
            assert op in driver.OPERATIONS and timeout > 0
            self.calls.append(op)
            if op == "status":
                return {
                    "busy": "Status: BUSY | Hardware: G4",
                    "wrong_gpu": "Status: READY | Hardware: A100",
                }.get(self.mode, "Status: READY | Hardware: G4")
            if op == "upload":
                assert parts[1] == remote + ".zip"
                with zipfile.ZipFile(parts[0]) as z:
                    assert tuple(z.namelist()) == PAYLOAD and not z.testzip()
                    for name in PAYLOAD:
                        assert z.read(name) == (ROOT / name).read_bytes()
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
                        return f"V11_DIRECTORY_{tag} ABSENT\nV11_DIRECTORY_{tag} PRESENT"
                    if self.mode == "busy_detached":
                        return "V11_DIRECTORY_" + tag + " BUSY"
                    return "V11_DIRECTORY_" + tag + (" PRESENT" if self.claimed else " ABSENT")
                if script.name == "kernel_heartbeat.py":
                    assert "read_text" in code and "Popen" not in code and "write_text" not in code
                    self.beats.append(self.now - self.started)
                    if self.mode == "beat_glitch" and len(self.beats) == 1:
                        raise ConnectionError("mock heartbeat")
                    return "V11_HEARTBEAT_" + tag + " " + self.state().decode()
                assert script.name == "launch.py" and not self.claimed
                opts = ast.literal_eval(parsed.body[-1].value.args[0])
                assert opts["source_sha"] == sha and opts["models"] == names and opts["tag"] == tag
                assert (
                    pilot.options(opts["argv"]).models == names and "mkdir(exist_ok=False)" in code
                )
                assert len(self.probes) == len(self.launches) + 1
                self.launches.append(self.now)
                assert "if not v11_gpu_idle()" in code and "flock" in code and "pass_fds" in code
                if self.mode in ("absent", "unknown", "ambiguous"):
                    raise ConnectionError("simulated disconnect before claim")
                self.claimed = True
                self.started = self.now
                if self.mode == "lost_ack":
                    raise ConnectionError("simulated disconnect after atomic mkdir")
                return "V11_LAUNCHED_" + tag
            assert op == "download"
            src, path = parts[0], Path(parts[1])
            if src == remote + "/state.json":
                self.polls += 1
                if self.mode == "state_glitch" and self.polls <= 2:
                    raise ConnectionError("temporary state error")
                payload = self.state()
            elif src == remote + "/progress.zip":
                self.progress += 1
                payload = archives[self.count() if self.mode != "worker_error" else 1]
                if self.progress == 2:
                    payload = payload[:19]
                if self.progress == 3:
                    assert (path.parent / "progress.zip").read_bytes() in archives
            else:
                assert src == remote + "/compact.zip"
                self.finals += 1
                payload = (server / "compact.zip").read_bytes()
                if self.finals == 1 or self.mode == "final_corrupt":
                    payload = payload[:-15]
            path.write_bytes(payload)
            return ""

    histories = cli_checks(tmp)
    from v11_compare import compare, estimate, read_run

    first = read_run(server / "compact.zip")
    # Two synthetic seeds exercise pairing, reverse order and common support.
    second = copy.deepcopy(first)
    second[0].update(seed=9059, schedule_sha="e" * 64, models=list(reversed(names)))
    for item in second[1].values():
        item["train"]["schedule_sha"] = second[0]["schedule_sha"]
    aggregate = compare([first, second])
    pair = aggregate["comparisons"][NAMES[1] + "_minus_E0"]
    assert aggregate["seeds"] == [4829, 9059] and len(aggregate["comparisons"]) == 10
    assert pair["across_seeds"]["full_mix_delta"]["sample_sd"] == 0.0
    assert pair["across_seeds"]["full_mix_delta"]["mean"] == (
        results[NAMES[1]]["weighted_bpb"] - results[NAMES[0]]["weighted_bpb"]
    )
    rejects(ValueError, compare, [first, first])
    rejects(ValueError, compare, [first, (dict(second[0], cache_sha256="c" * 64), second[1])])
    rejects(ValueError, compare, [first], budget=1.0e10)
    rejects(ValueError, compare, [first], budget=-1.0)
    bracket = estimate(
        [dict(seconds=2.0, mix_bpb=7.0), dict(seconds=6.0, mix_bpb=5.0)], "seconds", 3.0
    )
    assert bracket["interpolated"] and bracket["mix_bpb"] == 6.5
    converted = compare([first, second], cu_per_hour=12.0)
    for comparison in converted["comparisons"].values():
        assert abs(comparison["common_cu"] - comparison["seconds"] / 300) < 1e-10
        assert comparison["seed_deltas"][0]["cu_per_billion_targets"] is not None
    rejects(ValueError, compare, [first], cu_per_hour=0.0)
    rejects(ValueError, compare, [first], cu_per_hour=float("inf"))
    rejects(ValueError, compare, [first, (dict(second[0], precision="different"), second[1])])
    rejects(ValueError, compare, [first, (dict(second[0], clock="different"), second[1])])
    changed = copy.deepcopy(second)
    changed[1][NAMES[1]]["train"]["dispatch"]["path"] = "exact"
    rejects(ValueError, compare, [first, changed])
    assert NAMES[4] + "_minus_E1" in aggregate["comparisons"]
    histories["replication"] = dict(
        verified_archive=True,
        seeds=[4829, 9059],
        rejected=9,
        interpolation=True,
        common_cu_checked=True,
        simulated=True,
    )
    meta = json.loads((server / "manifest.json").read_text())
    row, cost = results[names[0]], costs[0]
    rejects(ValueError, driver.validate_metrics, row, cost, dict(meta, cache_status="fresh"))
    rejects(ValueError, driver.validate_metrics, dict(row, weighted_bpb=float("nan")), cost, meta)
    rejects(ValueError, driver.validate_metrics, row, dict(cost, params=1), meta)
    rejects(
        ValueError,
        driver.validate_metrics,
        dict(row, draft=dict(row["draft"], first_rate=-1.0)),
        cost,
        meta,
    )
    curve = copy.deepcopy(row)
    curve["train"]["history"][2]["tokens"] = curve["train"]["history"][1]["tokens"]
    rejects(ValueError, driver.validate_curve, curve, meta)
    curve = copy.deepcopy(row)
    curve["train"]["validation"][1]["mix_bpb"] += 0.25
    rejects(ValueError, driver.validate_curve, curve, meta)
    curve = copy.deepcopy(row)
    curve["train"]["history"][0]["seconds"] = float("nan")
    rejects(ValueError, driver.validate_curve, curve, meta)
    rejects(ValueError, driver.validate_curve, row, dict(meta, schedule_sha="1" * 64))
    for field in ("dropped", "valid_assignments", "assignments", "executed_rows", "retries"):
        curve = copy.deepcopy(results[NAMES[2]])
        curve["train"]["moe_health"][field] += 1
        rejects(ValueError, driver.validate_curve, curve, meta)
    curve = copy.deepcopy(results[NAMES[1]])
    curve["train"]["dispatch"]["initial_capacity"] = 1
    rejects(ValueError, driver.validate_curve, curve, meta)
    curve = copy.deepcopy(results[NAMES[1]])
    curve["train"]["moe_health"]["discarded_candidate_rows"] += 1
    rejects(ValueError, driver.validate_curve, curve, meta)
    curve = copy.deepcopy(results[NAMES[1]])
    curve["train"]["dispatch"]["path"] = "grouped"
    rejects(ValueError, driver.validate_curve, curve, meta)
    curve["train"]["dispatch"].update(preflight=mock_preflight(), layout="grouped", fallback=None)
    curve["train"]["moe_health"].update(
        executed_rows=curve["train"]["moe_health"]["assignments"], padding_fraction=0.0)
    curve["train"]["moe_health"]["retries"] = 0
    for point in curve["train"]["history"]:
        point["retries"] = 0
    driver.validate_curve(curve, meta)
    for key in ("Y", "dX", "dW_up", "dW_down"):
        bad = copy.deepcopy(curve)
        bad["train"]["dispatch"]["preflight"]["cases"][0]["errors"][key]["relative_l2"] = 0.9
        rejects(ValueError, driver.validate_curve, bad, meta)
    bad = copy.deepcopy(curve)
    case = bad["train"]["dispatch"]["preflight"]["cases"][0]
    case["last_offset"] = case["extent"]
    rejects(ValueError, driver.validate_curve, bad, meta)
    compiled = copy.deepcopy(curve)
    compiled["train"]["compiled"] = True
    compiled["train"]["attention"].update(attn="flex", block_masks=1)
    cmeta = dict(meta, compile=True)
    rejects(ValueError, driver.validate_curve, compiled, cmeta)
    cases = compiled["train"]["dispatch"]["preflight"]["cases"]
    cases.extend([dict(case, backend="inductor") for case in cases])
    driver.validate_curve(compiled, cmeta)
    bad = copy.deepcopy(compiled)
    bad_case = bad["train"]["dispatch"]["preflight"]["cases"][-1]
    bad_case["lengths"] = list(reversed(bad_case["lengths"]))
    rejects(ValueError, driver.validate_curve, bad, cmeta)
    bad = copy.deepcopy(compiled)
    bad["train"]["optimizer"]["sinkhorn"]["gamma"] = 0.18
    rejects(ValueError, driver.validate_metrics, bad, costs[1], cmeta)
    bad = copy.deepcopy(compiled)
    bad["train"]["all_tok_s"] *= 1.5
    rejects(ValueError, driver.validate_curve, bad, cmeta)
    histories["compiled_qualification"] = dict(complete_cases=len(cases), missing_backward_rejected=True,
                                                wrong_layout_rejected=True, wrong_gamma_rejected=True,
                                                mismatched_clock_rejected=True)
    missing = dict(results[NAMES[4]], draft=dict(applicable=True, k=1, first_rate=0.1))
    rejects(ValueError, driver.validate_metrics, missing, costs[4], meta)
    missing = dict(row, draft=dict(applicable=False, k=0))
    rejects(ValueError, driver.validate_metrics, missing, cost, meta)
    match = no_mtp_report(results)
    assert match["applicable"] and not match["equal_wall"]["interpolated_targets"]
    assert match["equal_tokens"]["wall_speedup"] == (
        results[NAMES[1]]["train"]["seconds"] / results[NAMES[4]]["train"]["seconds"])
    assert not no_mtp_report({NAMES[4]: results[NAMES[4]]})["applicable"]
    # Exactly on a completion boundary the newly committed targets count.
    prior, end = row["train"]["history"][:2]
    assert completed(row["train"], end["seconds"])["targets"] == end["tokens"]
    assert completed(row["train"], (prior["seconds"] + end["seconds"]) / 2)["targets"] == prior["tokens"]
    histories["metric_integrity"] = dict(rejected=23, mock_grouped_cases=3,
                                         e4_missing_draft=True, precise_step_boundaries=True)
    for model, tweak in (
        (names[0], {"bayes": {"applicable": False}}),
        (names[1], {"bayes": dict(results[names[1]]["bayes"], mode="base_only")}),
        (names[0], {"synthetic": True}),
        (names[4], {"draft": {"applicable": True, "k": 1}}),
    ):
        modified = dict(results)
        modified[model] = dict(modified[model], **tweak)
        broken = server / "wrong.zip"
        with zipfile.ZipFile(server / "compact.zip") as src, zipfile.ZipFile(broken, "w") as dst:
            for field in src.namelist():
                dst.writestr(
                    field, json.dumps(modified) if field == "results.json" else src.read(field)
                )
        rejects(ValueError, driver.validate_zip, broken, True, tag, sha, names)
    histories["copydoc_and_draft_contract"] = dict(rejected=4)
    # Verify a completed E4-only run and reverse-order compiled grouped wire
    # format. These are isolated parser fixtures, never GPU measurements.
    def mock_snapshot(label, selected, compiled_job):
        from v11_plots import plot
        folder = tmp / label
        folder.mkdir()
        target = pilot.Reports(folder, tag, sha, selected)
        rows = {k: copy.deepcopy(results[k]) for k in selected}
        entries = [copy.deepcopy(costs[names.index(k)]) for k in selected]
        cfg = dict(meta, models=selected, compile=compiled_job)
        if compiled_job:
            for name, result in rows.items():
                train = result["train"]
                train["compiled"] = True
                train["attention"].update(attn="flex", block_masks=1 + int(name == NAMES[3]))
                evidence = mock_preflight()
                cases = evidence["cases"]
                cases.extend([dict(case, backend="inductor") for case in cases])
                train["dispatch"].update(path="grouped", layout="grouped", preflight=evidence,
                                         evaluation="grouped", fallback=None)
                health = train["moe_health"]
                health.update(executed_rows=health["assignments"], padding_fraction=0.0)
        data.save(folder / "manifest.json", cfg)
        data.save(folder / "results.json", rows)
        data.save(folder / "bootstrap.json", bootstrap(rows))
        data.save(folder / "wall_clock.json", no_mtp_report(rows))
        write_csv(folder / "costs.csv", entries)
        # Reuse the synthetic images. No synthetic fixture is marked as a
        # measurement on a live GPU in the release tree.
        if len(selected) == 1:
            subset = {name: dict(row, synthetic=True) for name, row in rows.items()}
            plot(folder, subset, bootstrap(rows), synthetic=True)
        else:
            for filename in PLOTS:
                shutil.copyfile(figures / filename, folder / filename)
        for key in selected:
            target.emit("measured", model=key)
        target.emit("finished", status="complete")
        archive = folder / "compact.zip"
        assert driver.validate_zip(archive, True, tag, sha, selected) == len(selected)
        if compiled_job:
            def fault(member, change):
                with zipfile.ZipFile(archive) as src, zipfile.ZipFile(folder / "bad.zip", "w") as dst:
                    for key in src.namelist():
                        raw = src.read(key)
                        if key == member:
                            record = json.loads(raw)
                            change(record)
                            raw = json.dumps(record).encode()
                        dst.writestr(key, raw)
                rejects(ValueError, driver.validate_zip, folder / "bad.zip", True, tag, sha, selected)

            fault("wall_clock.json", lambda d: d["equal_tokens"].update(wall_speedup=0.0))
            fault("results.json", lambda d: d[NAMES[3]]["train"]["attention"].update(window=1024))
            fault("results.json", lambda d: d[NAMES[3]]["train"]["attention"].update(block_masks=1))
            fault("results.json", lambda d: d[NAMES[2]]["cost"].update(fast_bf16_bytes=0))
        return dict(models=selected, compiled=compiled_job, simulated=True, accepted=True)

    histories["single_arm_e4"] = mock_snapshot("e4_only", [NAMES[4]], False)
    histories["compiled_reverse"] = mock_snapshot("compiled_reverse", list(reversed(names)), True)
    histories["compiled_reverse"]["corrupt_reports_rejected"] = 4
    all_ops = []
    for mode in ("normal", "lost_ack", "resume", "beat_glitch", "state_glitch"):
        wire, work = Wire(mode), tmp / ("client_" + mode)
        opts = (
            driver.options(["--resume", tag, "--progress-sec", "90"]) if mode == "resume" else args
        )
        path = driver.drive(
            opts, wire, work, clock=lambda wire=wire: wire.now, sleep=wire.pause, tag=tag
        )
        assert path.read_bytes() == (server / "compact.zip").read_bytes()
        assert (work / "progress.zip").read_bytes() == archives[-1]
        assert not list(work.glob("*.part.*"))
        events = [
            json.loads(line)["event"] for line in (work / "events.jsonl").read_text().splitlines()
        ]
        assert (
            events.count("progress_download_error") == 1
            and events.count("compact_download_error") == 1
            and events[-1] == "complete"
        )
        if mode == "resume":
            assert (
                not wire.launches
                and not wire.probes
                and "status" not in wire.calls
                and "upload" not in wire.calls
            )
            assert "attached" in events
        else:
            assert wire.launches[0] - wire.uploaded == 3.0
            assert len(wire.launches) == 1
        if mode == "lost_ack":
            assert "claimed_directory" in events and len(wire.probes) == 2
        assert wire.beats == ([300.0, 330.0, 600.0] if mode == "beat_glitch" else [300.0, 600.0]), (
            wire.beats
        )
        histories[mode] = dict(
            launch_seconds=wire.launches,
            probes=wire.probes,
            heartbeat_seconds=wire.beats,
            final_attempts=wire.finals,
            interrupted_progress_recovered=True,
        )
        all_ops.extend(wire.calls)
    for mode in (
        "absent",
        "unknown",
        "ambiguous",
        "busy",
        "busy_detached",
        "wrong_gpu",
        "collision",
        "upload_glitch",
    ):
        wire, work = Wire(mode), tmp / ("client_" + mode)
        work.mkdir()

        def start(wire=wire, work=work):
            driver.launch(args, wire, work, tag, remote, wire.pause, lambda *args, **kw: None)

        if mode in ("unknown", "ambiguous"):
            start()
            assert len(wire.launches) == 1
        else:
            rejects((RuntimeError, OSError), start)
            assert len(wire.launches) == (1 if mode == "absent" else 0)
        if mode == "absent":
            assert wire.launches == [3.0] and len(wire.probes) == 2
        if mode in ("busy", "busy_detached", "wrong_gpu", "collision"):
            assert "upload" not in wire.calls
        histories[mode] = dict(launch_seconds=wire.launches, probes=wire.probes)
        all_ops.extend(wire.calls)
    for mode in ("worker_error", "stale", "final_corrupt"):
        wire, work = Wire(mode), tmp / ("client_" + mode)
        rejects(
            (RuntimeError, zipfile.BadZipFile),
            driver.drive,
            args,
            wire,
            work,
            clock=lambda wire=wire: wire.now,
            sleep=wire.pause,
            tag=tag,
        )
        assert not (work / "compact.zip").exists() and not list(work.glob("*.part.*"))
        if mode == "final_corrupt":
            assert wire.finals == 5
        if mode == "stale":
            assert wire.polls == 8
        histories[mode] = dict(launch_seconds=wire.launches, polls=wire.polls, finals=wire.finals)
        all_ops.extend(wire.calls)
    assert set(all_ops) == driver.OPERATIONS and not {"stop", "new"}.intersection(all_ops)
    return dict(
        operations=sorted(set(all_ops)),
        stop_calls=all_ops.count("stop"),
        new_calls=all_ops.count("new"),
        keep_forever=True,
        scenarios=histories,
        real_cli_calls=0,
        atomic_snapshots=len(names),
        crc_fault_preserved_prior=True,
    )


def check(*args):
    with redirect_stdout(io.StringIO()):
        return driver_checks(*args)
