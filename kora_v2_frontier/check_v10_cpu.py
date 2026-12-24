"""Offline release audit. Real corpus access, subprocesses and sockets are forbidden."""

from __future__ import annotations

import argparse
import ast
import gc
import hashlib
import io
import json
import os
import re
import sys
import tempfile
import time
import unicodedata
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ARCHIVE = "ByteJEPA-Kora-v3-Arena-CPU.zip"
BLOCKED = []


def barrier(event, args):
    if (event.startswith("socket.") and event != "socket.gethostname") or event.startswith(
        (
            "subprocess.",
            "os.exec",
            "os.spawn",
            "os.startfile",
            "os.system",
            "os.posix_spawn",
            "os.fork",
            "os.popen",
        )
    ):
        BLOCKED.append(event)
        raise PermissionError("offline CPU audit blocked " + event)


def environment(tmp, threads):
    sys.dont_write_bytecode = True
    os.chdir(ROOT)
    os.environ.update(
        CUDA_VISIBLE_DEVICES="",
        HF_HUB_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS=str(threads),
        MKL_NUM_THREADS=str(threads),
        MPLBACKEND="Agg",
        MPLCONFIGDIR=str(tmp / "mpl"),
        TORCHINDUCTOR_CACHE_DIR=str(tmp / "inductor"),
        HF_HOME=str(tmp / "hf"),
        XDG_CACHE_HOME=str(tmp / "xdg"),
        TMPDIR=str(tmp),
        TEMP=str(tmp),
        TMP=str(tmp),
    )
    tempfile.tempdir = str(tmp)
    if os.name == "nt":
        # The CPU-only venv has priority over optional read-only system wheels.
        sys.path.append(str(Path(sys.base_prefix) / "Lib/site-packages"))
    sys.addaudithook(barrier)


def check_text(name, text):
    if any("CYRILLIC" in unicodedata.name(c, "") for c in text):
        raise AssertionError(f"Cyrillic text in {name}")
    if re.search(r"(?<![a-zA-Z0-9])[a-zA-Z]:[\\/]", text):
        raise AssertionError(f"personal path in {name}")
    if not text.isascii():
        raise AssertionError(f"release text must be ASCII English in {name}")


def inspect_data(name, raw):
    from PIL import Image

    check_text("filename", name)
    if name.endswith(".png"):
        with Image.open(io.BytesIO(raw)) as im:
            assert im.format == "PNG" and im.size == (2160, 1215)
            check_text(name, str(im.info))
            bg = im.convert("RGB").getpixel((0, 0))
            assert bg == ((13, 17, 23) if name.endswith("_dark.png") else (255, 255, 255))
        with Image.open(io.BytesIO(raw)) as im:
            im.verify()
    else:
        text = raw.decode("utf8")
        check_text(name, text)
        if name.endswith(".py"):
            tree = ast.parse(text, filename=name)
            for node in ast.walk(tree):
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    check_text(name, node.value)
        if name.endswith(".json"):
            decoded = json.loads(text)
            check_text(name, json.dumps(decoded, ensure_ascii=False))


def package(files):
    from v10_contract import digest

    contents = sorted(set(files) | {"audit.json"})
    sums = "".join(f"{digest(ROOT / path)}  {path}\n" for path in contents)
    (ROOT / "SHA256SUMS.txt").write_text(sums, encoding="ascii", newline="\n")
    contents.append("SHA256SUMS.txt")
    dest = ROOT / ARCHIVE
    temp = dest.with_suffix(".part.zip")
    try:
        with zipfile.ZipFile(temp, "w", zipfile.ZIP_DEFLATED, compresslevel=7) as z:
            for name in contents:
                item = zipfile.ZipInfo(name, (2026, 12, 24, 0, 0, 0))
                item.compress_type = zipfile.ZIP_DEFLATED
                item.external_attr = 0o644 << 16
                z.writestr(item, (ROOT / name).read_bytes())
        with zipfile.ZipFile(temp) as z:
            assert z.namelist() == contents and z.testzip() is None
            for name in contents:
                b = z.read(name)
                inspect_data(name, b)
                assert hashlib.sha256(b).hexdigest() == digest(ROOT / name)
        temp.replace(dest)
    finally:
        temp.unlink(missing_ok=True)
    sha = digest(dest)
    sidecar = dest.with_suffix(".zip.sha256")
    sidecar.write_text(f"{sha}  {dest.name}\n", encoding="ascii", newline="\n")
    inspect_data(sidecar.name, sidecar.read_bytes())
    print(f"Verified {len(contents)} archive members. SHA-256 {sha}", flush=True)


def audit(tmp, args):
    import numpy as np
    import torch

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")

    import audit_driver
    import audit_frontier as frontier
    import audit_models as models
    import audit_protocol as protocol
    import audit_fast
    import audit_optim
    import audit_reference
    import bench_v10_cpu as speed
    import check_v10_native as native
    import run_v10_kora_v3 as driver
    import v10_data as data
    from v10_contract import LOCAL, NAMES, PAYLOAD, PLOTS, digest, source_sha
    from v10_costs import measure_cost, write_csv
    from v10_plots import plot

    assert not torch.cuda.is_initialized() and torch.empty(1).device.type == "cpu"
    started = time.monotonic()
    report_path = ROOT / "audit.json"
    figures = ROOT / "synthetic"
    figures.mkdir(exist_ok=True)
    files = [*PAYLOAD, *LOCAL]
    code = [p for p in files if p != "costs.csv"]
    source_hashes = {k: digest(ROOT / k) for k in code}
    record = dict(
        status="RUNNING",
        release="Step 15: Kora v3 Unified Frontier Arena (D0-D4)",
        source_sha=source_sha(ROOT),
        sources=source_hashes,
        device="cpu",
        torch=str(torch.__version__),
        numpy=np.__version__,
        threads=args.threads,
        synthetic=True,
        cu=0,
        cli_calls=0,
        real_dataset_downloads=0,
        tests=[],
        models={},
    )
    data.save(report_path, record)

    def passed(test, **detail):
        record["tests"].append(dict(name=test, status="PASS", **detail))
        record["passed"] = len(record["tests"])
        record["seconds"] = round(time.monotonic() - started, 3)
        data.save(report_path, record)
        print(f"[{record['seconds']:7.1f}s] PASS {test}", flush=True)

    for name in code:
        inspect_data(name, (ROOT / name).read_bytes())
    passed("English sources and parsed Python string literals")
    payload_modules = {name[:-3] for name in PAYLOAD}
    external = set()
    for name in PAYLOAD:
        tree = ast.parse((ROOT / name).read_text(encoding="ascii"))
        imports = {
            alias.name.split(".")[0]
            for node in ast.walk(tree)
            if isinstance(node, ast.Import)
            for alias in node.names
        }
        imports.update(
            node.module.split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
        )
        assert not imports.intersection(
            {
                "requests",
                "urllib",
                "datasets",
                "socket",
                "pyarrow",
                "subprocess",
                "pip",
                "huggingface_hub",
            }
        )
        external.update(imports - sys.stdlib_module_names - payload_modules)
    assert external == {"torch", "tokenizers", "numpy", "matplotlib"}
    passed("Self-contained G4 payload with no corpus download clients", dependencies=sorted(external))
    protocol.rejects(RuntimeError, data.cloud)
    assert data.MIX == {"en": 45, "cosmo": 30, "code": 25}
    assert data.CACHE_SCHEMA == "bytejepa-frontier-1"
    assert data.DRAWS == 5000 and data.SEED == 4829
    passed("Offline device and corpus guard")
    record["canon"] = models.canon_reference()
    passed("Exhaustive Canon layouts against independent grouped Conv1d")
    for key, fn, label in (
        ("reference", audit_reference.audit, "D0 versus sealed C5 weights, logits, backward and optimizer"),
        ("rope", frontier.rope_check, "Partial RoPE against complex arithmetic, including backward"),
        ("optimizer", frontier.optimizer_checks, "C5 row EMA, CWD signs and optimizer resume"),
        ("full_shape_optimizer", frontier.full_shape_optimizer_checks, "Five physical C5 shapes against FP64"),
        ("folds", frontier.fold_checks, "Folded gains with non-unit taps and zeroed D4 gate versus D2"),
        ("headwise", audit_optim.headwise, "Q/K per-head polar5, full V, separate row statistics and CWD"),
        ("algorithm_one", audit_optim.algorithm_one, "Balanced momentum, RMS, mask, 5x LR and checkpoint"),
        ("calibration", audit_optim.calibration, "Clipped lookup, head, tied and static gradients versus AdamW"),
        ("trajectory", audit_optim.trajectory, "Twelve-step same-gradient shadow AdamW replay"),
        ("wy", audit_fast.parity, "Chunked delta forward, backward and segmented independence"),
        ("wy_model", audit_fast.model_parity, "Full D4 objective and all gradients versus serial at 137/1024"),
        ("stability", audit_fast.stability, "16385 consecutive updates within FP32 and BF16 norm bounds"),
    ):
        record[key] = fn()
        passed(label)
        gc.collect()
    record["guard"] = protocol.guard_checks()
    passed("Bayesian B0-B3 mixture, direct 16-policy oracle and streaming bounds")
    fixture, *inputs = protocol.cache_checks(tmp)
    record["cache"] = fixture
    passed("BPE-16384, v7 read-only immutable cache, corruption, packed coverage, 256/512 MiB")

    record["packed_trajectory"] = audit_optim.dense_trajectory(inputs[1])
    passed("D2 same-gradient AdamW replay on 147456 generated BPE targets across 12 packed lanes")
    record["pilot"] = protocol.pilot_loop_checks()
    passed("Production pilot schedule, training callbacks and counters on a CPU fixture")

    costs, results, shared = [], {}, {}
    for name in NAMES:
        m = models.seeded_model(name)
        selected = record["models"][name] = {}
        selected["design"] = frontier.design_checks(m)
        passed(name + " analytical layout, functional FFN, optimizer assignment and tied draft")
        if m.canon:
            for group in (("canon", "hc") if m.streams == 2 else ("canon",)):
                modules = torch.nn.ModuleList([getattr(b, group) for b in m.layers])
                key = models.fingerprint(modules)
                if group in shared:
                    assert shared[group] == key
                shared[group] = key
                del modules
            selected["mhc"] = frontier.shifted_checks(m) if m.streams == 4 else models.hc_checks(m)
            passed(name + " doubly stochastic matrices and spectral norm")
        if m.fast is not None:
            selected["recall"] = audit_fast.recall(m.eval())
            selected["transactions"] = audit_fast.transactions(m.eval())
            passed("D4 controlled associative recall, frozen base and 54 verifier transactions")
        row = measure_cost(m)
        selected["cost"] = row
        costs.append(row)
        passed(name + " FlopCounterMode inference, training forward and backward")
        models.activate_taps(m)
        if m.unet:
            selected["mirrors"] = frontier.mirror_checks(m)
            passed(name + " active mirrored skips and 44 per-head cached value mixes")
        selected["isolation"] = models.isolation(m)
        selected["grad_isolation"] = models.boundary_gradients(m)
        passed(name + " future, cross-BOS, draft targets and embedding gradients")
        selected["decode"] = models.cache_checks(m)
        selected["overflow"] = models.overflow_checks(m)
        passed(name + " prefill, token decoding, all rollback lengths and context reclamation")
        selected["rounded_cache"] = models.rounded_cache_checks(m)
        passed(name + " bit-exact BF16 KV partitions and storage-matched draft rollback")
        selected["chunks"] = models.chunk_checks(name)
        passed(name + " second-seed cache partitions at 64, 128, 255 and 513 tokens")
        selected["full_window_cache"] = models.full_window_cache(name)
        passed(name + " 1024-token mixed prefill and decode at seed 9059 in FP32 and BF16 KV")
        selected["compile_irregular"] = models.compiler_checks(m, length=137)
        passed(name + " fullgraph training at 137 tokens with two different document masks")
        selected["compile"] = models.compiler_checks(m, length=m.c.context)
        passed(name + " 1024-token fullgraph training, FlexAttention versus SDPA backward")
        selected["bf16"] = models.bf16_checks(m)
        passed(name + " fullgraph BF16 autocast and finite gradients")
        del m
        gc.collect()
        m = models.seeded_model(name)
        training = selected["train"] = models.train_full(m, inputs)
        assert training["measured_moment_bytes"] == row["optimizer_moment_bytes"]
        passed(name + " 12 full-size 1024-token updates and complete new-gradient coverage")
        selected["trained_isolation"] = models.isolation(m)
        passed(name + " post-training document and future isolation")
        selected["trained_decode"] = models.cache_checks(m)
        selected["trained_rounded_cache"] = models.rounded_cache_checks(m, trained=True)
        passed(name + " trained KV prefill, decode, acceptance and rollback")
        results[name] = protocol.score_fixture(m, inputs, row, training)
        passed(name + " synthetic BPB, six benchmarks and independent greedy draft checks")
        del m
        gc.collect()
    assert len(shared) == 2
    for key in ("embedding_sha", "draft_sha"):
        values = {row["design"][key] for row in record["models"].values()}
        assert len(values) == 1
        shared[key] = values.pop()
    assert len({record["models"][NAMES[i]]["design"]["state_sha"] for i in (1, 2)}) == 1
    assert len({r["train"]["schedule_sha"] for r in record["models"].values()}) == 1
    assert len({r["train"]["probe"]["sha256"] for r in record["models"].values()}) == 1
    passed(
        "Matched embeddings, MTP weights, schedules, held-out prefixes and optimizer-only initial states"
    )
    record["shared_initializations"] = shared
    record["cost_discipline"] = frontier.paired_costs(costs)
    passed("Shared initializations, exact counter parity, ReLU2 and router compensation")
    all_models = list(record["models"].values())
    total_updates = sum(r["train"]["steps"] for r in all_models)
    assert total_updates == 60
    record["summary"] = dict(
        finite_updates=total_updates,
        bf16_cache_max=max(
            r[key]["maximum"] for r in all_models for key in ("rounded_cache", "trained_rounded_cache")
        ),
        ref_max=max(record["reference"][k] for k in ("initial_max", "logits_max", "gradient_max", "optimizer_step_max")),
        wy_max=max(record["wy"]["maximum"], record["wy_model"]["maximum"]),
        fast_state_bf16_bytes=costs[-1]["fast_bf16_bytes"],
        fast_transaction_max=all_models[-1]["transactions"]["maximum"],
        online_recall=all_models[-1]["recall"]["accuracy"],
        extra_shadow_replay_updates=record["trajectory"]["steps"],
        packed_calibration_steps=record["packed_trajectory"]["steps"],
        tokens=sum(r["train"]["tokens"] for r in all_models),
        leakage=max(
            r[key][side]
            for r in all_models
            for key in ("isolation", "grad_isolation", "trained_isolation")
            for side in ("future", "cross_bos")
        ),
        cache_max=max(
            max(
                r["decode"]["maximum"],
                r["trained_decode"]["maximum"],
                r["overflow"]["max_error"],
                r["full_window_cache"]["maximum"],
                *(max(z.values()) for z in r["chunks"].values()),
            )
            for r in all_models
        ),
        flex_loss_max=max(
            r[k]["flex_vs_sdpa_loss"] for r in all_models for k in ("compile", "compile_irregular")
        ),
        flex_gradient_max=max(
            r[k]["gradient_error"] for r in all_models for k in ("compile", "compile_irregular")
        ),
        flex_slot_disagreements=sum(
            r[k]["slot_disagreements"] for r in all_models for k in ("compile", "compile_irregular")
        ),
    )
    assert record["summary"]["cache_max"] <= 1e-5 and record["summary"]["leakage"] == 0.0
    assert record["summary"]["ref_max"] == 0.0 and record["summary"]["wy_max"] <= 1e-5
    assert record["wy"]["serial_and_chunked_leakage"] == all_models[-1]["transactions"]["cross_bos"] == 0
    passed("60 finite core updates, zero leakage, cache parity within 1e-5")
    write_csv(ROOT / "costs.csv", costs)
    source_hashes["costs.csv"] = digest(ROOT / "costs.csv")
    ci = protocol.bootstrap_checks(results)
    record["bootstrap"] = dict(draws=ci["draws"], comparisons=len(ci["comparisons"]), unit=ci["unit"])
    passed("All 10 paired contrasts, 5000 draws, 95% CIs and denominator checks")
    data.save(figures / "results.json", results)
    data.save(figures / "bootstrap.json", ci)
    plot(figures, results, ci, synthetic=True)
    calibration_plots = audit_optim.plot_calibration(
        figures, record["trajectory"], record["packed_trajectory"]
    )
    outputs = ["synthetic/" + name for name in (*PLOTS, *calibration_plots, "results.json", "bootstrap.json")]
    for path in outputs:
        inspect_data(path, (ROOT / path).read_bytes())
    passed("English light and GitHub dark PNG pairs", images=len(PLOTS) + len(calibration_plots))
    record["driver"] = audit_driver.check(tmp, results, ci, costs, figures)
    for scenario in record["driver"]["scenarios"]:
        passed("Driver " + scenario)
    passed("Atomic snapshots after all five contenders and CRC rollback")

    paired = protocol.real_replication(inputs, record["source_sha"])
    record["summary"]["replication_updates"] = paired["updates"]
    record["summary"]["core_plus_replication_updates"] = total_updates + paired["updates"]
    record["replication"] = dict(
        steps=paired["updates"],
        seeds=paired["comparison"]["seeds"],
        order_sha=paired["order_sha"],
        device="cpu",
        synthetic=True,
    )
    data.save(figures / "replication.json", paired)
    outputs.append("synthetic/replication.json")
    passed("Two paired D0/D1 synthetic CPU seeds, opposite orders and 12 extra full-size updates")
    bench = json.loads((ROOT / "cpu_speed.json").read_text(encoding="ascii"))
    assert bench["source_sha"] == speed.identity() and bench["status"] == "PASS"
    assert bench["device"] == "cpu" and bench["backend"] == "inductor" and bench["fullgraph"]
    assert bench["optimizer_included"] and bench["training"] and bench["backward"]
    assert bench["batch"] == 1 and bench["context"] == 1024
    assert bench["measured"] == len(bench["orders"]) == 10 and bench["warmup"] == 3
    assert bench["orders"].count([NAMES[2], NAMES[4]]) == bench["orders"].count([NAMES[4], NAMES[2]]) == 5
    for name in (NAMES[2], NAMES[4]):
        assert len(bench["seconds"][name]) == 10 and min(bench["seconds"][name]) > 0
        assert bench["tok_s"][name] == 10240 / sum(bench["seconds"][name])
    assert bench["ratio"] == bench["tok_s"][NAMES[4]] / bench["tok_s"][NAMES[2]] >= 0.90
    record["cpu_speed"] = bench
    record["summary"]["cpu_compiled_d4_ratio"] = bench["ratio"]
    record["summary"]["compiled_benchmark_updates"] = 2 * (bench["measured"] + bench["warmup"])
    record["summary"]["total_full_size_updates"] = sum(
        record["summary"][key] for key in ("core_plus_replication_updates", "compiled_benchmark_updates",
                                           "extra_shadow_replay_updates", "packed_calibration_steps")
    )
    record["summary"]["g4_d4_ratio"] = None
    outputs.append("cpu_speed.json")
    passed("CPU Inductor training throughput including optimizer, paired D4 versus D2")
    native_file = ROOT / "native.json"
    if not native_file.exists():
        raise FileNotFoundError("run the native CPU audit first")
    evidence = json.loads(native_file.read_text(encoding="ascii"))
    if evidence["source_sha"] != native.identity() or evidence["status"] != "PASS":
        raise ValueError("native evidence is stale, rerun check_v10_native.py")
    assert (
        evidence["backend"] == "inductor" and evidence["fullgraph"] and evidence["device"] == "cpu"
    )
    assert list(evidence["models"]) == list(NAMES) and evidence["activated_skips"]
    for k, item in evidence["models"].items():
        assert item["future"] == item["cross_bos"] == item["slot_diff"] == 0.0
        assert item["attention"] == "flex"
        assert (
            max(item["main_hidden"], item["distribution"], item["gate"], *item["draft_hidden"])
            <= models.TOL
        )
        passed(k + " native Inductor inference with " + item["attention"])
    record["native"] = evidence
    outputs.append("native.json")
    assert not torch.cuda.is_initialized()
    assert not BLOCKED, BLOCKED
    assert record["summary"]["flex_slot_disagreements"] == 0
    assert record["summary"]["flex_loss_max"] <= models.TOL
    assert record["summary"]["flex_gradient_max"] <= models.TOL
    assert all(digest(ROOT / key) == value for key, value in source_hashes.items())
    assert record["source_sha"] == source_sha(ROOT)
    record["output_sha256"] = {p: digest(ROOT / p) for p in outputs}
    files += outputs
    for name in files:
        inspect_data(name, (ROOT / name).read_bytes())
    record["language"] = dict(
        cyrillic=0, local_windows_paths=0, text="ASCII English", png_metadata=True, audited_files=len(files) + 1
    )
    record["blocked_events"] = list(BLOCKED)
    passed("Offline execution, source integrity, zero Cyrillic across release artifacts")
    record["status"] = "PASS"
    data.save(report_path, record)
    inspect_data("audit.json", report_path.read_bytes())
    driver.check_audit()
    if args.package:
        package(files)
    print(
        f"PASS {record['passed']}/{record['passed']} in {record['seconds']} s. CPU only. 0 CU.",
        flush=True,
    )


def main():
    if not __debug__:
        raise RuntimeError("run without -O so assertions are active")
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--threads", type=int, default=5)
    p.add_argument(
        "--require-native", action="store_true", help="retained for compatibility, native evidence is mandatory"
    )
    p.add_argument("--package", action="store_true", help="write the verified standalone ZIP")
    args = p.parse_args()
    if not 1 <= args.threads <= 32:
        p.error("choose 1 to 32 CPU threads")
    with tempfile.TemporaryDirectory(prefix=".cpu-", dir=ROOT, ignore_cleanup_errors=True) as scratch:
        tmp = Path(scratch)
        environment(tmp, args.threads)
        try:
            audit(tmp, args)
        except BaseException as exc:
            path = ROOT / "audit.json"
            if path.exists():
                state = json.loads(path.read_text(encoding="utf-8"))
                state.update(status="FAILED", exception=type(exc).__name__)
                path.write_text(json.dumps(state, indent=2, allow_nan=False), encoding="ascii")
            raise


if __name__ == "__main__":
    main()
