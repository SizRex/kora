"""Offline release audit. Real corpus access, subprocesses and sockets are forbidden."""

from __future__ import annotations

import argparse
import ast
import gc
import hashlib
import io
import json
import os
import sys
import tempfile
import time
import unicodedata
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ARCHIVE = "ByteJEPA-Kora-v23-CPU.zip"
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
    if any(
        fragment in text.lower().replace(chr(92), "/")
        for fragment in (":" + "/byte" + "jepa/", ":" + "/us" + "ers/")
    ):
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
    from v9_contract import digest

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
    import check_v9_aux as modern
    import check_v9_native as native
    import run_v9_kora_v23 as driver
    import v9_data as data
    from v9_contract import LOCAL, NAMES, PAYLOAD, PLOTS, digest, source_sha
    from v9_costs import measure_cost, write_csv
    from v9_plots import plot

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
        (
            "sink",
            frontier.sink_checks,
            "C1 AOT Flex forward, LSE and dQ/dK/dV/dSink vs FP64, detached control and fail-closed CUDA gate",
        ),
        ("rope", frontier.rope_check, "C2 complex-pair pRoPE oracle, backward and unchanged draft"),
        (
            "engram",
            frontier.context_check,
            "C3 tied-key FP32 gate, dropped identity, gradients and measured costs",
        ),
        (
            "optimizer",
            frontier.optimizer_checks,
            "C4/C5 row EMA, per-matrix norms, CWD signs and optimizer resume",
        ),
        (
            "full_shape_optimizer",
            frontier.full_shape_optimizer_checks,
            "C5 versus FP64 across all five physical trunk shapes and 9,863,168 coordinates",
        ),
        (
            "folds",
            frontier.fold_checks,
            "Non-unit RMS gains into Canon and SwiGLU, plus C1 shadow equality",
        ),
    ):
        record[key] = fn()
        passed(label)
        gc.collect()
    record["guard"] = protocol.guard_checks()
    passed("Bayesian B0-B3 mixture, direct 16-policy oracle and streaming bounds")
    fixture, *inputs = protocol.cache_checks(tmp)
    record["cache"] = fixture
    passed("BPE-16384, v7 read-only immutable cache, corruption, packed coverage, 256/512 MiB")

    record["pilot"] = protocol.pilot_loop_checks()
    passed("Production pilot schedule, training callbacks and counters on a CPU fixture")

    costs, results, shared = [], {}, {}
    for name in NAMES:
        m = models.seeded_model(name)
        selected = record["models"][name] = {}
        selected["design"] = frontier.design_checks(m)
        passed(name + " analytical layout, functional FFN, optimizer assignment and tied draft")
        if not m.vanilla:
            for group in ("canon", "hc"):
                modules = torch.nn.ModuleList([getattr(b, group) for b in m.layers])
                key = models.fingerprint(modules)
                if group in shared:
                    assert shared[group] == key
                shared[group] = key
                del modules
            selected["mhc"] = models.hc_checks(m)
            passed(name + " doubly stochastic matrices and spectral norm")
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
        passed(name + " 12 full-size 1024-token Muon and AdamW updates")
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
    assert len({record["models"][NAMES[i]]["design"]["state_sha"] for i in (1, 3, 5, 6)}) == 1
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
    assert total_updates == 84
    record["summary"] = dict(
        finite_updates=total_updates,
        bf16_cache_max=max(
            r[key]["maximum"] for r in all_models for key in ("rounded_cache", "trained_rounded_cache")
        ),
        sink_fp32_max_abs=max(
            value["max_abs"]
            for case in record["sink"]["torch.float32"]["cases"]
            for value in case["errors"].values()
        ),
        sink_bf16_max_relative_l2=max(
            value["relative_l2"]
            for case in record["sink"]["torch.bfloat16"]["cases"]
            for value in case["errors"].values()
        ),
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
    passed("84 finite Muon and AdamW updates, zero leakage, cache parity within 1e-5")
    write_csv(ROOT / "costs.csv", costs)
    source_hashes["costs.csv"] = digest(ROOT / "costs.csv")
    ci = protocol.bootstrap_checks(results)
    record["bootstrap"] = dict(draws=ci["draws"], comparisons=len(ci["comparisons"]), unit=ci["unit"])
    passed("All 21 paired contrasts, 5000 draws, 95% CIs and denominator checks")
    data.save(figures / "results.json", results)
    data.save(figures / "bootstrap.json", ci)
    plot(figures, results, ci, synthetic=True)
    outputs = ["synthetic/" + name for name in (*PLOTS, "results.json", "bootstrap.json")]
    for path in outputs:
        inspect_data(path, (ROOT / path).read_bytes())
    passed("English light and GitHub dark PNG pairs", images=len(PLOTS))
    record["driver"] = audit_driver.check(tmp, results, ci, costs, figures)
    for scenario in record["driver"]["scenarios"]:
        passed("Driver " + scenario)
    passed("Atomic snapshots after all seven contenders and CRC rollback")

    paired = protocol.real_replication(inputs, record["source_sha"])
    record["summary"]["replication_updates"] = paired["updates"]
    record["summary"]["total_full_size_updates"] = total_updates + paired["updates"]
    record["replication"] = dict(
        steps=paired["updates"],
        seeds=paired["comparison"]["seeds"],
        order_sha=paired["order_sha"],
        device="cpu",
        synthetic=True,
    )
    data.save(figures / "replication.json", paired)
    outputs.append("synthetic/replication.json")
    passed("Two real paired T0/C0 CPU seeds, opposite orders and 12 extra full-size updates")
    modern_file = ROOT / "aux_api.json"
    if modern_file.exists() or args.require_aux:
        aux = json.loads(modern_file.read_text(encoding="ascii"))
        if aux["source_sha"] != modern.identity() or aux["status"] != "PASS":
            raise ValueError("the PyTorch 2.14 evidence is stale, rerun check_v9_aux.py")
        assert aux["device"] == "cpu" and aux["api"] == "return_aux" and len(aux["cases"]) == 8
        assert aux["torch"].startswith("2.14.") and not aux["cuda_executed"]
        assert aux["dense_c1"]["all_gradients_finite"] and aux["dense_c1"]["sink_layers"] == 12
        for case in aux["cases"]:
            limit = 0.02 if case["dtype"] == "torch.bfloat16" else 1e-5
            assert set(case["errors"]) == {"Y", "LSE", "dSink"}
            assert all(0 <= z["relative_l2"] < limit for z in case["errors"].values())
        record["aux_api"] = aux
        outputs.append("aux_api.json")
        passed("PyTorch 2.14 CPU return_aux at T=137/1024, FP32/BF16 and dense C1 backward")
    native_file = ROOT / "native.json"
    if native_file.exists() or args.require_native:
        evidence = json.loads(native_file.read_text(encoding="ascii"))
        if evidence["source_sha"] != native.identity() or evidence["status"] != "PASS":
            raise ValueError("native evidence is stale, rerun check_v9_native.py")
        assert (
            evidence["backend"] == "inductor" and evidence["fullgraph"] and evidence["device"] == "cpu"
        )
        assert list(evidence["models"]) == list(NAMES) and evidence["activated_skips"]
        for k, item in evidence["models"].items():
            assert item["future"] == item["cross_bos"] == item["slot_diff"] == 0.0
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
        cyrillic=0, text="ASCII English", png_metadata=True, audited_files=len(files) + 1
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
        "--require-native", action="store_true", help="require verified native CPU Inductor evidence"
    )
    p.add_argument(
        "--require-aux", action="store_true", help="require a PyTorch 2.14 CPU compatibility report"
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
