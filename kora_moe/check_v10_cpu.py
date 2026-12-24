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
ARCHIVE = "ByteJEPA-Kora-MoE-CPU.zip"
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
    import audit_models as models
    import audit_moe as arena
    import audit_protocol as protocol
    import audit_reference
    import check_v10_grouped as grouped
    import check_v10_native as native
    import check_v10_torch214 as modern
    import run_v10_kora_moe as driver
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
        source_sha=source_sha(ROOT),
        sources=source_hashes,
        device="cpu",
        torch=str(torch.__version__),
        numpy=np.__version__,
        threads=args.threads,
        synthetic=True,
        cu=0,
        cli_calls=0,
        cuda_executed=False,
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
    passed(
        "Self-contained G4 payload with no corpus download clients", dependencies=sorted(external)
    )
    protocol.rejects(RuntimeError, data.cloud)
    assert data.MIX == {"en": 45, "cosmo": 30, "code": 25}
    assert data.CACHE_SCHEMA == "bytejepa-frontier-1"
    assert data.DRAWS == 5000 and data.SEED == 4829
    passed("Offline device and corpus guard")
    record["canon"] = models.canon_reference()
    passed("Exhaustive Canon layouts against independent grouped Conv1d")
    for key, fn, label in (
        (
            "b3",
            audit_reference.check,
            "Archived B3 state, hidden, head, log probabilities, draft and objective",
        ),
        (
            "dispatch",
            grouped.check,
            "All-expert oracle versus sorted, grouped ABI and BMM, forward and backward",
        ),
        (
            "controller",
            arena.controller_checks,
            "Lower-index ties, unbiased softmax, EMA, zero hits and freeze",
        ),
        (
            "muon",
            arena.polar_checks,
            "Per-expert polar5 and full updates versus standalone 2D matrices",
        ),
        (
            "transaction",
            arena.transaction_checks,
            "Overflow replay, RNG, skipped/failed updates and state restore",
        ),
    ):
        record[key] = fn()
        passed(label)
        gc.collect()
    record["sustained_collapse"] = arena.sustained_collapse()
    passed("Repeated collapse switches to bounded tiled BMM and flags dead experts")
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
        selected["design"] = arena.design_checks(m)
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
        selected["batched"] = arena.batched_checks(m)
        passed(name + " joint batched dispatch, row isolation, unchanged routes and gradients")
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
        passed(name + " 20 full-size 1024-token Muon and AdamW updates, baseline and 20 probes")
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
    assert len({r["design"]["shared_trunk_sha"] for r in record["models"].values()}) == 1
    rms = {name: r["design"]["initial_rms"] for name, r in record["models"].items()}
    assert max(abs(v / rms[NAMES[0]] - 1.0) for v in rms.values()) < 0.02
    record["step_zero_rms"] = rms
    assert len({r["train"]["schedule_sha"] for r in record["models"].values()}) == 1
    assert len({r["train"]["probe"]["sha256"] for r in record["models"].values()}) == 1
    passed("Matched non-FFN trunk, initial branch RMS, schedules and held-out prefixes")
    record["shared_initializations"] = shared
    assert costs[0]["params"] == costs[2]["params"] == costs[1]["active_params"]
    assert costs[1]["params"] == costs[3]["params"] == 107_496_592
    assert (
        costs[0]["counted_inference"]
        == costs[1]["counted_inference"]
        == costs[2]["counted_all_inference"]
    )
    assert costs[1]["counted_all_inference"] == costs[3]["counted_inference"]
    assert {row["kv_all_bf16_bytes"] for row in costs} == {13_893_632}
    record["cost_discipline"] = dict(
        iso_active=["M0", "M1"],
        iso_total=[["M0", "M2"], ["M1", "M3"]],
        kv_mib=13.25,
        active_and_physical_counted=True,
    )
    passed("Shared initializations, exact counter parity, ReLU2 and router compensation")
    all_models = list(record["models"].values())
    total_updates = sum(r["train"]["steps"] for r in all_models)
    assert total_updates == 80
    record["summary"] = dict(
        finite_updates=total_updates,
        bf16_cache_max=max(
            max(r[key]["maximum"], max(r["full_window_cache"]["errors"]["torch.bfloat16"].values()))
            for r in all_models
            for key in ("rounded_cache", "trained_rounded_cache")
        ),
        b3_parity=all(case["exact"] for case in record["b3"]["samples"]),
        dispatch_max=record["dispatch"]["maximum"],
        muon_max=record["muon"]["maximum"],
        dropped=sum(r["train"]["moe_health"]["dropped"] for r in all_models),
        retries=sum(r["train"]["moe_health"]["retries"] for r in all_models),
        cuda_executed=False,
        grouped_cuda_preflight="required at runtime",
        tokens=sum(r["train"]["tokens"] for r in all_models),
        leakage=max(
            r[key][side]
            for r in all_models
            for key in ("isolation", "grad_isolation", "trained_isolation", "batched")
            for side in ("future", "cross_bos", "cross_row", "alone_vs_batch")
            if side in r[key]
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
    passed("80 finite Muon and AdamW updates, zero leakage, cache parity within 1e-5")
    write_csv(ROOT / "costs.csv", costs)
    source_hashes["costs.csv"] = digest(ROOT / "costs.csv")
    ci = protocol.bootstrap_checks(results)
    record["bootstrap"] = dict(
        draws=ci["draws"], comparisons=len(ci["comparisons"]), unit=ci["unit"]
    )
    passed("All six paired contrasts, 5000 draws, 95% CIs and denominator checks")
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
    passed("Atomic snapshots after all four contenders and CRC rollback")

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
    passed("Two real paired M0/M1 CPU seeds, opposite orders and 12 extra full-size updates")
    modern_file = ROOT / "torch214.json"
    if modern_file.exists() or args.require_torch214 or args.package:
        public = json.loads(modern_file.read_text(encoding="ascii"))
        if public["source_sha"] != modern.identity() or public["status"] != "PASS":
            raise ValueError("the 2.14.1 CPU report is stale, rerun check_v10_torch214.py")
        assert public["torch"].startswith("2.14.1+cpu") and public["device"] == "cpu"
        assert (
            not public["cuda_executed"] and not public["g4_qualified"] and not public["mock_kernel"]
        )
        assert public["public_api"] and public["api"] == "torch.nn.functional.grouped_mm"
        assert len(public["full_batch"]) == 4 and len(public["routed"]) == 18
        assert {(r["width"], r["dtype"]) for r in public["full_batch"]} == {
            (w, dt) for w in (144, 576) for dt in ("torch.float32", "torch.bfloat16")
        }
        for item in public["full_batch"]:
            assert item["tokens"] == 12288 and len(item["cases"]) == 3
            assert {c["layout"] for c in item["cases"]} == {"uneven", "collapsed", "balanced"}
            for case in item["cases"]:
                assert case["last_offset"] < case["extent"]
                assert set(case["errors"]) == {"Y", "dX", "dW_up", "dW_down"}
                limit = 0.02 if item["dtype"] == "torch.bfloat16" else 1e-5
                assert all(0 <= v["relative_l2"] <= limit for v in case["errors"].values())
        for item in public["routed"]:
            assert set(item["errors"]) == {"Y", "dX", "dW_router", "dW_up", "dW_down"}
            if item["dtype"] == "torch.float32":
                assert max(item["errors"].values()) <= models.TOL
            else:
                assert max(item["relative_l2"].values()) <= 0.02
        integration = public["integration"]
        assert set(integration) == set(NAMES[:3])
        for name, experiments in integration.items():
            assert len(experiments) == (1 if name == NAMES[0] else 3)
            for mode, evidence in experiments.items():
                assert evidence["counts_and_slots_match"] and evidence["loss_abs"] <= models.TOL
                if mode == "fp32_grouped_vs_all":
                    assert evidence["gradient_max_abs"] <= models.TOL
                else:
                    assert evidence["gradient_relative_l2"] <= 0.02
        record["torch214"] = dict(
            integration=integration,
            torch=public["torch"],
            source_sha=public["source_sha"],
            api=public["api"],
            device=public["device"],
            cuda_executed=False,
            full_batch_cases=12,
            routed_cases=18,
            max_full_batch_relative_l2=max(r["max_relative_l2"] for r in public["full_batch"]),
            max_routed_bf16_relative_l2=max(
                max(r["relative_l2"].values()) for r in public["routed"] if "relative_l2" in r
            ),
            max_routed_fp32_abs=max(
                max(r["errors"].values()) for r in public["routed"] if r["dtype"] == "torch.float32"
            ),
        )
        outputs.append("torch214.json")
        passed("Actual PyTorch 2.14.1 CPU grouped_mm, two production widths, eager and AOTAutograd")
    native_file = ROOT / "native.json"
    if native_file.exists() or args.require_native or args.package:
        evidence = json.loads(native_file.read_text(encoding="ascii"))
        if evidence["source_sha"] != native.identity() or evidence["status"] != "PASS":
            raise ValueError("native evidence is stale, rerun check_v10_native.py")
        assert (
            evidence["backend"] == "inductor"
            and evidence["fullgraph"]
            and evidence["device"] == "cpu"
        )
        assert list(evidence["models"]) == list(NAMES) and evidence["activated_taps"]
        assert evidence["dispatch"]["backend"] == "inductor" and evidence["dispatch"]["fullgraph"]
        assert len(evidence["dispatch"]["cases"]) == 4
        assert {k["path"] for k in evidence["dispatch"]["cases"]} == {"padded", "tiled"}
        for case in evidence["dispatch"]["cases"]:
            assert max(case["errors"].values()) <= models.TOL and case["probability_error"] <= 2e-7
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
        "--require-native",
        action="store_true",
        help="require verified native CPU Inductor evidence",
    )
    p.add_argument(
        "--require-torch214",
        action="store_true",
        help="require the public PyTorch 2.14.1 CPU grouped_mm evidence",
    )
    p.add_argument("--package", action="store_true", help="write the verified standalone ZIP")
    args = p.parse_args()
    if not 1 <= args.threads <= 32:
        p.error("choose 1 to 32 CPU threads")
    with tempfile.TemporaryDirectory(
        prefix=".cpu-", dir=ROOT, ignore_cleanup_errors=True
    ) as scratch:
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
