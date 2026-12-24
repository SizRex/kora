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
ARCHIVE = "ByteJEPA-Kora-v3-MoE-Freeze-CPU.zip"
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
    sys.addaudithook(barrier)


def check_text(name, text):
    if any("CYRILLIC" in unicodedata.name(c, "") for c in text):
        raise AssertionError(f"Cyrillic text in {name}")
    if re.search(r"(?<![A-Za-z0-9])[A-Za-z]:[\\/]", text):
        raise AssertionError(f"absolute drive path in {name}")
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
    from v11_contract import digest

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
                item.create_system = 3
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


def model_identity():
    """Bind the time-consuming numerical tests to the exact code they execute."""
    from v11_contract import PAYLOAD, LOCAL

    files = [p for p in PAYLOAD if p != "v11_plots.py"]
    files += [p for p in LOCAL if p.startswith("reference/") or
              (p.startswith("audit_") and p not in ("audit_driver.py", "audit_training.py"))]
    files.append("check_v11_grouped.py")
    h = hashlib.sha256()
    for name in sorted(files):
        h.update(name.encode())
        h.update(hashlib.sha256((ROOT / name).read_bytes()).digest())
    code = Path(__file__).read_text(encoding="utf-8").split("\n# End of numerical suite\n", 1)[0]
    h.update(code.encode("utf-8"))
    return h.hexdigest()


def numerical(tmp, args):
    import torch

    import audit_fast as fast
    import audit_models as a
    import audit_moe as moe
    import audit_optim as optim
    import audit_protocol as protocol
    import audit_reference as ref
    import audit_windows as windows
    import check_v11_grouped as grouped
    from v11_contract import NAMES
    from v11_costs import measure_cost
    from v11_data import save

    folder = ROOT / ".evidence"
    folder.mkdir(exist_ok=True)
    identity = model_identity()
    common = dict(version=str(torch.__version__), threads=args.threads, source_sha=identity)
    tests, rows = [], {}
    report = dict(**common, status="RUNNING", tests=tests, models=rows)
    dest = folder / "models.json"
    previous = {}
    if args.resume and dest.exists():
        archive = json.loads(dest.read_text(encoding="utf-8"))
        if all(archive.get(k) == v for k, v in common.items()):
            previous = archive
    save(dest, report)

    def test(target, name, fn, arm=None):
        label = f"{arm[:2]} {name}" if arm else name
        before = time.monotonic()
        old = previous if arm is None else previous.get("models", {}).get(arm, {})
        cached = name in old and any(t["name"] == label and t["status"] == "PASS"
                                     for t in previous.get("tests", []))
        if cached:
            target[name] = old[name]
        else:
            print("Checking", label, flush=True)
            try:
                target[name] = fn()
                assert not BLOCKED and not torch.cuda.is_initialized()
            except BaseException as exc:
                tests.append(dict(name=label, status="FAIL", exception=type(exc).__name__))
                report["status"] = "FAIL"
                save(dest, report)
                raise
            gc.collect()
        tests.append(dict(name=label, status="PASS", reused=cached,
                          seconds=round(time.monotonic() - before, 3)))
        print("PASS", label, flush=True)
        save(dest, report)

    for name, fn in (
        ("archived_m1", ref.check),
        ("expert_normuon", optim.experts),
        ("headwise_qk", optim.headwise),
        ("balanced_nesterov", optim.algorithm_one),
        ("tied_head", optim.tied),
        ("plain_muon", moe.polar_checks),
        ("canon_oracle", a.canon_reference),
        ("router_controller", moe.controller_checks),
        ("transaction_replay", moe.transaction_checks),
        ("sustained_collapse", moe.sustained_collapse),
        ("dispatch", grouped.check),
        ("public_grouped_mm", grouped.public_api),
        ("fast_dyadic", fast.exact_dyadic),
        ("fast_wy_serial", fast.parity),
        ("fast_model_gradients", fast.model_parity),
        ("fast_stability", fast.stability),
        ("no_draft", windows.no_draft),
        ("streaming_guard", protocol.guard_checks),
        ("pilot_loop", protocol.pilot_loop_checks),
        ("token_by_token_window", windows.sequential_window),
    ):
        test(report, name, fn)

    for name in NAMES:
        entry = rows[name] = {}
        # Every numerical case gets a new paired initialization. The real
        # trained-state checks live in the independent training phase.
        def with_model(call, *, taps=False, name=name):
            model = a.seeded_model(name)
            if taps:
                a.activate_taps(model)
            return call(model)

        for key, call, taps in (
            ("design", moe.design_checks, False),
            ("cost", measure_cost, False),
            ("rope", windows.rope_and_packing, False),
            ("mhc", a.hc_checks, False),
            ("batched", moe.batched_checks, True),
            ("isolation", a.isolation, True),
            ("long_isolation", windows.long_isolation, True),
            ("grad_isolation", a.boundary_gradients, True),
            ("decode", a.cache_checks, True),
            ("overflow", a.overflow_checks, True),
            ("rounded_cache", a.rounded_cache_checks, True),
            ("compile", a.compiler_checks, False),
            ("bf16", a.bf16_checks, False),
        ):
            test(entry, key, lambda: with_model(call, taps=taps), name)
        for key, call in (("chunks", a.chunk_checks), ("full_window_cache", a.full_window_cache),
                          ("grouped_integration", grouped.integrated)):
            test(entry, key, lambda: call(name), name)
        if name == NAMES[2]:
            test(entry, "recall", lambda: fast.recall(a.seeded_model(name).eval()), name)
            test(entry, "fast_transactions",
                 lambda: fast.transactions(a.seeded_model(name).eval()), name)
        if name == NAMES[3]:
            for key, call in (("dual_masks", windows.window_masks), ("ring", windows.ring_transactions)):
                test(entry, key, lambda: with_model(call, taps=True), name)
    for key in ("embedding_sha", "shared_trunk_sha"):
        assert len({r["design"][key] for r in rows.values()}) == 1
    assert len({rows[name]["design"]["draft_sha"] for name in NAMES[:4]}) == 1
    assert rows[NAMES[4]]["design"]["draft_sha"] is None
    assert len(tests) == 104 and len({t["name"] for t in tests}) == len(tests)
    assert model_identity() == identity and not BLOCKED
    report["status"] = "PASS"
    save(dest, report)
    return report


# End of numerical suite


def load_checked(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def intervention_checks():
    """Only the intended E2 and E3 switches can change the common E1 trunk."""
    import torch

    from audit_models import error, seeded_model
    from v11_core import BOS, V

    with torch.inference_mode():
        ids = torch.randint(V, (1, 393), generator=torch.Generator().manual_seed(8077))
        ids[:, 0] = BOS
        base = seeded_model("E1").eval()
        reference = base(ids)[0]
        del base
        online = seeded_model("E2").eval()
        enabled = online(ids)[0]
        online.fast.gate.zero_()
        closed = online(ids)[0]
        assert torch.equal(reference, closed)
        assert torch.equal(reference[:, :2], enabled[:, :2])
        memory_delta = error(reference, enabled)
        assert memory_delta > 0
        del online, closed, enabled
        window = seeded_model("E3").eval()
        local = window(ids)[0]
        assert torch.equal(local[:, :256], reference[:, :256])
        at_edge = error(local[:, 256], reference[:, 256])
        tail = error(local[:, 256:], reference[:, 256:])
        assert at_edge > 0 and tail >= at_edge
        # A document cut makes every span in this pack fit the window.
        ids[:, 198] = BOS
        segmented = window(ids)[0]
        del window
        assert torch.equal(segmented, seeded_model("E1").eval()(ids)[0])
        return dict(context=393, fast_gate_zero_vs_e1=0.0, fast_live_max_abs=memory_delta,
                    exact_prefix_tokens=256, first_window_difference=256,
                    edge_max_abs=at_edge, windowed_tail_max_abs=tail,
                    short_documents_vs_e1=0.0)


def assemble(tmp, args, evidence):
    import math
    import numpy as np
    import torch

    import audit_driver
    import audit_protocol as protocol
    import audit_training
    import check_v11_native as native
    import check_v11_flex28 as legacy
    import run_v11_kora_v3_moe_freeze as driver
    import v11_data as data
    from v11_contract import PAYLOAD, LOCAL, NAMES, PLOTS, digest, source_sha
    from v11_costs import write_csv
    from v11_plots import plot

    assert evidence["status"] == "PASS" and evidence["source_sha"] == model_identity()
    assert len(evidence["tests"]) == 104 and all(r["status"] == "PASS" for r in evidence["tests"])
    models = evidence["models"]
    tests = evidence["tests"]
    figures = ROOT / "synthetic"
    costs = [models[n]["cost"] for n in NAMES]
    write_csv(ROOT / "costs.csv", costs)
    source_hashes = {k: digest(ROOT / k) for k in (*PAYLOAD, *LOCAL)}
    record = dict(evidence, source_sha=source_sha(ROOT), sources=source_hashes,
                  numerical_source_sha=evidence["source_sha"], torch=str(torch.__version__),
                  numpy=np.__version__, python=".".join(map(str, sys.version_info[:3])),
                  device="cpu", synthetic=True, cu=0, cli_calls=0, cuda_executed=False,
                  real_dataset_downloads=0, status="RUNNING")
    path = ROOT / "audit.json"
    data.save(path, record)

    def passed(name):
        tests.append(dict(name=name, status="PASS"))
        print("PASS", name, flush=True)

    for name in source_hashes:
        inspect_data(name, (ROOT / name).read_bytes())
    passed("English sources, parsed literals and filenames")
    external = set()
    for name in PAYLOAD:
        tree = ast.parse((ROOT / name).read_text(encoding="ascii"))
        imports = {a.name.split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.Import)
                   for a in node.names}
        imports.update(node.module.split(".")[0] for node in ast.walk(tree)
                       if isinstance(node, ast.ImportFrom))
        assert not imports.intersection({"requests", "urllib", "datasets", "socket", "pyarrow",
                                        "subprocess", "pip", "huggingface_hub"})
        external.update(imports - sys.stdlib_module_names - {n[:-3] for n in PAYLOAD})
    assert external == {"torch", "tokenizers", "numpy", "matplotlib"}
    record["dependencies"] = sorted(external)
    protocol.rejects(RuntimeError, data.cloud)
    assert data.MIX == {"en": 45, "cosmo": 30, "code": 25}
    assert data.CACHE_SCHEMA == "bytejepa-frontier-1" and data.DRAWS == 5000 and data.SEED == 4829
    passed("Self-contained G4 payload and offline data guard")
    for mib in (256, 512):
        cli = ["--tag", f"freeze_e0e4_{mib}_s4829", "--mib", str(mib),
               "--batch", "12", "--seed", "4829", "--compile", "--dispatch", "auto",
               "--keep-forever", "--reuse-data-from", "/content/shared_cache_v7",
               "--models", "E0", "E1", "E2", "E3", "E4"]
        parsed = driver.options(cli)
        assert not parsed.execute and parsed.keep_forever and parsed.models == list(NAMES)
        driver.main(cli)
        passed(f"Offline driver arguments for {mib} MiB")

    native_report = load_checked("native.json")
    flex = load_checked("flex28.json")
    for item, signature, version, backend in (
        (native_report, native.identity(), "2.14.1+cpu", "inductor"),
        (flex, legacy.identity(), "2.8.0+cpu", "aot_eager"),
    ):
        assert item["source_sha"] == signature and item["status"] == "PASS", "stale compiler report"
        assert item["torch"] == version and item["backend"] == backend and item["device"] == "cpu"
        assert list(item["models"]) == list(NAMES)
    assert native_report["fullgraph"] and native_report["sequence"] == 1024
    kernel = native_report["grouped_mm"]
    assert kernel["public_api"] and not kernel["mock_kernel"] and not kernel["cuda_eligible"]
    assert kernel["width"] == 576 and kernel["tokens"] == 12288
    assert {(c["backend"], c["layout"]) for c in kernel["cases"]} == {
        (backend, load) for backend in ("eager", "inductor")
        for load in ("uneven", "balanced", "collapsed")}
    native_grouped_error = max(v["relative_l2"] for case in kernel["cases"] for v in case["errors"].values())
    assert native_grouped_error <= 0.02
    assert {v["path"] for v in native_report["bmm_backward"]["cases"]} == {"padded", "tiled"}
    passed("Native Inductor backward for public BF16 grouped_mm, aligned tiles and padded BMM")
    edge = flex["window_adjoint"]
    assert edge["global"]["first_key"] == 127 and edge["local"]["first_key"] == 445
    assert edge["local"]["valid_keys"] == 256 and edge["global"]["valid_keys"] == 574
    for part in edge.values():
        assert part["excluded_gradient"] == 0.0 and part["left_edge_live"] and max(part["errors"].values()) <= 1e-5
    passed("Exact global and sliding-window gradient support inside a long packed document")
    for name, row in models.items():
        current, previous = native_report["models"][name], flex["models"][name]
        assert current["attention"] == "flex" and current["masks"] == (2 if name == NAMES[3] else 1)
        assert current["expert_id_diff"] == current["semantic_slot_diff"] == 0.0
        assert current["semantic_probability_max_abs"] <= 1e-5
        assert current["semantic_addresses_compared"] == 49152
        assert current["future"] == current["cross_bos"] == 0.0
        assert max(current["main_hidden"], current["distribution"], current["gate"],
                   *current["draft_hidden"]) <= 1e-5
        assert len(current["draft_hidden"]) == int(name != NAMES[4])
        assert previous["fullgraph"] and previous["backward"] and previous["frames"] == 1
        assert previous["attention"] == "FlexAttention" and previous["sequence"] == 1024
        assert previous["gradient_error"] <= 1e-5 and previous["slot_disagreements"] == 0
        row.update(native_inductor=current, flex_training_28=previous)
        passed(name[:2] + " full-context native Inductor and FlexAttention inference")
        passed(name[:2] + " full-context 2.8 FlexAttention training and backward")
    record["compilers"] = dict(native=native_report, backward=flex,
        scope="2.14.1 CPU native FlexAttention supports inference. Its public API rejects backward. "
              "AOTAutograd uses SDPA on 2.14.1 and FlexAttention on 2.8.0.")
    public = evidence["public_grouped_mm"]
    assert public["torch"] == "2.14.1+cpu" and public["status"] == "PASS" and not public["mock_kernel"]
    assert not public["cuda_executed"] and not public["g4_qualified"] and len(public["routed"]) == 9
    for q in public["qualification"]:
        assert q["width"] == 576 and q["tokens"] == 12288
        assert {case["layout"] for case in q["cases"]} == {"uneven", "balanced", "collapsed"}
    assert {q["dtype"] for q in public["qualification"]} == {"torch.float32", "torch.bfloat16"}
    passed("Real grouped_mm CPU API, full pilot shape, FP32 and BF16")

    training, results, grouped, paired, wall, bootstrap = audit_training.verify()
    record["training_source_sha"] = training["source_sha"]
    if args.prior_results:
        from verify_v11 import numerical_digest
        earlier = json.loads(args.prior_results.read_text(encoding="ascii"))
        repeat = {}
        for name in NAMES[:2]:
            a, b = earlier[name], results[name]
            assert a["synthetic"] and b["synthetic"]
            assert numerical_digest(a) == numerical_digest(b), "non-timing fields changed during rerun"
            assert a["train"]["seconds"] != b["train"]["seconds"]
            repeat[name] = dict(earlier_seconds=a["train"]["seconds"],
                                retained_seconds=b["train"]["seconds"],
                                numerical_sha256=numerical_digest(b),
                                extra_updates=a["train"]["steps"])
        record["timing_recheck"] = dict(
            reason="The original E0/E1 timing overlapped compiler and numerical tests.",
            compared="Every result field except elapsed time, optimizer time and throughput.",
            original_results_sha256=digest(args.prior_results), arms=repeat,
            identical_non_timing_results=True,
        )
        passed("E0 and E1 retimed after compilation with identical non-timing outputs")
    record["cache"] = training["cache"]
    record["wall_clock"] = wall
    assert training["cache"]["exact_256_512_mib"]
    passed("Generated BPE-16384 cache, corruption, exact byte budgets and immutable reads")
    assert len({r["design"]["shared_trunk_sha"] for r in models.values()}) == 1
    assert len({r["design"]["embedding_sha"] for r in models.values()}) == 1
    passed("Paired control trunk, tied vocabulary and eligible MTP heads")
    assert len({models[NAMES[i]]["design"]["state_sha"] for i in (0, 1, 3)}) == 1
    record["interventions"] = intervention_checks()
    passed("E2 with zero read gate recovers E1 exactly and a live read changes predictions")
    passed("E3 first differs at position 256 and matches E1 exactly on shorter documents")
    for name in NAMES:
        entry = models[name]
        entry.update(train=results[name]["train"], grouped_train=grouped[name],
                     post_training=training["post_training"][name])
        assert all(entry["cost"][key] == value for key, value in results[name]["cost"].items())
        assert entry["train"]["probe"] == grouped[name]["probe"]
        assert entry["train"]["steps"] + grouped[name]["steps"] >= 60
        assert entry["train"]["moe_health"]["dropped"] == grouped[name]["moe_health"]["dropped"] == 0
        passed(name[:2] + " native grouped full-size optimizer updates")
        passed(name[:2] + " dropless tiled full-size optimizer updates")
        passed(name[:2] + " measured optimizer storage and nonzero gradient coverage")
        passed(name[:2] + " trained isolation, FP32 decode and BF16 commit parity")
        passed(name[:2] + " held-out BPB, rare targets, six benchmarks and draft applicability")
    assert protocol.bootstrap_checks(results) == bootstrap
    record["bootstrap"] = dict(draws=bootstrap["draws"], unit=bootstrap["unit"],
                               comparisons=len(bootstrap["comparisons"]))
    passed("Ten paired contrasts with 5000 document resamples")
    assert {r["train"]["tokens"] for r in results.values()} == {49152}
    assert len({r["train"]["schedule_sha"] for r in results.values()}) == 1
    assert wall["applicable"] and wall["synthetic"] and wall["equal_wall"]["interpolated_targets"] is False
    record["replication"] = dict(updates=paired["updates"], seeds=paired["comparison"]["seeds"],
                                 order_sha=paired["order_sha"], synthetic=True,
                                 comparison=paired["comparison"])
    assert not any(v["replicated_both_axes"] for v in paired["comparison"]["comparisons"].values())
    passed("Direct E4/E1 synchronized targets, equal-token wall speed and two opposite seed orders")

    plot(figures, results, bootstrap, synthetic=True)
    for name in PLOTS:
        inspect_data(name, (figures / name).read_bytes())
    passed("Seven light and dark figure pairs, English, 2160 by 1215")
    subset = tmp / "draftless"
    subset.mkdir()
    ablation = {NAMES[4]: results[NAMES[4]]}
    plot(subset, ablation, protocol.evaluation.bootstrap(ablation), synthetic=True)
    for name in PLOTS:
        inspect_data(name, (subset / name).read_bytes())
    passed("E4-only figures with all draft values inapplicable")
    record["driver"] = audit_driver.check(tmp, results, bootstrap, costs, figures)
    for scenario in record["driver"]["scenarios"]:
        passed("Driver " + scenario)
    assert record["driver"]["real_cli_calls"] == 0
    assert record["driver"]["atomic_snapshots"] == len(NAMES)
    passed("Atomic prefix archives, integrity and partial download recovery")

    # Consolidate transparent maxima from the per-case evidence above.
    rows = list(models.values())
    fp32 = [r["decode"]["maximum"] for r in rows] + [r["overflow"]["max_error"] for r in rows]
    bf16 = [r["rounded_cache"]["maximum"] for r in rows]
    isolation = []
    for r in rows:
        post = r["post_training"]
        fp32.extend((post["decode"]["maximum"], *r["full_window_cache"]["errors"]["torch.float32"].values()))
        fp32.extend(max(d.values()) for d in r["chunks"].values())
        bf16.extend((post["rounded"]["maximum"], *r["full_window_cache"]["errors"]["torch.bfloat16"].values()))
        for check in [r["batched"], r["isolation"], r["grad_isolation"], r["long_isolation"],
                      r["native_inductor"], post["isolation"]]:
            isolation.extend(check[key] for key in ("future", "cross_bos", "cross_row", "gradient_leakage",
                                                   "alone_vs_batch") if key in check)
    for cases in (rows[2]["fast_transactions"]["cases"], rows[3]["ring"]["cases"]):
        for case in cases:
            (fp32 if case["dtype"] == "torch.float32" else bf16).append(
                case.get("maximum", case.get("max_abs")))
    fp32.extend([evidence["token_by_token_window"]["maximum"],
                 evidence["token_by_token_window"]["reclaim_error"]])
    isolation.extend([evidence["fast_wy_serial"]["serial_and_chunked_leakage"],
                      rows[2]["fast_transactions"]["cross_bos"]])
    updates = [r[k] for r in rows for k in ("train", "grouped_train")]
    total = sum(t["steps"] for t in updates)
    summary = dict(
        passed=len(tests), failed=0, finite_updates=total, extra_paired_updates=paired["updates"],
        total_full_size_updates=total + paired["updates"],
        extra_repeated_updates=sum(r["extra_updates"] for r in record.get("timing_recheck", {}).get("arms", {}).values()),
        full_size_targets=sum(t["tokens"] for t in updates), batch=1, context=1024,
        native_grouped_updates=sum(t["steps"] for t in grouped.values()),
        tiled_updates=sum(r["train"]["steps"] for r in rows),
        m1_parity=all(case["bit_exact"] for case in evidence["archived_m1"]["cases"]),
        dropped=sum(t["moe_health"]["dropped"] for t in updates),
        retries=sum(t["moe_health"]["retries"] for t in updates),
        leakage=max(isolation), cache_max=max(fp32), bf16_cache_max=max(bf16),
        associative_recall=rows[2]["recall"]["correct"],
        wy_serial_max=evidence["fast_wy_serial"]["maximum"],
        wy_full_model_max=evidence["fast_model_gradients"]["maximum"],
        expert_max=evidence["expert_normuon"]["maximum"],
        headwise_max=max(max(x["maximum"].values()) for x in evidence["headwise_qk"].values()),
        muon_max=max(evidence["plain_muon"]["maximum"], evidence["expert_normuon"]["maximum"]),
        sinkhorn_max=evidence["balanced_nesterov"]["oracle_error"],
        dispatch_max=evidence["dispatch"]["maximum"],
        grouped_fp32_max=max(r["grouped_integration"]["fp32_grouped_vs_all"]["gradient_max_abs"] for r in rows),
        grouped_bf16_l2=max(r["grouped_integration"]["bf16_grouped_vs_tiled"]["gradient_relative_l2"] for r in rows),
        native_compile_flex=True, native_sequence=native_report["sequence"], torch214_grouped=True,
        native_bf16_grouped_max_l2=native_grouped_error,
        native_rank_changes={n: m["semantic_rank_changes"] for n, m in native_report["models"].items()},
        native_membership_errors=sum(r["native_inductor"]["semantic_slot_diff"] for r in rows),
        native_aligned_probability_max=max(r["native_inductor"]["semantic_probability_max_abs"] for r in rows),
        synthetic_routing_review=[n for n, r in models.items() if r["train"]["moe_health"]["review_required"]],
        synthetic_dead_after_warmup={n: r["train"]["moe_health"]["dead_after_warmup"] for n,r in models.items()},
        native_hidden_max=max(r["native_inductor"]["main_hidden"] for r in rows),
        native_distribution_max=max(r["native_inductor"]["distribution"] for r in rows),
        flex28_gradient_max=max(r["flex_training_28"]["gradient_error"] for r in rows),
        cuda_executed=False, grouped_cuda_preflight="required at runtime",
        driver_scenarios=len(record["driver"]["scenarios"]),
        g4_speed_measured=False,
    )
    assert all(t["status"] == "PASS" for t in tests)
    assert summary["m1_parity"] and summary["leakage"] == summary["dropped"] == 0
    assert summary["associative_recall"] == 64 and total == 300
    assert max(summary[k] for k in ("muon_max", "headwise_max", "sinkhorn_max")) <= 1e-6
    assert max(summary[k] for k in ("cache_max", "bf16_cache_max", "dispatch_max", "grouped_fp32_max",
                                    "native_hidden_max", "wy_serial_max", "wy_full_model_max")) <= 1e-5
    assert summary["grouped_bf16_l2"] <= 0.02 and all(math.isfinite(x) for x in fp32 + bf16)
    assert not torch.cuda.is_initialized() and not BLOCKED
    assert all(digest(ROOT / k) == v for k, v in source_hashes.items())
    outputs = ["native.json", "flex28.json", "training.json",
               *("synthetic/" + n for n in (*PLOTS, *audit_training.FILES))]
    for output in outputs:
        inspect_data(output, (ROOT / output).read_bytes())
    record.update(status="PASS", summary=summary, passed=len(tests), failed=0,
                  outputs={k: digest(ROOT / k) for k in outputs}, language=dict(
                  cyrillic=0, local_windows_paths=0, ascii_sources=True, english=True),
                  limits=["Synthetic CPU evidence only. No GPU qualification or real quality comparison.",
                          "Wall speed and synchronized completed targets are direct measurements. "
                          "Time-matched quality may interpolate fixed validation probes."])
    data.save(path, record)
    inspect_data(path.name, path.read_bytes())
    driver.check_audit()
    if args.package:
        package([*source_hashes, *outputs])
        from verify_v11 import verify
        verify(ROOT / ARCHIVE)
    print(json.dumps(summary, indent=2, allow_nan=False), flush=True)


def main():
    if not __debug__:
        raise RuntimeError("run without -O")
    sys.modules.setdefault("check_v11_cpu", sys.modules[__name__])
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--threads", type=int, default=5, choices=range(1, 33))
    parser.add_argument("--resume", action="store_true", help="reuse numerical cases with unchanged hashes")
    parser.add_argument("--prior-results", type=Path, help="optionally compare independently retimed E0 and E1 results")
    parser.add_argument("--models-only", action="store_true", help="run the 104 numerical cases alone")
    parser.add_argument("--package", action="store_true", help="write the verified CPU ZIP after all checks")
    args = parser.parse_args()
    if args.models_only and args.package:
        parser.error("--package needs all release phases")
    with tempfile.TemporaryDirectory(prefix=".checks-", dir=ROOT, ignore_cleanup_errors=True) as scratch:
        tmp = Path(scratch)
        environment(tmp, args.threads)
        import torch
        if str(torch.__version__) != "2.14.1+cpu" or torch.cuda.is_initialized():
            raise RuntimeError("the primary audit requires PyTorch 2.14.1+cpu")
        torch.set_num_threads(args.threads)
        torch.set_num_interop_threads(1)
        torch.set_float32_matmul_precision("highest")
        evidence = ROOT / ".evidence" / "models.json"
        report = json.loads(evidence.read_text(encoding="utf-8")) if args.resume and evidence.exists() else {}
        if (report.get("status") != "PASS" or report.get("threads") != args.threads
                or report.get("version") != str(torch.__version__)
                or report.get("source_sha") != model_identity()):
            report = numerical(tmp, args)
        else:
            assert len(report["tests"]) == 104 and all(t["status"] == "PASS" for t in report["tests"])
            print("Verified completed numerical phase and source identity", flush=True)
        if not args.models_only:
            assemble(tmp, args, report)


if __name__ == "__main__":
    main()
