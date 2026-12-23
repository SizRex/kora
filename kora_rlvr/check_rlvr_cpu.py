"""Offline release audit using only CPU computation, local toolchains and synthetic data."""
from __future__ import annotations

import argparse
import ast
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import re
import string
import subprocess
import sys
import tempfile
import time
import zipfile

sys.dont_write_bytecode = True
os.environ.update(CUDA_VISIBLE_DEVICES="-1", CARGO_NET_OFFLINE="true", TOKENIZERS_PARALLELISM="false",
                  PYTHONUTF8="1", HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1")
HERE = Path(__file__).resolve().parent
if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run the CPU audit with Python assertions enabled")
    local = HERE.parent / ".venv/Scripts/python.exe"
    if not getattr(importlib.util.find_spec("torch"), "origin", None) and local.is_file():
        if Path(sys.executable).resolve() != local.resolve():
            raise SystemExit(subprocess.call([str(local), "-B", str(Path(__file__).resolve()), *sys.argv[1:]]))


def offline_guard(name, args):
    if name in {"socket.connect", "socket.getaddrinfo", "socket.sendto"}:
        raise AssertionError("offline audit attempted network access")
    if name == "subprocess.Popen":
        exe = Path(str(args[0])).stem.lower()
        if exe in {"colab", "nvcc", "nvidia-smi", "curl", "wget", "pip"}:
            raise AssertionError("forbidden audit executable " + exe)


if __name__ == "__main__":
    sys.addaudithook(offline_guard)

import torch
from rlvr_paths import RS
import check_cuda_cpu
import check_rlvr_driver as driver_checks
import check_rlvr_model as checks
import check_rlvr_verifiers as verifiers
import export_kora_bin as binary
import kora_data as kd
import kora_model as km
import kora_train as kt
from run_kora_rs_colab import gpu_target
import rlvr_eval
from rlvr_config import Settings
from rlvr_data import Task
from rlvr_rollout import ImageWriter, NativeRollout, TorchRollout, native_smoke
from rlvr_train import collect_rollouts
from rlvr_verify import VerifierPool
import run_kora_rlvr as driver

EXE = "kora-rs.exe" if os.name == "nt" else "kora-rs"
CPU = RS / "target/release" / EXE
SIM = RS / "target/sim/release" / EXE


def run(cmd, *, cwd=RS, env=None, ok=True):
    p = subprocess.run(list(map(str, cmd)), cwd=cwd, timeout=900, capture_output=True, encoding="utf8",
                       errors="replace", env={**os.environ, **(env or {})})
    if (p.returncode == 0) != ok:
        raise RuntimeError(f"unexpected exit {p.returncode} for {cmd}\n{p.stdout[-800:]}\n{p.stderr[-2000:]}")
    return p


def build():
    report = {}
    def unavailable(*args, **kwargs):
        raise FileNotFoundError("synthetic toolchain")
    for cap, sm in [("8.0", "80"), ("8.9", "89"), ("9.0", "90"), ("12.0", "120"),
                    ("12.0\n8.0", "80"), ("unknown", "auto")]:
        def query(cmd, **kwargs):
            assert cmd[1] == "--query-gpu=compute_cap"
            return subprocess.CompletedProcess(cmd, 0, stdout=cap)
        assert gpu_target("auto", query) == sm
    assert gpu_target("auto", unavailable) == "auto" and gpu_target("120", unavailable) == "120"
    report["mocked_architectures"] = [80, 89, 90, 120]
    for key, extra in (("cpu", []), ("cuda-sim", ["--features", "cuda-sim", "--target-dir", "target/sim"])):
        flags = ["--release", "--locked", *extra]
        run(["cargo", "build", *flags])
        output = run(["cargo", "test", *flags]).stdout
        count = sum(int(n) for n in re.findall(r"test result: ok\. (\d+) passed", output))
        assert count >= (16 if key == "cpu" else 19)
        run(["cargo", "clippy", *flags, "--all-targets", "--", "-D", "warnings"])
        report[key] = dict(tests=count, clippy_all_targets="PASS")
    run(["cargo", "clippy", "--locked", "--", "-D", "warnings"])
    abi = check_cuda_cpu.static_audit()
    report.update(kernels=len(abi["kernel_arity"]), abi=len(abi["ffi_arity"]), decode_transfers=abi["decode_transfers"],
                  clippy="PASS", rustc=run(["rustc", "--version"]).stdout.strip(),
                  sanitizer=check_cuda_cpu.sanitizer(run))
    return report


def legacy_binary(home):
    """Build the original release in a scratch directory with the same compiler and lockfile."""
    if not (RS.parent / ".git").exists():
        return None
    archive = home / "original.zip"
    p = subprocess.run(["git", "archive", "--format=zip", "-o", str(archive), "38695f6:kora_rs"],
                       cwd=RS.parent, capture_output=True, timeout=60)
    if p.returncode:
        return None
    dest = home / "original"
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            if name in {"Cargo.lock", "Cargo.toml", "build.rs"} or re.fullmatch(r"src/\w+\.rs", name):
                z.extract(name, dest)
    assert (dest / "Cargo.toml").is_file(), "missing baseline Rust sources"
    run(["cargo", "build", "--release", "--locked"], cwd=dest)
    return dest / "target/release" / EXE


def sampler(home, legacy):
    tok, tp = checks.tokenizer(home)
    m = checks.synthetic_model(home, checks.tiny_config(), tp)
    image = home / "model.bin"
    reusable = ImageWriter(m, tp)
    first_hash = reusable.write(image)
    with torch.no_grad():
        saved = m.emb.weight[18].clone()
        m.emb.weight[18].add_(.05)
        assert reusable.write(image) != first_hash
        m.emb.weight[18].copy_(saved)
    assert reusable.write(image) == first_hash
    smoke = native_smoke(m, tp, SIM, 8, device="cuda-sim", scratch=home)
    assert smoke["greedy_spec_cpu_exact"] and smoke["sampled_repeat_exact"]
    binary.export(home / "model_bf16.pt", tp, home / "official.bin")
    assert image.read_bytes() == (home / "official.bin").read_bytes()
    prompts = [[0, 37, 48, 37, 91, 5, 4], [0, 20, 20, 5, 4], [0, 31, 45, 0, 3, 69, 32, 5, 4],
               [0] + [10, 11, 12, 13] * 19 + [0, 27, 24]]
    prompts += [[0, 3, i, 57, 57, 5, 4] for i in range(70, 74)]
    rows = [dict(id=i, ids=p, stops=[]) for i, p in enumerate(prompts)]
    source, dest = home / "input.jsonl", home / "output.jsonl"

    def generate(exe, device, batch, *options, inputs=None, ok=True):
        source.write_text("".join(json.dumps(r) + "\n" for r in (rows if inputs is None else inputs)), encoding="utf8")
        args = [exe, "batch-gen", "--model", image, "--device", device, "--in", source, "--out", dest,
                "--batch", batch, "--threads", 4, "--max-tokens", 12, *options]
        run(args, ok=ok)
        return [json.loads(s) for s in dest.read_text(encoding="utf8").splitlines()] if ok else None

    greedy = generate(CPU, "cpu", 1)
    if legacy:
        assert greedy == generate(legacy, "cpu", 32)
    for exe, device in ((CPU, "cpu"), (SIM, "cuda-sim")):
        assert greedy == generate(exe, device, 32, "--temperature", 0, "--top-p", .01, "--seed", 7)
        spec = generate(exe, device, 8, "--spec", "--temperature", 0)
        assert [x["ids"] for x in spec] == [x["ids"] for x in greedy]
        if legacy:
            assert spec == generate(legacy, "cpu", 8, "--spec")
        assert sum(r["stats"]["offered"] for r in spec) > 0
    opts = ["--temperature", 0.8, "--top-p", 0.95, "--seed", 29, "--n-samples", 8]
    baseline = generate(CPU, "cpu", 32, *opts)
    assert len(baseline) == 64 and len({r["seed"] for r in baseline}) == 64
    assert all((r["id"], r["sample"]) == divmod(i, 8) for i, r in enumerate(baseline))
    assert len({tuple(r["ids"]) for r in baseline[:8]}) >= 6
    assert baseline == generate(CPU, "cpu", 5, *opts)
    assert baseline == generate(SIM, "cuda-sim", 64, *opts)
    expected = [r["ids"] for r in baseline]
    for exe, device in ((CPU, "cpu"), (SIM, "cuda-sim")):
        spec = generate(exe, device, 32, *opts, "--spec")
        assert [r["ids"] for r in spec] == expected
    other = generate(CPU, "cpu", 1, "--seed", 30, "--temperature", .8, "--top-p", .95)
    assert other[0]["ids"] != expected[0]
    replay = [dict(id=0, ids=prompts[0], stops=[], seed=baseline[i]["seed"], temperature=.8, top_p=.95)
              for i in range(7, -1, -1)]
    assert [r["ids"] for r in generate(SIM, "cuda-sim", 3, inputs=replay)] == expected[:8][::-1]
    fallback = TorchRollout(m, batch=4)
    torch_ids = fallback.generate(prompts, 8, 12, .8, .95, 29, stops=[])
    assert torch_ids == expected
    assert torch_ids == TorchRollout(m, batch=19).generate(prompts, 8, 12, .8, .95, 29, stops=[])
    for key, value in (("--temperature", "NaN"), ("--temperature", -0.01), ("--top-p", 0),
                       ("--top-p", 1.001), ("--n-samples", 0), ("--seed", -1)):
        generate(CPU, "cpu", 1, key, value, ok=False)
    generate(CPU, "cpu", 1, "--temperature", 1, "--bayes-guard", ok=False)
    assert not list(home.glob("*.partial"))
    return dict(greedy_exact=True, original_release="38695f6" if legacy else None, spec_exact=True,
                refreshed_in_place=True, startup_smoke=True, sample_spec_exact=True, cuda_sim_exact=True, torch_exact=True, distinct_streams=len(baseline),
                compared_token_ids=sum(map(len, expected)), replay_order_independent=True, invalid_options=7,
                sample_sha256=hashlib.sha256(json.dumps(expected).encode()).hexdigest())


def resampling(home):
    tok, tp = checks.tokenizer(home)
    policy = checks.synthetic_model(home, checks.tiny_config(), tp)
    tasks = [Task(str(i), "math", f"One plus one? Example {i}", answer="2") for i in range(4)]
    cfg = Settings(prompts=2, group_size=4, max_tokens=8, max_prompt=100, code_fraction=0, resample_rounds=1)

    class Scripted:
        last = {}
        calls = 0

        def refresh(self):
            pass

        def generate(self, prompts, samples, budget, temperature, top_p, seed):
            self.calls += 1
            return [kd.plain(tok, "2" if self.calls == 2 and i % 2 else "3") + [kd.END]
                    for i in range(len(prompts) * samples)]

    scripted = Scripted()
    with VerifierPool(2, synthetic=True) as pool:
        samples, stats = collect_rollouts(policy, tok, tasks, scripted, pool, cfg, 0)
    assert scripted.calls == 2 and len(samples) == 8 and stats["zero_var_groups_frac"] == .5
    assert stats["sampled_groups"] == 4 and stats["pass_rate"] == .25 and stats["eos_rate"] == 1.
    return dict(rounds=2, groups=4, retained=2, zero_variance=0.5)


def eval_checks(home):
    tok, tp = checks.tokenizer(home)
    model = checks.synthetic_model(home, checks.tiny_config(), tp)
    human = [dict(task_id="test", prompt="def inc(x):\n", entry_point="inc", test="def check(f): assert f(1) == 2")]
    mbpp = [dict(task_id=17, text="Increment.", test_list=["assert inc(1)==2"], test_setup_code="")]
    for name, rows in (("human", human), ("mbpp", mbpp)):
        ids, _, tests = rlvr_eval.generation_inputs(name, rows, tok, 128, 32)[0]
        assert ids[:2] == [0, 3] and ids[-2:] == [5, 4] and "assert" in tests
    gsm = [{"question": "One plus one?", "answer": "#### 2"}]
    with VerifierPool(2, synthetic=True) as pool:
        stat = rlvr_eval.generate_score("gsm8k", gsm, model, tok, TorchRollout(model, 1), pool, Settings())
    assert stat["n"] == 1 and len(stat["inputs_sha256"]) == 64
    arc = [dict(question="Which?", choices=dict(text=["a", "b"], label=["A", "B"]), answerKey="A")]
    piqa = [dict(goal="Move it.", sol1="Push.", sol2="Wait.", label=0)]
    wiki = [dict(text="= A ="), dict(text="A short synthetic story, a short synthetic story.")]
    reports = {"human": stat, "mbpp": stat, "gsm8k": stat}
    for key, rows in (("arc_easy", arc), ("piqa", piqa), ("wiki", wiki)):
        reports[key] = dict(rlvr_eval.ke.evaluate(model, tok, key, rows, batch=1), inputs_sha256="test")
    after = {k: v.copy() for k, v in reports.items()}
    after["wiki"]["ppl"] += 1
    assert rlvr_eval.compare(reports, after)["wiki"]["ppl"]["regression"]
    after["human"]["inputs_sha256"] = "different"
    driver_checks.expect(RuntimeError, lambda: rlvr_eval.compare(reports, after))
    return dict(code_chat_prompts=True, gsm8k_eval=True, likelihood_guards=True, mismatched_inputs_rejected=True)


def large_export(home):
    rng = random.Random(389)
    texts = ("".join(rng.choices(string.ascii_letters, k=15)) for _ in range(16_000))
    tok = kd.fit(texts, 32768)
    path = home / "tokenizer.json"
    path.write_text(tok.to_str(), encoding="utf8")
    torch.manual_seed(282)
    m = km.Model().eval()
    m.frequency = torch.arange(32768)
    m.export_meta = dict(tokenizer_sha256=kt.sha_file(path))
    with torch.no_grad():
        for p in m.parameters():
            p.copy_(p.bfloat16())
    engine = NativeRollout(m, path, 4, executable=CPU, device="cpu", scratch=home)
    try:
        engine.refresh()
        elapsed = engine.last["image_s"]
        image_size = engine.last["image_bytes"]
        assert 378_000_000 < image_size < 390_000_000
        prompts = [[0, 3, 97, 5, 4], [0, 3, 127, 65, 5, 4]]
        expected = engine.generate(prompts, 2, 4, .8, .95, 498, stops=[])
        engine.executable = SIM
        engine.device = "cuda-sim"
        assert expected == engine.generate(prompts, 2, 4, .8, .95, 498, stops=[])
        assert expected == TorchRollout(m, 4).generate(prompts, 2, 4, .8, .95, 498, stops=[])
    finally:
        engine.close()
    return dict(image_bytes=image_size, write_seconds_cpu=elapsed, seed_parity_ids=sum(map(len, expected)),
                cuda_sim_and_torch_exact=True)


def sources():
    files = driver.inventory()
    for path in HERE.iterdir():
        if path.is_file() and (path.suffix in (".py", ".md") or path.name == ".gitignore"):
            files["kora_rlvr/" + path.name] = path
    for name in ("README.md", "tests/asan_cpu.cpp", "check_cuda_cpu.py", "check_kora_rs_cpu.py"):
        files["kora_rs/" + name] = RS / name
    cyrillic = re.compile(r"[\u0400-\u052f\u1c80-\u1c8f\u2de0-\u2dff\ua640-\ua69f\U0001e030-\U0001e08f]")
    for name, path in files.items():
        text = path.read_text(encoding="utf8")
        if cyrillic.search(text):
            raise ValueError("unexpected Cyrillic in " + name)
        if path.suffix == ".py":
            ast.parse(text, filename=str(path))
    mirror = HERE.parent / "kora_rs"
    mirrored = []
    if mirror.is_dir() and mirror.resolve() != RS.resolve():
        names = ["build.rs", "run_kora_rs_colab.py", "cuda/kora_abi.h", "cuda/kora_cuda.cu",
                 "cuda/kora_kernels.cuh", "cuda/kora_sampling.cuh", "tests/sample_cta.cpp", "src/arch.rs", "src/cuda.rs", "src/generate.rs", "src/lib.rs",
                 "src/main.rs", "src/sampling.rs", "src/verify.rs", "tests/asan_cpu.cpp", "tests/kernels_cpu.cpp"]
        for name in names:
            assert (RS / name).read_bytes() == (mirror / name).read_bytes(), name
            mirrored.append(name)
    return dict(checked=len(files), cyrillic=0, mirrored=mirrored, sha256=driver.fingerprint(files),
                cloud_sha256=driver.fingerprint(driver.inventory()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=min(6, os.cpu_count() or 1))
    args = parser.parse_args()
    if not 1 <= args.threads <= 32:
        parser.error("use 1 to 32 threads")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    report = dict(cpu=True, synthetic=True, gpu_executed=False, cu=0, colab_calls=0, network_calls=0,
                  python=sys.version.split()[0], torch=str(torch.__version__), threads=args.threads)
    start = time.perf_counter()

    def group(name, fn, *args):
        print("Checking " + name, flush=True)
        then = time.perf_counter()
        values = fn(*args)
        report[name] = {**values, "elapsed_s": round(time.perf_counter() - then, 3)}
        print("PASS " + name, flush=True)
        gc.collect()

    with tempfile.TemporaryDirectory(dir=HERE, prefix=".audit-") as tmp:
        home = Path(tmp)
        group("sources", sources)
        group("driver", driver_checks.audit, home / "driver")
        group("math", verifiers.math)
        group("code", verifiers.code)
        group("data", verifiers.data)
        group("formulas", checks.formulas)
        group("full_size", checks.full_size)
        group("rust", build)
        original = legacy_binary(home)
        group("sampling", sampler, home, original)
        group("resampling", resampling, home)
        group("accumulation", checks.accumulation, home)
        group("evaluation", eval_checks, home)
        group("integration", checks.integration, home, run, CPU, SIM)
        group("large_export", large_export, home)
        assert report["sources"]["sha256"] == sources()["sha256"], "sources changed during audit"
    report.update(status="PASS", elapsed_s=round(time.perf_counter() - start, 3))
    kt.save_json(HERE / "audit.json", report)
    print(json.dumps({"status": "PASS", "seconds": report["elapsed_s"], "cu": 0, "report": "audit.json"}))


if __name__ == "__main__":
    main()
