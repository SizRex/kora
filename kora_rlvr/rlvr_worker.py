"""Cloud-only supervisor and worker. Nothing runs on import."""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

from rlvr_config import SFT, Settings, mirror_for
from rlvr_paths import HERE, RS

ROOT = HERE.parent
OUT = ROOT / "out"
REPORTS = ("summary.json", "source_probe.json", "metrics.jsonl", "checkpoint.json", "eval_sft.json",
           "eval_rlvr.json", "comparison.json")


def write(path, obj):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(obj, allow_nan=False, sort_keys=True), encoding="utf8")
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text(encoding="utf8")) if path.is_file() else {}


def stage(name):
    write(ROOT / "stage.json", {"stage": name})
    print(json.dumps({"stage": name}), flush=True)


def job_options():
    if not sys.platform.startswith("linux") or Path.cwd().resolve() != Path("/content"):
        raise RuntimeError("only a disposable Linux /content runtime is supported")
    job = read(ROOT / "job.json")
    if (job.get("keep_forever") is not True or job.get("mode") not in {"probe", "train"}
            or str(ROOT) != job["remote"] or ROOT != Path("/content/kora_rlvr_" + job["run_id"])
            or job.get("mirror") != str(mirror_for(job["run_id"])) or job["sft"] != str(SFT)):
        raise ValueError("invalid cloud job identity")
    return job


def supervise(job):
    start = time.monotonic()
    OUT.mkdir(exist_ok=False)

    def emit(status, **extra):
        progress = read(OUT / "progress.json")
        fields = ("step", "cycle", "tokens", "seconds", "pass_rate", "zero_var_groups_frac", "mean_resp_len",
                  "eos_rate", "distinct_4", "echo_4", "kl_div", "clip_frac", "copy_lambda", "grad_norm")
        state = dict(run_id=job["run_id"], source_sha256=job["source_sha256"], nonce=job["nonce"],
                     mode=job["mode"], status=status, keep_forever=True, evaluate=job["settings"]["evaluate"],
                     stage=read(ROOT / "stage.json").get("stage", "preflight"),
                     elapsed_s=round(time.monotonic() - start, 1),
                     progress={k: progress[k] for k in fields if k in progress}, **extra)
        write(ROOT / "state.json", state)

    emit("running")
    try:
        child = subprocess.Popen([sys.executable, "-B", "-u", str(Path(__file__).resolve()), "--work"],
                                 cwd="/content", stdin=subprocess.DEVNULL, close_fds=True)
        while child.poll() is None:
            emit("running")
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                continue
        if child.returncode:
            failure = read(OUT / "failure.json")
            raise RuntimeError(failure.get("error", f"worker exited {child.returncode}"))
        reports = {}
        for name in REPORTS:
            path = OUT / name
            if path.is_file():
                reports[name] = dict(bytes=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        if not read(OUT / "summary.json").get("complete"):
            raise RuntimeError("worker did not produce a complete summary")
        emit("complete", files=reports)
    except BaseException as exc:
        emit("error", error=str(exc)[:480])
        raise


def dependencies():
    import ctypes
    missing = [key for key in ("numpy", "pyarrow", "tokenizers", "requests") if importlib.util.find_spec(key) is None]
    if missing:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check", *missing],
                       check=True, timeout=600)
    try:
        ctypes.CDLL("libseccomp.so.2")
    except OSError:
        subprocess.run(["apt-get", "update", "-qq"], check=True, timeout=300)
        subprocess.run(["apt-get", "install", "-y", "-qq", "libseccomp2"], check=True, timeout=300)
        ctypes.CDLL("libseccomp.so.2")


def rust_ready(env):
    if not all(shutil.which(x, path=env["PATH"]) for x in ("rustc", "cargo")):
        return False
    result = subprocess.run(["rustc", "--version"], env=env, text=True, capture_output=True, timeout=30)
    match = re.match(r"rustc (\d+)\.(\d+)", result.stdout)
    return bool(match and tuple(map(int, match.groups())) >= (1, 89))


def bootstrap_rust(env):
    """Use a job-local minimal toolchain only on a fresh machine without usable Rust."""
    from urllib.request import urlopen
    url = "https://static.rust-lang.org/rustup/dist/x86_64-unknown-linux-gnu/rustup-init"
    with urlopen(url + ".sha256", timeout=30) as resp:
        expected = resp.read(512).decode("ascii").split()[0]
    with urlopen(url, timeout=90) as resp:
        payload = resp.read(64 * 1024**2)
    if hashlib.sha256(payload).hexdigest() != expected:
        raise RuntimeError("Rust installer checksum mismatch")
    tool = ROOT / "rustup-init"
    tool.write_bytes(payload)
    tool.chmod(0o700)
    env.update(RUSTUP_HOME=str(ROOT / "rustup"), CARGO_HOME=str(ROOT / "cargo"),
               RUSTUP_INIT_SKIP_PATH_CHECK="yes")
    subprocess.run([str(tool), "-y", "--no-modify-path", "--profile", "minimal",
                    "--default-toolchain", "1.90.0"], env=env, check=True, timeout=900)
    env["PATH"] = str(ROOT / "cargo/bin") + os.pathsep + env["PATH"]


def build_native(cfg):
    from run_kora_rs_colab import gpu_target
    nvcc = shutil.which("nvcc")
    env = dict(os.environ)
    env["PATH"] = str(Path.home() / ".cargo/bin") + os.pathsep + env["PATH"]
    if cfg.rollout_engine == "torch" and (not cfg.evaluate or not nvcc or not rust_ready(env)):
        return None
    if not nvcc:
        raise RuntimeError("CUDA toolkit unavailable, select --rollout-engine torch")
    stage("build_native")
    if not rust_ready(env):
        bootstrap_rust(env)
    env.update(KORA_CUDA_ARCH=gpu_target(cfg.cuda_arch), CUDA_HOME=str(Path(nvcc).resolve().parent.parent),
               CARGO_TARGET_DIR=str(RS / "target"), NVCC=nvcc)
    build = subprocess.run(["cargo", "build", "--release", "--locked", "--features", "cuda"],
                           cwd=RS, env=env, timeout=1200)
    if build.returncode:
        if cfg.rollout_engine == "torch":
            print("Optional native evaluator unavailable. Evaluating with the cached PyTorch decoder.", flush=True)
            return None
        raise RuntimeError("native build failed")
    return RS / "target/release/kora-rs"


def mirror_report(name, mirror):
    from kora_train import atomic_file, sha_file
    src = OUT / name
    dest = mirror / name
    atomic_file(dest, lambda f: f.write(src.read_bytes()))
    if sha_file(src) != sha_file(dest):
        raise OSError("Drive report checksum mismatch")


def work(job):
    stage("preflight")
    if not Path("/content/drive/MyDrive").is_dir() or not os.path.ismount("/content/drive"):
        raise RuntimeError("mount Google Drive at /content/drive first")
    mirror = Path(job["mirror"])
    if mirror.exists():
        raise FileExistsError("Drive output exists, select a fresh run ID")
    cfg = Settings(**job["settings"]).validate()
    probe = job["mode"] == "probe"
    dependencies()
    import torch
    import kora_model as km
    import kora_train as kt
    from kora_chat import tokenizer_for
    from rlvr_data import prepare
    from rlvr_eval import compare, evaluate, evaluation_set
    from rlvr_rollout import NativeRollout, TorchRollout, native_smoke
    from rlvr_train import train
    from rlvr_verify import VerifierPool, preflight

    start = time.perf_counter()
    torch.set_num_threads(min(os.cpu_count() or 2, 6))
    torch.manual_seed(cfg.seed)
    checks = preflight()
    mirror.mkdir(parents=True, exist_ok=False)
    summary = dict(run_id=job["run_id"], mode=job["mode"], mirror=str(mirror), keep_forever=True,
                   settings=asdict(cfg), sandbox=checks, source_sha256=job["source_sha256"])
    weights, tokenizer = Path(SFT / "model_bf16.pt"), Path(SFT / "tokenizer.json")
    tok, room = None, cfg.max_prompt
    if not probe:
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("an existing BF16 CUDA device is required")
        summary.update(device=torch.cuda.get_device_name(), sm="".join(map(str, torch.cuda.get_device_capability())))
        if cfg.cuda_arch != "auto" and summary["sm"] != cfg.cuda_arch:
            raise RuntimeError("requested SM does not match the selected device")
        if not weights.is_file() or not tokenizer.is_file():
            raise FileNotFoundError("missing SFT checkpoint or tokenizer in " + str(SFT))
        stage("load_sft")
        kt.verify_snapshot(weights)
        reference = km.load_model(weights, "cuda").requires_grad_(False)
        if sum(p.numel() for p in reference.parameters()) != km.DEFAULT_PARAMS[0]:
            raise RuntimeError("expected the trained Kora-150M configuration")
        if not (reference.c.static_engram and reference.c.semantic == "shared"
                and reference.c.copydoc == "single" and reference.c.witness and reference.c.confidence_guard
                and reference.c.depth_route and reference.c.mtp):
            raise RuntimeError("unexpected Kora architecture")
        tok = tokenizer_for(reference, tokenizer)
        room = min(cfg.max_prompt, reference.c.context - cfg.max_tokens)
        if room < 4:
            raise ValueError("response budget exceeds the Kora context")
        native = build_native(cfg)
        if native is not None:
            stage("native_smoke")
            summary["native_smoke"] = native_smoke(reference, tokenizer, native, cfg.batch)
            print(json.dumps({"native_smoke": summary["native_smoke"]}), flush=True)
        summary.update(rollout_engine=cfg.rollout_engine, eval_engine="kora-rs" if native else "torch")
    with VerifierPool(cfg.workers, cfg.timeout) as pool:
        stage("source_probe")
        tasks, held_out, sources = prepare(pool, limit=2 if probe else cfg.pool_per_split, max_scan=cfg.max_scan,
                                          tok=tok, room=room, use_kodcode=cfg.use_kodcode)
        kt.save_json(OUT / "source_probe.json", sources)
        mirror_report("source_probe.json", mirror)
        summary["pool"] = sources["tasks"]
        if not probe:
            identity = dict(sft_sha256=kt.sha_file(weights), tokenizer_sha256=kt.sha_file(tokenizer),
                            pool_sha256=sources["pool_sha256"], exclusions_sha256=sources["exclusions"]["sha256"])
            if cfg.evaluate:
                stage("eval_sft")
                eval_data = evaluation_set(held_out, cfg)
                before = evaluate(reference, tok, tokenizer, eval_data, pool, cfg, OUT / "eval_sft.json", native)
                mirror_report("eval_sft.json", mirror)
            stage("train")
            policy = km.load_model(weights, "cuda")
            engine = (NativeRollout(policy, tokenizer, cfg.batch, executable=native)
                      if cfg.rollout_engine == "kora-rs" else TorchRollout(policy, cfg.batch))
            try:
                resume = (Path(mirror_for(job["resume_from"]) / "latest.pt") if job["resume_from"] else None)
                summary["training"] = train(policy, reference, tok, tasks, engine, pool, cfg, OUT, mirror,
                                            tokenizer, identity, resume=resume)
            finally:
                engine.close()
            del engine, policy
            mirror_report("checkpoint.json", mirror)
            for name in ("model_bf16.pt", "latest.pt", "tokenizer.json"):
                kt.verify_snapshot(mirror / name)
            if cfg.evaluate:
                stage("eval_rlvr")
                final = km.load_model(OUT / "model_bf16.pt", "cuda").requires_grad_(False)
                after = evaluate(final, tok, OUT / "tokenizer.json", eval_data, pool, cfg, OUT / "eval_rlvr.json", native)
                summary["comparison"] = compare(before, after)
                kt.save_json(OUT / "comparison.json", summary["comparison"])
                mirror_report("eval_rlvr.json", mirror)
                mirror_report("comparison.json", mirror)
    stage("complete")
    summary.update(complete=True, seconds=time.perf_counter() - start)
    kt.save_json(OUT / "summary.json", summary)
    mirror_report("summary.json", mirror)


def main():
    job = job_options()
    if sys.argv[1:] == ["--work"]:
        try:
            work(job)
        except BaseException as exc:
            write(OUT / "failure.json", {"error": type(exc).__name__ + ": " + str(exc)[:400]})
            raise
    elif len(sys.argv) == 1:
        supervise(job)
    else:
        raise ValueError("unexpected worker arguments")


if __name__ == "__main__":
    main()
