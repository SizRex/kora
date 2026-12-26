"""CPU numerical parity, KoraFlash, HTTP/SSE and KORA2 throughput qualification."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import zlib

ROOT = Path(__file__).resolve().parent
WORK = ROOT / ".work"
ARTIFACTS = ROOT / "artifacts"
AUDIT = ROOT / "audit_kora_rs_v27.json"
EXE = "kora-rs-v27" + (".exe" if os.name == "nt" else "")
MODES = ("BF16", "Q8_0", "Q4_0")
PILOT = "V27_J3_D1_D2_D3_D4.pt"
ARM = "CUSTOM:j3+d1+d2+d3+d4"
DOMAINS = ("en", "code", "cosmo", "wiki")
sys.dont_write_bytecode = True
for key in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
    os.environ[key] = ""
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "2"
(WORK / "tmp").mkdir(exist_ok=True, parents=True)
for key in ("TMP", "TEMP", "TMPDIR"):
    os.environ[key] = str(WORK / "tmp")
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["CARGO_TARGET_DIR"] = str(ROOT / "target")
os.environ["TORCH_HOME"] = str(WORK / "torch")
os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(WORK / "inductor")

import numpy as np
import torch

import export_kora_v27 as kora


def require(ok, message):
    if not ok:
        raise AssertionError(message)


def run(*cmd, expect_error=False):
    result = subprocess.run([str(x) for x in cmd], cwd=ROOT, capture_output=True, text=True)
    if expect_error:
        require(result.returncode != 0, "Invalid input was accepted")
        return result.stderr
    if result.returncode:
        raise RuntimeError(f"{Path(cmd[0]).name} failed\n{result.stdout}\n{result.stderr}")
    return result.stdout.strip()


def record(data):
    tmp = WORK / "audit.partial"
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, AUDIT)


def checkpoint(root):
    for directory in (root / "kora_v27" / "run_w11_256m", root / "kora_v27_local" / "run_w11_256m"):
        for path in (directory / "ckpts" / PILOT, directory / PILOT):
            if path.is_file():
                return path
    raise FileNotFoundError(f"Missing {PILOT}, supply --checkpoint")


def validation(root):
    location = root / "local_cache_v7"
    digest = json.loads((location / "current_256.json").read_text())["sha256"]
    return location / f"v1_{digest}"


class HeldOut:
    """One ByteLevel vocabulary character represents exactly one source byte."""
    def __init__(self, path):
        index = json.loads((path / "index.json").read_text())
        self.digest = kora.file_sha(path / "index.json")
        self.paths = {}
        self.docs = {}
        for name in ("tokenizer.json", *(f"val_{s}.{ext}" for s in DOMAINS for ext in ("u16", "u64"))):
            p = path / name
            require(kora.file_sha(p) == index["files"][name]["sha256"], f"Checksum mismatch: {name}")
            self.paths[name] = p
        tok = json.loads(self.paths["tokenizer.json"].read_text(encoding="utf-8"))
        vocab = tok["model"]["vocab"]
        require(tok["decoder"]["type"] == "ByteLevel" and set(vocab.values()) == set(range(16384)),
                "Expected the pilot ByteLevel vocabulary")
        self.lengths = {i: len(word) for word, i in vocab.items()}
        for domain in DOMAINS:
            offsets = np.fromfile(self.paths[f"val_{domain}.u64"], dtype="<u8")
            tokens = np.fromfile(self.paths[f"val_{domain}.u16"], dtype="<u2")
            require(offsets[0] == 0 and offsets[-1] == len(tokens)
                    and np.all(offsets[1:] > offsets[:-1]) and int(tokens.max()) < len(vocab),
                    f"Invalid {domain} validation layout")
            self.docs[domain] = tokens[:int(offsets[1])].astype(int).tolist()

    def pack(self, per_document):
        ids, targets = [], []
        for source in DOMAINS:
            doc = self.docs[source][:per_document]
            require(len(doc) == per_document, "First validation document is too short")
            ids.extend([16384, *doc[:-1]])
            targets.extend(doc)
        return ids, targets, sum(self.lengths[i] for i in targets)


def portable_build():
    """Strip machine-dependent panic locations without hard-coded drive names."""
    registry = Path(os.environ.get("CARGO_HOME", Path.home() / ".cargo")).resolve()
    flags = []
    if os.name == "nt":
        flags.extend(("-Ctarget-feature=+crt-static", "-Clink-arg=/Brepro"))
    for source, alias in ((ROOT, "kora"), (registry, "cargo")):
        for path in dict.fromkeys((source.as_posix(), str(source))):
            flags.append(f"--remap-path-prefix={path}={alias}")
    os.environ["CARGO_ENCODED_RUSTFLAGS"] = "\x1f".join(flags)


def build(tmp):
    print("Checking Rust, building instrumented and release binaries", flush=True)
    portable_build()
    run("cargo", "fmt", "--", "--check")
    report = run("cargo", "test", "--locked")
    clippy = run("cargo", "clippy", "--locked", "--all-targets", "--all-features", "--", "-D", "warnings")
    run("cargo", "clippy", "--", "-D", "warnings")
    binary = ROOT / "target" / "release" / EXE
    counted = tmp / EXE
    run("cargo", "build", "--release", "--locked", "--features", "allocation-check")
    shutil.copyfile(binary, counted)
    counted.chmod(0o755)
    run("cargo", "build", "--release", "--locked")
    tests = [line.strip() for line in report.splitlines() if line.startswith("test result:")]
    native = binary.read_bytes().lower()
    require(str(ROOT).lower().encode() not in native and ROOT.as_posix().lower().encode() not in native,
            "Release executable contains the local project path")
    if os.name == "nt":
        require(not re.search(rb"[a-z]:[\\/][a-z0-9._ -]{5,}", native),
                "Release executable contains a local drive path")
        require(b"vcruntime140.dll" not in native, "Expected the static MSVC runtime")
    return binary, counted, dict(no_local_build_paths=True, static_msvc=os.name == "nt", tests=tests, clippy="pass", clippy_output=clippy, fmt="pass",
                                 release="pass", rustc=run("rustc", "-V"), cargo=run("cargo", "-V"),
                                 file=binary.relative_to(ROOT).as_posix(), bytes=binary.stat().st_size,
                                 sha256=kora.file_sha(binary))


def cpu_name():
    if os.name == "nt":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    if Path("/proc/cpuinfo").is_file():
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.partition(":")[2].strip()
    return platform.processor()


def image_path(family, mode):
    return ARTIFACTS / f"{family}-{mode.lower()}.kora2"


def read_image(path):
    with path.open("rb") as f:
        magic, version, n, base, size, digest = kora.PREFIX.unpack(f.read(64))
        header = json.loads(f.read(n))
    require(magic == kora.MAGIC and version == 2 and base == kora.align(64+n)
            and size == path.stat().st_size, "Invalid KORA2 prefix")
    return header, base, digest.hex()


def convert(family, meta, weights, mode):
    path = image_path(family, mode)
    result = kora.export(meta, weights, path, mode)
    print(f"{family:12} {mode:5} {result['bytes']:,} bytes", flush=True)
    return result


def decode_tensor(data, info):
    """Independent NumPy dequantization for the same-storage PyTorch oracle."""
    shape = tuple(info["shape"])
    dtype = info["dtype"]
    require(zlib.crc32(data) == int(info["crc32"], 16), "Tensor CRC32 mismatch")
    if dtype == "FP32":
        arr = np.frombuffer(data, dtype="<f4").copy()
    elif dtype == "BF16":
        arr = (np.frombuffer(data, dtype="<u2").astype("<u4") << 16).view("<f4")
    else:
        n = math.prod(shape)
        cols = shape[-1]
        rows = n//cols
        if dtype == "Q8_0":
            packed = np.frombuffer(data, dtype="i1", count=n).reshape(rows, cols)
            scales = np.frombuffer(data, dtype="<f4", offset=kora.align(n))
            arr = packed.astype(np.float32)*scales[:, None]
        elif dtype == "Q4_0":
            count = rows*((cols+31)//32)
            packed = np.frombuffer(data, dtype="u1", count=count*16).reshape(count, 16)
            scales = np.frombuffer(data, dtype="<f2", offset=kora.align(count*16)).astype(np.float32)
            raw = np.concatenate((packed & 15, packed >> 4), axis=1).astype(np.float32) - 8
            arr = (raw*scales[:, None]).reshape(rows, -1)[:, :cols]
        else:
            raise ValueError(f"Invalid dtype {dtype}")
    return torch.from_numpy(arr.reshape(shape))


@torch.inference_mode()
def load_oracle(model, path, original=None):
    """No production math is replaced. Only the stored weights change."""
    h, base, _ = read_image(path)
    state = model.state_dict()
    expected = {key for key in state if not key.endswith((".ema", ".ema1", ".ema2"))}
    require(expected == set(h["tensors"]), "Unexpected tensor inventory")
    with path.open("rb") as f:
        for name, info in h["tensors"].items():
            require(info["offset"] % 64 == 0, "Unaligned record")
            f.seek(base+info["offset"])
            decoded = decode_tensor(f.read(info["nbytes"]), info)
            if original is not None and info["dtype"] in ("FP32", "BF16"):
                src = original[name]
                ref = src if info["dtype"] == "FP32" else src.bfloat16().float()
                require(torch.equal(decoded, ref), f"Weight conversion mismatch: {name}")
            state[name].copy_(decoded)


class Rust:
    def __init__(self, binary, tmp, threads):
        self.binary, self.tmp, self.threads = binary, tmp, threads

    def ids(self, name, values):
        path = self.tmp / f"{name}.json"
        path.write_text(json.dumps(values), encoding="utf-8")
        return "@" + str(path)

    def cli(self, op, model, *args, error=False):
        result = run(self.binary, op, "--model", model, "--threads", self.threads, *args, expect_error=error)
        if error:
            return result
        data = json.loads(result)
        require(data["engine"]["device"] == "cpu", "Unexpected backend")
        return data

    def parity(self, image, x, y=None, *, mode="prefill", simd="auto", mtp=False, dump=True):
        dest = self.tmp / "rows.f32"
        args = ["--ids", self.ids("x", x), "--mode", mode, "--simd", simd]
        if y is not None:
            args.extend(["--targets", self.ids("y", y)])
        if mtp:
            args.append("--mtp")
        args.extend(["--dump", dest] if dump else ["--summary"])
        data = self.cli("parity", image, *args)
        if not dump:
            return data
        rows = np.fromfile(dest, dtype="<f4").reshape(len(data["rows"]), 2+int(mtp), data["vocab"])
        require(np.isfinite(rows).all() and (rows[:, 1] >= 0).all(), "Invalid model distribution")
        require(np.abs(rows[:, 1].sum(-1, dtype=np.float64)-1.).max() < 5e-6,
                "Mixed distribution lost normalization")
        require(np.array_equal(rows[:, 1].argmax(-1), [r["greedy"] for r in data["rows"]]),
                "Reported greedy IDs disagree with the probability dump")
        if y is not None and mode != "last":
            valid = np.array(y) != data["engine"]["bos"]
            loss = -np.log(rows[np.arange(len(y)), 1, y][valid].astype(np.float64)).mean()
            require(abs(data["mean_nll"]-loss) < 1e-9, "Binary and JSON NLL disagree")
        return rows, data


def diff(a, b):
    return float(np.max(np.abs(a-b)))


def matches(a, b):
    return int(np.sum(np.asarray(a) == np.asarray(b)))


def stats(a, b):
    return dict(max_logit_diff=diff(a[:, 0], b[:, 0]), max_probability_diff=diff(a[:, 1], b[:, 1]),
                greedy_match=matches(a[:, 1].argmax(-1), b[:, 1].argmax(-1)))


def assert_decode(rust, image, x, y, pre, *, mtp=False):
    decoded, _ = rust.parity(image, x, y, mode="decode", mtp=mtp)
    last, _ = rust.parity(image, x, y, mode="last", mtp=mtp)
    error = diff(pre, decoded)
    last_error = diff(pre[-1:], last)
    require(max(error, last_error) < 1e-4, "Cache and prefill disagree")
    return dict(prefill_decode_max_diff=error, last_only_max_diff=last_error)


def isolation(rust, image, bos, *, mtp=False):
    # Different prefix lengths, adjacent BOS and a suffix longer than one prefill tile.
    suffix = [bos, 23, 24, 23, 24, 23, 24, 25, 26, 23, 24, 23, 24, 23, 25, 25, 23, 24, 23, 24, 25]
    samples = ([bos, 19, 20, 19, 20, 19, 20], [4, 17, 81, 3, 5, 6, 8, 41, 12, 14, bos])
    base, _ = rust.parity(image, suffix, mtp=mtp)
    leak = 0.0
    for prefix, mode in zip(samples, ("prefill", "decode"), strict=True):
        actual, _ = rust.parity(image, prefix+suffix, mode=mode, mtp=mtp)
        leak = max(leak, diff(base, actual[-len(suffix):]))
    require(leak == 0., f"Cross-BOS leak: {leak}")
    return leak


@torch.inference_mode()
def pilot_prediction(model, core, ids, cached=False):
    x = torch.tensor([ids], dtype=torch.long, device="cpu")
    cache = model.make_cache() if cached else None
    outputs = []
    for part in x.split(1, dim=1) if cached else [x]:
        h, info = model.features(part, cache=cache)
        logits = model.head(h)
        probabilities = core.full_probs(logits, info["pointer"])
        outputs.append(torch.stack([logits[0], probabilities[0]], 1))
    return torch.cat(outputs).numpy()


@torch.inference_mode()
def greedy(model, core, prompt, steps, *, cached=True):
    cache = model.make_cache() if cached else None
    x = torch.tensor([prompt], dtype=torch.long, device="cpu")
    result = []
    for _ in range(steps):
        h, info = model.features(x, cache=cache)
        probs = core.full_probs(model.head(h), info["pointer"])
        token = probs[:, -1].argmax(-1, keepdim=True)
        result.append(token.item())
        x = token if cached else torch.cat((x, token), 1)
    return result


@torch.inference_mode()
def oracle_loss(model, x, y):
    losses, _, _ = model.nll(torch.tensor([x]), torch.tensor([y]))
    return float(losses.double().mean())


def quality(nll, tokens, byte_count):
    return dict(nll=nll, perplexity=math.exp(nll), bits_per_byte=nll*tokens/(math.log(2)*byte_count))


def pilot_audit(rust, root, source, held, report, *, reuse=None):
    import v11_core
    import v27_arms

    meta, weights = kora.load_checkpoint(source)
    raw = torch.load(source, weights_only=True, map_location="cpu", mmap=True)
    require(set(raw["flags"]) == {"j3", "d1", "d2", "d3", "d4"}, "Unexpected Wave 11 arm")
    model = v27_arms.build_v27_model(ARM, seed=raw["seed"]).eval()
    model.load_state_dict(raw["state_dict"], strict=True)
    require(next(model.parameters()).device.type == "cpu", "Reference moved off CPU")
    require(sum(p.numel() for p in model.parameters()) == meta["counts"]["stored"], "Pilot count mismatch")
    meta["tokenizer_sha256"] = kora.file_sha(held.paths["tokenizer.json"])
    for archive in (
        root / "benchmarks" / "kora_v27_wave10_11" / "wave11_256m_17arms_results.json",
        root / "kora_v27_local" / "run_w11_256m" / "results.json",
    ):
        if archive.is_file():
            require(json.loads(archive.read_text(encoding="utf-8"))["cache_digest"] == held.digest,
                    "Validation generation differs from the training archive")
            break
    x, y, _ = held.pack(16)
    long_x, long_y, nbytes = held.pack(256)
    prompt = x[:16]
    report["pilot"] = dict(arm=raw["arm"], checkpoint=source.name, checkpoint_sha256=kora.file_sha(source),
                           flags=raw["flags"], counts=meta["counts"], validation_sha256=held.digest,
                           domains=DOMAINS, docs=4, greedy_positions=len(x), rollout_length=64,
                           validation_tokens=len(long_y), validation_bytes=nbytes,
                           targets_sha256=hashlib.sha256(np.array(long_y, dtype="<u2").tobytes()).hexdigest(),
                           prompt=prompt, results={})
    results, refs = report["pilot"]["results"], {}
    for mode in ("FP32", *MODES):
        entry = dict(export=reuse[mode]["export"] if reuse else convert("pilot", meta, weights, mode))
        image = image_path("pilot", mode)
        load_oracle(model, image, weights)
        ref = pilot_prediction(model, v11_core, x)
        cached_ref = pilot_prediction(model, v11_core, x, cached=True)
        reference_nll = oracle_loss(model, long_x, long_y)
        refs[mode] = (ref, reference_nll)
        rows, raw_data = rust.parity(image, x, y)
        require(raw_data["expert_rows"] == 2*len(x)*len(meta["topology"]["moe_layers"]),
                "Invalid sparse dispatch count")
        entry["engine"] = raw_data["engine"]
        entry["same_weights"] = stats(rows, ref)
        entry["cached_pytorch"] = stats(rows, cached_ref)
        entry["vs_fp32"] = stats(rows, refs["FP32"][0])
        if mode != "FP32":
            entry["vs_bf16"] = stats(rows, refs["BF16"][0])
        entry.update(assert_decode(rust, image, x, y, rows))
        entry["cross_bos_max_diff"] = isolation(rust, image, 16384)
        if platform.machine().lower() in ("amd64", "x86_64") and raw_data["engine"]["kernel"] != "Scalar":
            avx, _ = rust.parity(image, x, y, simd="avx2")
            entry["avx2"] = stats(avx, ref)
        scalar, _ = rust.parity(image, x[:3], y[:3], simd="scalar")
        entry["scalar_3"] = stats(scalar, ref[:3])
        for method in ("same_weights", "cached_pytorch", "avx2", "scalar_3"):
            if method not in entry:
                continue
            row = entry[method]
            require(row["max_logit_diff"] < (1e-4 if mode == "FP32" else 5e-3)
                    and row["max_probability_diff"] < 1e-4
                    and row["greedy_match"] == (3 if method == "scalar_3" else 64),
                    f"{mode} {method}: {row}")
        generated = rust.cli("generate", image, "--ids", rust.ids("prompt", prompt), "--tokens", 64)["tokens"]
        oracle_ids = greedy(model, v11_core, prompt, 64)
        full_ids = greedy(model, v11_core, prompt, 64, cached=False)
        entry["rollout_greedy_match"] = matches(generated, oracle_ids)
        entry["rollout_full_prefix_match"] = matches(generated, full_ids)
        entry["rollout_pytorch_cached"] = oracle_ids
        entry["rollout_pytorch_full"] = full_ids
        entry["rollout"] = generated
        if generated != oracle_ids:
            first = next(i for i, pair in enumerate(zip(generated, oracle_ids)) if pair[0] != pair[1])
            prefix = prompt+generated[:first]
            p = pilot_prediction(model, v11_core, prefix, cached=True)[-1, 1]
            q = pilot_prediction(model, v11_core, prefix)[-1, 1]
            entry["first_divergence"] = dict(step=first+1, rust=generated[first], torch_cached=oracle_ids[first],
                                             torch_full=full_ids[first], cached_top2_gap=float(np.diff(np.sort(p)[-2:])[0]),
                                             full_top2_gap=float(np.diff(np.sort(q)[-2:])[0]))
        if mode in ("BF16", "FP32"):
            require(generated == oracle_ids == full_ids, f"{mode} autoregressive mismatch")
        if mode == "BF16":
            options = ["--ids", rust.ids("prompt", prompt), "--tokens", 24,
                       "--temperature", 0.7, "--top-p", 0.9, "--seed", 42]
            stochastic = rust.cli("generate", image, *options)["tokens"]
            require(rust.cli("generate", image, *options)["tokens"] == stochastic, "Sampling was not deterministic")
            require(stochastic != generated[:24], "Sampling collapsed to greedy")
            entry["seeded_sampling"] = "pass"
        value = rust.parity(image, long_x, long_y, dump=False)["mean_nll"]
        entry["held_out"] = dict(**quality(value, len(long_y), nbytes),
                                 pytorch_nll=reference_nll,
                                 delta_vs_same_weights=value-reference_nll,
                                 delta_vs_pytorch_fp32=value-refs["FP32"][1])
        if mode != "FP32":
            baseline = refs["BF16"][1]
            entry["held_out"].update(delta_vs_pytorch_bf16=value-baseline,
                                     perplexity_delta_vs_pytorch_bf16=math.exp(value)-math.exp(baseline))
        require(abs(value-reference_nll) < 1e-4, f"{mode} held-out likelihood mismatch")
        results[mode] = entry
        print(f"{mode} parity {entry['same_weights']} rollout {entry['rollout_greedy_match']}/64 "
              f"held-out NLL {value:.8f} reference {reference_nll:.8f}", flush=True)
        record(report)
    for result in results.values():
        loss = result["held_out"]
        baseline = results["BF16"]["held_out"]
        loss.update(delta_vs_rust_bf16=loss["nll"]-baseline["nll"],
                    perplexity_delta_vs_rust_bf16=loss["perplexity"]-baseline["perplexity"])


def corruption_tests(rust, path):
    raw = bytearray(path.read_bytes())
    header, base, _ = read_image(path)
    cases = {}
    def reject(name, data, expected):
        p = rust.tmp / f"bad-{name}.kora2"
        p.write_bytes(data)
        error = rust.cli("parity", p, "--ids", "0", "--summary", error=True)
        require(expected.lower() in error.lower(), f"Unexpected {name} error: {error}")
        cases[name] = "rejected"

    reject("truncated", raw[:-1], "length")
    bad = raw.copy()
    bad[base] ^= 0x80
    reject("hash", bad, "SHA-256")
    bad[32:64] = hashlib.sha256(bad[64:]).digest()
    reject("crc", bad, "CRC32")
    # Even an internally consistent image must reject nonfinite parameters.
    emb = header["tensors"]["emb.weight"]
    bad = raw.copy()
    start = base+emb["offset"]
    bad[start:start+4] = bytes.fromhex("0000c07f")
    original_crc = emb["crc32"]
    checksum = zlib.crc32(bad[start:start+emb["nbytes"]])
    emb["crc32"] = f"{checksum:08x}"
    replacement = kora.json_bytes(header)
    bad[64:64+len(replacement)] = replacement
    bad[32:64] = hashlib.sha256(bad[64:]).digest()
    reject("nonfinite", bad, "invalid weight")
    emb["crc32"] = original_crc
    # Change shape while preserving the number of bytes and both checksums.
    emb["shape"].reverse()
    h = kora.json_bytes(header)
    require(kora.align(64+len(h)) == base, "Bad corruption fixture")
    raw[64:64+len(h)] = h
    raw[32:64] = hashlib.sha256(raw[64:]).digest()
    reject("shape", raw, "shape")
    return cases


@torch.inference_mode()
def production_parity(model, rust, image, *, extra=False):
    """Check the official production CPU path, including its fused copy likelihood."""
    ids = [0, 25, 30, 43, 25, 30, 43, 25, 30, 43, 11, 0,
           9, 10, 11, 13, 9, 10, 9, 10, 11, 12, 15, 12, 11, 10, 9, 10, 11, 12, 13, 19, 20]
    targets = ids[1:]+[17]
    x, y = torch.tensor([ids]), torch.tensor([targets])
    h, info = model.features(x)
    _, losses = model(x, y)
    expected = torch.nn.functional.linear(h, model.emb.weight)[0].numpy()
    mtp = model.mtp is not None
    rows, data = rust.parity(image, ids, targets, mtp=mtp)
    nlls = np.array([row["nll"] or 0. for row in data["rows"]])
    report = dict(tokens=len(ids), max_logit_diff=diff(expected, rows[:, 0]),
                  max_nll_diff=diff(nlls, losses["mix"][0].numpy()),
                  **assert_decode(rust, image, ids, targets, rows, mtp=mtp))
    require(report["max_logit_diff"] < 1e-4 and report["max_nll_diff"] < 1e-4,
            f"Production reference mismatch: {report}")
    if mtp:
        expected = torch.nn.functional.linear(info["draft_hidden"], model.emb.weight)[0].numpy()
        report["draft_max_logit_diff"] = diff(expected, rows[:, 2])
        require(report["draft_max_logit_diff"] < 1e-4, "MTP draft mismatch")
        options = ["--ids", rust.ids("draft", ids), "--tokens", 32]
        verified = rust.cli("generate", image, *options, "--mtp")
        plain = rust.cli("generate", image, *options)
        require(verified["tokens"] == plain["tokens"] and verified["proposals"] == 31,
                "MTP verifier changed the target sequence")
        report.update(proposals=verified["proposals"], accepted=verified["accepted"],
                      verified_greedy_match=matches(verified["tokens"], plain["tokens"]))
    if extra:
        report["cross_bos_max_diff"] = isolation(rust, image, 0, mtp=mtp)
        scalar, _ = rust.parity(image, ids, targets, simd="scalar", mtp=mtp)
        report["scalar_vs_simd"] = diff(scalar, rows)
        require(report["scalar_vs_simd"] < 1e-4, "Scalar/SIMD mismatch")
    return report


def mini_audit(rust):
    from dataclasses import asdict
    from checkpoint_510m import export_model
    from config_510m import mini_510m
    from model_510m import Kora510M

    torch.random.default_generator.manual_seed(9176)
    c = mini_510m(enable_mtp=True)
    model = Kora510M(c).eval()
    with torch.no_grad():
        for name, value in model.named_parameters():
            if name.startswith(("pointer.head_ctrl", "pointer.u_cmp", "pointer.w_sharp", "backout_lam")):
                value.normal_(0, 0.02)
            if ".canon." in name:
                value[1:].normal_(0, 0.02)
        for block in model.layers:
            if block.experts is not None:
                block.experts.bias.normal_(0, 0.02)
    tok_hash = hashlib.sha256(b"miniature production fixture").hexdigest()
    official = export_model(rust.tmp / "mini", model, tok_hash, 17, "raw")
    meta, weights = kora.load_checkpoint(official)
    resume = rust.tmp / "resume.pt"
    torch.save(dict(format="kora-510m-resume-v1", model=model.state_dict(),
                    contract=dict(model=asdict(c), tokenizer_sha256=tok_hash)), resume)
    meta2, weights2 = kora.load_checkpoint(resume)
    require(meta2["topology"] == meta["topology"] and meta["tokenizer_sha256"] == tok_hash
            and all(torch.equal(weights2[k], w) for k, w in weights.items()), "Resume/export mismatch")
    result = {"resume_and_export": "pass"}
    for mode in ("FP32", *MODES):
        image = rust.tmp / f"mini-{mode}.kora2"
        kora.export(meta, weights, image, mode)
        repeat = rust.tmp / "repeat.kora2"
        kora.export(meta, weights, repeat, mode)
        require(kora.file_sha(image) == kora.file_sha(repeat), "Non-deterministic export")
        load_oracle(model, image, weights)
        result[mode] = production_parity(model, rust, image, extra=True)
        result[mode]["deterministic_export"] = True
        if mode == "FP32":
            result["integrity"] = corruption_tests(rust, image)
            for label, sequence in (("overflow", [4]*129), ("invalid_token", [0, 128])):
                stderr = rust.cli("parity", image, "--ids", rust.ids(label, sequence), "--summary", error=True)
                require("panicked" not in stderr, f"Bad input panicked: {label}")
                result[label] = "rejected"
            # A boundary at exact capacity must release the complete document.
            actual, _ = rust.parity(image, [4]*128+[0, 20], mode="last", mtp=True)
            expected, _ = rust.parity(image, [0, 20], mode="last", mtp=True)
            require(np.array_equal(actual, expected), "Boundary at context capacity leaked")
            result["context_reset"] = "pass"
    return result


def synthetic_audit(rust, report):
    from config_510m import Config510M
    from model_510m import Kora510M

    config = Config510M()
    print("Initializing deterministic full-size production tensors", flush=True)
    meta, state = kora.synthetic()
    require(meta["counts"]["stored"] == config.expected_counts()["stored"]
            and meta["counts"]["active"] == config.expected_counts()["active"], "Synthetic count mismatch")
    entry = report["synthetic"] = dict(seed=meta["synthetic_seed"], counts=meta["counts"], results={})
    for mode in MODES:
        entry["results"][mode] = dict(export=convert("synthetic", meta, state, mode))
    # The official writer constructs a complete export.pt. Materialize its
    # parameters directly from the synthetic master tensors to avoid a second
    # 2 GiB allocation. No forward pass is run on the meta skeleton.
    from checkpoint_510m import export_model
    with torch.device("meta"):
        official_model = Kora510M(config)
    result = official_model.load_state_dict(state, strict=False, assign=True)
    require(not result.unexpected_keys and all(key.endswith((".ema", ".ema1", ".ema2"))
            for key in result.missing_keys), "Synthetic state does not match the production model")
    path = export_model(rust.tmp / "full", official_model, None, 0, "synthetic")
    export_meta, restored = kora.load_checkpoint(path)
    require(export_meta["topology"] == meta["topology"] and set(restored) == set(state)
            and all(torch.equal(restored[key], value) for key, value in state.items()),
            "Full production export round trip failed")
    entry["production_checkpoint_roundtrip"] = dict(bytes=path.stat().st_size, tensors=len(restored),
                                                      match="exact")
    del restored, official_model, state
    gc.collect()
    path.unlink()
    model = Kora510M(config).eval()
    require(model.census()["stored"] == meta["counts"]["stored"], "Model census mismatch")
    for mode in MODES:
        image = image_path("synthetic", mode)
        load_oracle(model, image)
        value = production_parity(model, rust, image)
        entry["results"][mode]["same_weights"] = value
        print(f"Production {mode} {value}", flush=True)
        record(report)


def context_audit(rust, held):
    """Compare every FP32 output bit up to both native context limits."""
    rng = random.Random(4829)
    pilot_ids = [16384]+held.docs["wiki"][:1023]
    production_ids = [0]+[rng.randrange(8, 32768) for _ in range(4095)]
    production_ids[-64:] = production_ids[23:87]
    results = {}
    for family, mode, x in (("pilot", "BF16", pilot_ids), ("synthetic", "Q4_0", production_ids)):
        image = image_path(family, mode)

        def score(ids, operation="last", invalid=False):
            return rust.cli("parity", image, "--ids", rust.ids("long", ids),
                            "--mode", operation, "--digest", error=invalid)

        full, step = score(x, "prefill"), score(x, "decode")
        require(len(x) == full["engine"]["context"] == full["positions"] == step["positions"],
                "Unexpected capacity")
        require(step["rows_sha256"] == full["rows_sha256"], "Full-context KV mismatch")
        require(score(x)["rows_sha256"] == full["last_sha256"], "Prompt-only mismatch at capacity")
        require("exceeds context" in score(x+[19], invalid=True), "Context overflow was not rejected")
        tail = [x[0], 19, 21, 23, 19, 21, 23, 19, 21]
        require(score(x+tail)["rows_sha256"] == score(tail)["rows_sha256"], "Leak at context capacity")
        results[family] = dict(image=image.name, positions=len(x), rows_sha256=full["rows_sha256"],
                               bit_exact=True, last_only_exact=True, overflow_rejected=True, reset_at_capacity=True)
        print(f"{family} complete {len(x)}-row context and BOS rewind passed", flush=True)
    return results


def benchmark_inputs(held, family):
    if family == "pilot":
        ids = [16384]+held.docs["en"][:191]
    else:
        ids = [0]+[8+(i*7919+71) % (32768-8) for i in range(1, 192)]
    return ids[:64], ids[64:]


def benchmark(rust, image, prompt, continuation, *, count=False, fixed=False):
    options = ["--ids", rust.ids("prompt", prompt), "--warmup", "16", "--runs", 1 if count else 3]
    if fixed:
        options += ["--continuation", rust.ids("continuation", continuation)]
    else:
        options += ["--tokens", len(continuation)]
    data = rust.cli("bench", image, *options)
    samples = data["samples"]
    require(len(samples) == (1 if count else 3), "Incomplete samples")
    require(len({s["trace"] for s in samples}) == 1, "Nondeterministic runs")
    require(all(s["final_position"] == len(prompt)+len(continuation) for s in samples),
            "Unexpected BOS in benchmark sequence")
    for name in ("prefill_tps", "decode_tps"):
        actual = statistics.median(s[name] for s in samples)
        require(abs(actual-data[name]) < 1e-8 and actual > 0, "Incorrect throughput median")
    if count:
        require(samples[0]["decode_allocations"] == 0, "Heap allocation in decode")
    else:
        for key in ("prefill_ms_per_token", "decode_ms_per_token"):
            data["median_"+key] = {sub: statistics.median(s[key][sub] for s in samples)
                                   for sub in samples[0][key]}
    return data


def benchmarks(rust, counted, held, report):
    # The allocator instrumentation runs in its own executable. Time and RSS
    # are collected from fresh, ordinary release processes for each format.
    bench = report["benchmarks"] = dict(threads=rust.threads, batch=1, runs=3,
                                        prompt=64, decode=128, warmup=16, results={})
    for family in ("pilot", "synthetic"):
        prompt, continuation = benchmark_inputs(held, family)
        items = bench["results"][family] = {}
        for mode in MODES:
            path = image_path(family, mode)
            result = benchmark(counted, path, prompt, continuation, count=True, fixed=True)
            sample = result["samples"][0]
            items[mode] = dict(decode_allocations=sample["decode_allocations"],
                               expert_rows=sample["expert_rows"], fixed_trace=sample["trace"])
    print("All six allocation-checked decode loops passed", flush=True)
    time_benchmarks(rust, held, report)


def time_benchmarks(rust, held, report):
    bench = report["benchmarks"]
    require(bench["threads"] == rust.threads, "Keep the original thread count for a timing-only run")
    for workload in ("greedy", "fixed"):
        for family in ("pilot", "synthetic"):
            prompt, continuation = benchmark_inputs(held, family)
            for mode in MODES:
                path = image_path(family, mode)
                _, _, sha = read_image(path)
                require(sha == report[family]["results"][mode]["export"]["payload_sha256"],
                        "Benchmark image changed after parity")
                item = bench["results"][family][mode]
                data = benchmark(rust, path, prompt, continuation, fixed=workload == "fixed")
                require(data["engine"]["image_bytes"] == path.stat().st_size, "Model length changed")
                if workload == "fixed":
                    require(item["fixed_trace"] == data["samples"][0]["trace"],
                            "Instrumented and release builds disagree")
                item[workload] = data
                print(f"{family:10} {mode:5} {workload:6} prefill {data['prefill_tps']:8.2f} tok/s "
                      f"decode {data['decode_tps']:8.2f} tok/s RSS {data['peak_rss_mib']} MiB", flush=True)
    record(report)


def code_digests():
    paths = [ROOT / "Cargo.toml", ROOT / "Cargo.lock", ROOT / ".cargo" / "config.toml", ROOT / "export_kora_v27.py",
             ROOT / "check_kora_rs_v27.py", *sorted((ROOT / "src").glob("*.rs"))]
    paths.extend(sorted(ROOT.glob("phase2_*.py")))
    paths.extend((ROOT/"bench_idle_windows.py", ROOT/"check_cpu_load.py"))
    return {p.relative_to(ROOT).as_posix(): kora.file_sha(p) for p in paths}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-root", type=Path, default=ROOT.parent)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--validation", type=Path)
    parser.add_argument("--threads", type=int, default=min(6, os.cpu_count() or 1))
    parser.add_argument("--phase2", action="store_true", help="Run the full Turbo, Stage 2 and HTTP/SSE audit")
    parser.add_argument("--resume-phase2", action="store_true", help="Resume a saved Phase 2 audit")
    parser.add_argument("--checks-only", action="store_true", help="Pause Phase 2 after correctness checks")
    parser.add_argument("--keep-large", action="store_true", help="Keep the five large regenerable images")
    parser.add_argument("--cleanup-phase2", action="store_true", help="Trim verified images after a completed Phase 2 audit")
    parser.add_argument("--timing-only", action="store_true",
                        help="Replace the 3-run timings after validating a completed audit")
    args = parser.parse_args()
    require(1 <= args.threads <= 64, "Invalid thread count")
    require(torch.version.cuda is None and torch.version.hip is None, "Install the CPU-only PyTorch wheel")
    torch.set_num_interop_threads(1)
    root = args.reference_root.resolve()
    sys.path[:0] = [
        str(root / name)
        for name in ("kora_510m_prod", "kora_v25", "kora_v27", "kora_v25_dream", "kora_v26_local", "kora_v27_local")
        if (root / name).is_dir()
    ]
    ARTIFACTS.mkdir(exist_ok=True)
    held = HeldOut(args.validation or validation(root))
    if args.phase2 or args.resume_phase2 or args.cleanup_phase2:
        if args.timing_only:
            parser.error("--timing-only belongs to the original single-stream audit")
        import phase2_audit
        phase2_audit.execute(sys.modules[__name__], args, root, held)
        return
    if args.checks_only or args.keep_large:
        parser.error("--checks-only and --keep-large require --phase2")
    with tempfile.TemporaryDirectory(dir=WORK, prefix="audit-") as workdir:
        tmp = Path(workdir)
        if args.timing_only:
            report = json.loads(AUDIT.read_text(encoding="utf-8"))
            binary = ROOT / "target" / "release" / EXE
            require(report["stage"] == "complete" and report["code_sha256"] == code_digests()
                    and report["build"]["sha256"] == kora.file_sha(binary)
                    and report["pilot"]["validation_sha256"] == held.digest,
                    "Re-run the full audit after changing the implementation or test inputs")
            time_benchmarks(Rust(binary, tmp, args.threads), held, report)
        else:
            binary, counted, checked = build(tmp)
            rust = Rust(binary, tmp, args.threads)
            report = dict(stage="parity", build=checked, code_sha256=code_digests(),
                          environment=dict(cpu=cpu_name(), logical_cpus=os.cpu_count(), os=platform.system(),
                                           python=platform.python_version(), numpy=np.__version__, torch=str(torch.__version__),
                                           torch_threads=torch.get_num_threads(), torch_interop_threads=torch.get_num_interop_threads(),
                                           torch_cuda=torch.version.cuda, torch_hip=torch.version.hip, device="cpu",
                                           gpu_work_submitted=False, omp_num_threads=os.environ["OMP_NUM_THREADS"]))
            report["mini"] = mini_audit(rust)
            pilot_audit(rust, root, args.checkpoint or checkpoint(root), held, report)
            gc.collect()
            synthetic_audit(rust, report)
            gc.collect()
            report["stage"] = "full_context"
            record(report)
            report["full_context"] = context_audit(rust, held)
            report["stage"] = "benchmarks"
            record(report)
            benchmarks(rust, Rust(counted, tmp, args.threads), held, report)
            report["stage"] = "complete"
            record(report)
    print(f"Finished {AUDIT.name}", flush=True)


if __name__ == "__main__":
    main()
