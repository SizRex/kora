"""Offline Stage-0 qualification. All temporary artifacts live below this directory."""

from __future__ import annotations

import contextlib
import copy
import ctypes
import io
import json
import math
import os
import sys
import tempfile
import warnings
from dataclasses import asdict, replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ.update({k: "" for k in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES")})
os.environ.update(OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2",
                  NUMEXPR_NUM_THREADS="2", RAYON_NUM_THREADS="2", PYTHONDONTWRITEBYTECODE="1",
                  TMP=str(HERE), TEMP=str(HERE), TMPDIR=str(HERE))
sys.dont_write_bytecode = True

from posttrain_common import (BOS, END, IGNORE, SPECIAL, Config510M, IncompatibleRun, Kora510M,
                              Policy, Update, atomic_json, config_from, export_policy, load_policy,
                              mini_510m, read_snapshot, resolve_runtime, seed_all, sha256_file,
                              weights_digest)
import torch
import torch.nn.functional as F

torch.set_num_threads(2)

import stage2_koraflash_mtp as mtp
import stage3_sft as sft
import stage4_rlvr_drgrpo as rl
from checkpoint_510m import Checkpoints, export_model
from dataset_manifest import (Codec, conversation, decontam_check, read_holdout, training_data,
                              validate_license)
from eval_510m import next_probabilities
from koraflash import KoraFlash
from optim_510m import Optim510M, Schedule
from policy_math import PointerRows, acceptance, route_trace, target_rows, trace_tensor
from rollout import KVCache, generate, resolve
from verifier_sandbox import verify_math, verify_python


def require(condition, reason):
    if not condition:
        raise AssertionError(reason)


def must_reject(action, expected=ValueError):
    try:
        action()
    except expected:
        return True
    raise AssertionError("Invalid input accepted")


def maxdiff(a, b):
    require(a.shape == b.shape, "Shape mismatch")
    return float((a.detach() - b.detach()).abs().max())


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8")


def owned(**fields):
    return dict(source="owned-MIT", license="MIT", split="train", **fields)


def fixtures(root):
    root.mkdir(exist_ok=True, parents=True)
    heldout = root / "heldout"
    heldout.mkdir()
    tokenizer = root / "mini.json"
    atomic_json(tokenizer, dict(format="mini-ascii-v1", special=list(SPECIAL),
                                extra=["def f():\n    return 1", "def f():\n    return 2"]))
    codec = Codec(tokenizer, mini_510m(), mini=True)
    datasets = {
        "humaneval": [dict(task_id="HumanEval/0", prompt="Define h returning six.",
                           entry_point="h", test="def check(candidate):\n    assert candidate() == 6",
                           canonical_solution="def h(): return 6")],
        "mbpp": [dict(task_id=11, text="Write a function n that returns negative five.",
                      code="def n(): return -5", test_list=["assert n() == -5"])],
        "gsm8k": [dict(question="Seven red stones meet five blue stones. How many?", answer="#### 12"),
                  dict(question="Subtract six from nine.", answer="#### 3")],
        "arc_easy": [dict(question="Which world is closest to the Sun?")],
        "arc_challenge": [dict(question="How does an alpine glacier move?")],
        "natural": [dict(text="The shore lay under clear blue skies.", license="MIT"),
                    dict(text="A small bird flew over the orchard twice.", license="MIT")],
    }
    for name, rows in datasets.items():
        write_rows(heldout / f"{name}.jsonl", rows)
    write_rows(root / "stage2.jsonl", [
        owned(prompt="What is a pattern?", response="red blue red blue red blue", sampler="sampled"),
        owned(text="The gentle rain fell on the roof. Rain fell on the roof again.")])
    write_rows(root / "validation.jsonl", [
        dict(owned(text="Amber silver amber silver amber silver."), split="validation")])
    write_rows(root / "stage3.jsonl", [
        owned(messages=[dict(role="system", content="Be brief."), dict(role="user", content="Add one to one."),
                        dict(role="assistant", content="Two."), dict(role="user", content="And one more?"),
                        dict(role="assistant", content="Three.")]),
        owned(messages=[dict(role="user", content="Echo tea tea tea."),
                        dict(role="assistant", content="tea tea tea.")]),
        owned(prompt="Say good morning to a student visiting our classroom.", response="Good morning!")])
    write_rows(root / "stage4.jsonl", [
        owned(kind="math", prompt="What is one plus zero?", answer="1",
              allowed_ids=[codec.lookup["1"], codec.lookup["2"]]),
        owned(kind="python", prompt="Write f returning two.", entry_point="f", tests=["assert f() == 2"],
              solution="def f():\n    return 2", allowed_ids=[105, 106])])
    seed_all(4829)
    model = Kora510M(mini_510m()).eval()
    with torch.no_grad():
        # Nonzero historical taps and witness controls make leakage tests sensitive.
        for block in model.layers:
            for conv in block.canon:
                conv.weight[1:].normal_(0, .09)
        model.pointer.head_ctrl.weight.normal_(0, .012)
        model.pointer.u_cmp.normal_(0, .1)
        model.pointer.w_sharp.normal_(0, .1)
        model.backout_lam.normal_(0, .08)
    export_model(root / "base", model, codec.sha256, 0, "mini")
    return codec


def options(root, stage, *, out=None, init=None, steps=2, extra=()):
    parents = {"stage2": "base", "stage3": "stage2", "stage4": "stage3"}
    parsers = {"stage2": mtp.parser, "stage3": sft.parser, "stage4": rl.parser}
    args = ["--init", str(root / (init or parents[stage])), "--out", str(root / (out or stage)),
            "--tokenizer", str(root / "mini.json"), "--train", str(root / f"{stage}.jsonl"),
            "--holdout", str(root / "heldout"), "--mini-fixtures", "--steps", str(steps),
            "--save-every", "1", "--device", "cpu"]
    args += {"stage2": ["--validation", str(root / "validation.jsonl"), "--max-anchors", "9"],
             "stage3": ["--neftune", ".6"],
             "stage4": ["--prompts", "2", "--group-size", "8", "--microbatch", "4",
                        "--max-tokens", "1", "--max-cycles", "6"]}[stage]
    return parsers[stage]().parse_args([*args, *extra])


def tree_equal(a, b):
    if torch.is_tensor(a):
        return torch.is_tensor(b) and a.dtype == b.dtype and torch.equal(a, b)
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(tree_equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(tree_equal(x, y) for x, y in zip(a, b))
    return a == b


def check_resume(root, stage, trainer):
    import shutil
    original = sorted((root / stage / "checkpoints").glob("*.pt"))
    require(len(original) == 2, "Two complete snapshot generations required")
    target = root / (stage + "-recovery") / "checkpoints"
    target.mkdir(parents=True)
    shutil.copyfile(original[0], target / original[0].name)
    (target / original[1].name).write_bytes(b"interrupted write")
    args = options(root, stage, out=target.parent.name, extra=["--resume", "required"])
    with warnings.catch_warnings(record=True) as caught, contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("always")
        recovered = trainer.train(args)
    require(any("Rejected" in str(w.message) for w in caught), "Corrupt checkpoint not detected")
    expected = read_snapshot(original[-1])
    good = [path for path in target.glob("*.pt") if sha256_file(path) == path.stem.rsplit("-", 1)[-1]]
    actual = read_snapshot(max(good))
    for key in ("model", "koraflash", "optimizer", "rng", "history", "cycle", "cursor", "contract"):
        require(tree_equal(actual[key], expected[key]), f"Non-exact {stage} recovery field {key}")
    require(recovered["complete"] and recovered["step"] == 2, "Wrong restored step")
    args.lr *= .85
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        must_reject(lambda: trainer.train(args), IncompatibleRun)
    return dict(bit_exact=True, corrupt_latest_recovered=True, changed_schedule_rejected=True,
                optimizer_rng_cursor_equal=True)


def check_production(root, codec):
    seed_all(321)
    prod = Config510M()
    counts = prod.expected_counts()
    require((counts["stored"], counts["active"]) == (510419501, 160064045), "Flagship shape mismatch")
    draft = KoraFlash(prod)
    require(draft.metadata()["parameters"] == 6892188, "Unexpected KoraFlash census")
    require(tuple(prod.anchors) == (0, 3, 6, 9, 12), "Unexpected flagship anchor layout")
    del draft
    class Stream:
        token_count = 0

        def state_dict(self):
            return dict(token_count=self.token_count)

    model = Kora510M(mini_510m(enable_mtp=True)).eval()
    opt = Optim510M(model, Schedule(steps=1, batch_tokens=8))
    store = Checkpoints(root / "raw")
    raw = store.save(model, opt, Stream(), dict(model=asdict(model.c), tokenizer_sha256=codec.sha256))
    policy = load_policy(raw, tokenizer_sha256=codec.sha256)
    require(tree_equal(model.state_dict(), policy.model.state_dict()), "Raw checkpoint load")
    before = weights_digest(model.export_weights())
    mtp.configure(policy, True)
    ids = torch.tensor([[0, 11, 12, 14, 11, 12, 14]])
    loss, _ = mtp.stage2_loss(policy, ids[:, :-1], ids[:, 1:])
    loss.backward()
    optimizer = Update(policy, 1, 1e-5, .01, draft_lr=.0003)
    optimizer.commit(loss.detach())
    export = export_policy(root / "native", policy, step=1)
    reloaded = load_policy(export)
    require(reloaded.model.mtp is not None and reloaded.flash is not None
            and before == weights_digest(reloaded.model.export_weights()), "Native head was overwritten")
    must_reject(lambda: load_policy(export, tokenizer_sha256="b" * 64), IncompatibleRun)
    # P0-1 runtime precision/kernel defaults and toggles.
    cuda_ns = mtp.parser().parse_args([
        "--init", str(root / "base"), "--out", str(root / "tmp_cuda"),
        "--tokenizer", str(root / "mini.json"), "--train", str(root / "stage2.jsonl"),
        "--holdout", str(root / "heldout"), "--validation", str(root / "validation.jsonl"),
        "--device", "cuda"])
    require(resolve_runtime(cuda_ns) == ("bf16", True, True), "CUDA defaults must enable BF16, Triton, checkpointing")
    s4_cuda_ns = rl.parser().parse_args([
        "--init", str(root / "stage3"), "--out", str(root / "tmp_s4_cuda"),
        "--tokenizer", str(root / "mini.json"), "--train", str(root / "stage4.jsonl"),
        "--holdout", str(root / "heldout"), "--device", "cuda"])
    require(resolve_runtime(s4_cuda_ns) == ("fp32", True, True), "Stage 4 CUDA auto default must use exact FP32 replay")
    cpu_ns = options(root, "stage2")
    require(resolve_runtime(cpu_ns) == ("fp32", False, False), "CPU defaults must stay deterministic FP32")
    bad_cpu = options(root, "stage2", extra=["--precision", "bf16"])
    must_reject(lambda: resolve_runtime(bad_cpu))
    cfg_on = config_from(asdict(mini_510m()), blackwell_triton=True, checkpoint_blocks=True)
    require(cfg_on.blackwell_triton and cfg_on.checkpoint_blocks, "config_from dropped kernel toggles")
    return dict(flagship_stored=counts["stored"], flagship_active=counts["active"],
                flagship_taps=list(prod.anchors), flagship_draft_parameters=6892188,
                raw_checkpoint=True, native_mtp_preserved=True, tokenizer_mismatch_rejected=True,
                cuda_bf16_triton_defaults=True)


def check_tokenizer(root):
    """Build a real ByteLevel BPE fixture against production's tokenizer checks."""
    from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    mapping = {s: i for i, s in enumerate([*SPECIAL, *alphabet])}
    tok = Tokenizer(models.BPE(mapping, merges=[]))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.add_special_tokens([AddedToken(s, special=True) for s in SPECIAL])
    path = root / "bytelevel.json"
    tok.save(str(path))
    codec = Codec(path, replace(mini_510m(), vocab=len(mapping)))
    sample = "structured chat\n" + chr(0x3c0) + " = 3.14"
    require(codec.decode(codec.encode(sample)) == sample, "ByteLevel UTF-8 round trip")
    for marker in SPECIAL[:6]:
        must_reject(lambda: codec.encode("content" + marker))
    return dict(real_bytelevel_fixture=True, special_ids=list(range(8)), control_injection_blocked=True)


def check_mtp(root, codec):
    seed_all(821)
    base = load_policy(root / "base")
    chat_x, chat_y = mtp.window(codec, dict(prompt="Sample?", response="abc"), 128, "cpu")
    chat_anchors = mtp.eligible(chat_x, chat_y)
    require(chat_x[chat_anchors].tolist() == codec.encode("ab") and bool((chat_y[chat_anchors] > END).all()),
            "A chat boundary or role became a proposal anchor")
    # P0-2: Stage 2 accepts formatted SFT messages and rejects prompt-only RLVR rows.
    msg_x, msg_y = mtp.window(codec, dict(messages=[dict(role="user", content="Sample?"),
                                                    dict(role="assistant", content="abc")]), 128, "cpu")
    require(torch.equal(msg_x, chat_x) and torch.equal(msg_y, chat_y),
            "Stage 2 messages formatting disagreed with prompt+response")
    must_reject(lambda: mtp.window(codec, dict(kind="python", text="Write f.", tests=["assert f() == 1"]),
                                   128, "cpu"))
    x = torch.tensor([[0, 21, 22, 23, 21, 22, 23, 24, 21, 22, 23]])
    y = torch.tensor([[21, 22, 23, 21, 22, 23, 24, 21, 22, 23, 19]])
    weight_hash = weights_digest(base.model.export_weights())
    require(base.model.mtp is None and base.flash is None, "Fixture is not a bare target")
    with torch.no_grad():
        old = target_rows(base.model, x)
        logits = F.linear(old.h, base.model.emb.weight)
        law = old.logp(torch.arange(x.size(1)))
    mtp.configure(base, True)
    loss, parts = mtp.stage2_loss(base, x, y, lambda_mtp=.42, beta_kl=.04, distill=.25)
    require(abs(float(loss.detach()) - (parts["base_nll"] + .42 * parts["mtp_loss"])) < 1e-6,
            "MTP loss mismatch")
    loss.backward()
    gradients = [p.grad for p in base.flash.parameters() if p.requires_grad]
    require(all(g is not None and bool(g.isfinite().all()) for g in gradients), "Invalid draft gradients")
    grad_norm = float(torch.stack([t.norm() for t in gradients]).norm())
    require(grad_norm > 0 and all(p.grad is None for p in base.model.parameters()), "Bad freeze boundary")
    with contextlib.redirect_stdout(io.StringIO()):
        result = mtp.train(options(root, "stage2"))
    trained = load_policy(root / "stage2")
    saved = read_snapshot(max((root / "stage2" / "checkpoints").glob("*.pt")))
    require(trained.metadata()["has_mtp"] and tree_equal(saved["koraflash"], trained.flash.state_dict()),
            "KORA2 draft export mismatch")
    require(weight_hash == weights_digest(trained.model.export_weights()), "Frozen target changed")
    with torch.no_grad():
        rows = target_rows(trained.model, x)
        diff = maxdiff(logits, F.linear(rows.h, trained.model.emb.weight))
        law_diff = maxdiff(law, rows.logp(torch.arange(x.size(1))))
        require(diff == law_diff == 0., "Frozen k=0 is not bit-exact")
        _, info = trained.model.features(x, taps=True)
        r, col = mtp.eligible(x, y, info).nonzero(as_tuple=True)
        draft = trained.flash(trained.model.emb.weight, x, info, r, col)
        perturbed = x.clone()
        perturbed[:, 6:] = 45
        _, later = trained.model.features(perturbed, taps=True)
        same = trained.flash(trained.model.emb.weight, perturbed, later, r, col)
        future = maxdiff(draft[:5], same[:5])
        require(future == 0., "Clean future leaked into the drafter")
        n, matches, overlap = mtp.acceptance_totals(trained, x, y, chunk=3)
        p = law[0, col].double().exp()
        q = draft.double().softmax(-1)
        oracle = 1 - .5 * (p - q).abs().sum(-1)
        error = abs(overlap / n - float(oracle.mean()))
        require(matches == int((p.argmax(-1) == q.argmax(-1)).sum()) and error < 1e-6,
                "Acceptance oracle mismatch")
        lp = torch.tensor([[.8, .2], [.4, .6]], dtype=torch.float64).log()
        lq = torch.tensor([[.5, .5], [.1, .9]], dtype=torch.float64).log()
        g, a = acceptance(lp, lq)
        require(g.tolist() == [1., 1.] and maxdiff(a, torch.full_like(a, .7)) < 1e-12,
                "Analytic acceptance failed")
        cache = KVCache(trained, 1, x.size(1), speculative=True)
        cache.append(x[:, :5], last_only=True)
        cached = cache.propose(x[:, 5])
        proposal_diff = maxdiff(cached, draft[4:5].log_softmax(-1))
        require(proposal_diff < 1e-5, "Cached proposal mismatch")
    joint = load_policy(root / "base")
    ref = mtp.configure(joint, False)
    update = Update(joint, 2, 1e-5, .01, draft_lr=.0003)
    start, terms = mtp.stage2_loss(joint, x, y, reference=ref)
    start.backward()
    update.commit(start.detach())
    update.zero()
    value, terms = mtp.stage2_loss(joint, x, y, reference=ref, beta_kl=.3, lambda_mtp=.25)
    expected = terms["base_nll"] + .25 * terms["mtp_loss"] + .3 * terms["kl_div"]
    require(terms["kl_div"] > 0 and abs(float(value.detach()) - expected) < 1e-6, "Wrong joint KL")
    value.backward()
    require(all(p.grad is None for p in ref.parameters()), "Reference received gradients")
    update.commit(value.detach())
    return dict(freeze_base_logits_max_diff=diff, freeze_base_mixture_max_diff=law_diff,
                target_weights_unchanged=True, has_mtp=True, grad_norm=grad_norm, future_tap_leak=future,
                generated_anchors_only=True,
                cached_proposal_max_diff=proposal_diff, acceptance_oracle_error=error,
                heldout=result["validation"], joint_kl=terms["kl_div"], save_reload_bit_exact=True,
                resume=check_resume(root, "stage2", mtp))


@torch.no_grad()
def isolated(model, pack, boundary, *, last=None):
    """Change all preceding content, leaving the boundary and later conversation intact."""
    model.eval()
    before = pack.x.clone()
    after = before.clone()
    after[:, 1:boundary] = torch.where(before[:, 1:boundary].ne(BOS), 23, BOS)
    a, b = target_rows(model, before), target_rows(model, after)
    cols = torch.arange(boundary, last or before.size(1))
    hdiff = maxdiff(a.h[:, cols], b.h[:, cols])
    pdiff = maxdiff(a.logp(cols), b.logp(cols))
    require(hdiff == pdiff == 0., "Cross-document dependency in hidden states or target law")
    return pdiff


def check_sft(root, codec):
    seed_all(1337)
    policy = load_policy(root / "stage2")
    model = policy.model
    args = options(root, "stage3")
    sets, _ = training_data(args)
    rows = sets["train"]
    packs = list(sft.pack_conversations(codec, rows, model.c.context))
    pack = sft.stack_packs([packs[0]])
    first, mask = conversation(codec, rows[0]["messages"])
    boundary = len(first) - 1
    require(pack.x[0, boundary] == BOS and pack.x[0, boundary + 1] == 3, "Missing packed BOS")
    require(pack.mask[0, :boundary].tolist() == mask[1:], "Label mask shifted incorrectly")
    require(codec.decode(pack.labels[pack.mask].tolist()) ==
            "Two.<|end|>Three.<|end|>tea tea tea.<|end|>", "Non-assistant labels supervised")
    sft.configure(policy)
    loss, terms = sft.assistant_loss(model, pack)
    require(float(terms["mix_nll"][~pack.mask].abs().max()) == 0., "Unmasked user loss")
    loss.backward()
    grads = {k: p.grad.clone() for k, p in model.named_parameters() if p.grad is not None}
    require(grads and all(bool(g.isfinite().all()) for g in grads.values()), "Nonfinite SFT gradients")
    model.zero_grad(set_to_none=True)
    perturbed = replace(pack, labels=torch.where(pack.mask, pack.labels, (pack.labels + 31) % model.c.vocab))
    altered, _ = sft.assistant_loss(model, perturbed)
    altered.backward()
    loss_diff = abs(float(loss.detach() - altered.detach()))
    grad_diff = max(maxdiff(p.grad, grads[k]) for k, p in model.named_parameters() if p.grad is not None)
    require(loss_diff == grad_diff == 0., "Ignored labels changed gradients")
    with torch.no_grad():
        model.eval()
        h, info = model.features(pack.x)
        cols = pack.mask[0].nonzero().flatten()
        y = pack.labels[0, cols, None]
        base = F.linear(h[:, cols], model.emb.weight).log_softmax(-1)[0].gather(1, y)
        target = PointerRows(model, pack.x, h, info).logp(cols)[0].gather(1, y)
        error = abs(float(loss) - float((-target - .12 * base).mean()))
        require(error < 1e-5, "Independent assistant-only NLL mismatch")
    leak = isolated(model, pack, boundary)
    large = Kora510M(replace(mini_510m(), context=4096)).eval()
    large.load_state_dict(model.state_dict())
    long_rows = [owned(prompt="a" * 2033, response="b" * 1980),
                 owned(prompt="How are you?", response="Fine, thanks.")]
    big = sft.stack_packs(list(sft.pack_conversations(codec, long_rows, 4096)))
    split = int((big.x[0] == BOS).nonzero()[1])
    require(big.x.shape == (1, 4096) and split > 4000, "4K fixture is not packed")
    long_leak = isolated(large, big, split, last=split + 16)
    must_reject(lambda: conversation(codec, [{"role": "user", "content": "<|bos|>"}]))
    must_reject(lambda: list(sft.pack_conversations(codec, rows, 5)))
    must_reject(lambda: sft.load_guard(torch.tensor([[200., 0., 0., 0.]]), 2.), FloatingPointError)
    with contextlib.redirect_stdout(io.StringIO()):
        result = sft.train(args)
        sft.train(options(root, "stage3", out="frozen-router", steps=1, extra=["--freeze-router-bias"]))
    frozen = load_policy(root / "frozen-router")
    trained = load_policy(root / "stage3")
    bias = [k for k in model.state_dict() if k.endswith((".experts.bias", ".b1", ".b2"))]
    require(bias and all(torch.equal(model.state_dict()[k], frozen.model.state_dict()[k]) for k in bias),
            "Router freeze did not hold")
    require(any(not torch.equal(model.state_dict()[k], trained.model.state_dict()[k]) for k in bias),
            "Successful global update did not commit usage")
    require(tree_equal(policy.flash.state_dict(), trained.flash.state_dict()), "SFT updated draft weights")
    # P1-7: SFT mutates base weights under frozen KoraFlash -> must preserve target_sha256 & mark stale.
    stage2_meta = json.loads((root / "stage2" / "export.json").read_text(encoding="utf-8"))
    sft_meta = json.loads((root / "stage3" / "export.json").read_text(encoding="utf-8"))
    require(not stage2_meta["koraflash"]["stale_vs_target"], "Fresh Stage 2 KoraFlash marked stale")
    require(sft_meta["koraflash"]["target_sha256"] == stage2_meta["koraflash"]["target_sha256"],
            "SFT silently re-stamped KoraFlash target_sha256")
    require(sft_meta["koraflash"]["current_base_sha256"] != sft_meta["koraflash"]["target_sha256"]
            and sft_meta["koraflash"]["stale_vs_target"] is True
            and trained.flash_stale is True,
            "SFT failed to flag stale_vs_target after mutating base weights")
    # Tampering stale_vs_target to False when base != target must be rejected.
    tampered = root / "tampered_stale"
    tampered.mkdir()
    bad_pt = torch.load(root / "stage3" / "export.pt", map_location="cpu", weights_only=True)
    bad_pt["meta"]["koraflash"]["stale_vs_target"] = False
    torch.save(bad_pt, tampered / "export.pt")
    atomic_json(tampered / "export.json", dict(bad_pt["meta"], sha256=sha256_file(tampered / "export.pt")))
    must_reject(lambda: load_policy(tampered / "export.pt"))
    return dict(packed_conversations=2, assistant_targets=int(pack.mask.sum()), masked_user_loss_diff=loss_diff,
                masked_user_grad_max_diff=grad_diff, masked_label_positions=int((~pack.mask).sum()),
                assistant_oracle_error=error, cross_conversation_max_diff=leak,
                context_4096_max_diff=long_leak, router_freeze=True, load_guard=True,
                koraflash_stale_flagged=True,
                optimizer_steps=result["step"], resume=check_resume(root, "stage3", sft))


def check_rl_math():
    rewards = torch.tensor([[0., 1., 1., 0.], [1., 1., 1., 1.], [0., 0., 0., 0.]])
    adv, live = rl.advantages(rewards)
    require(live.tolist() == [True, False, False] and adv[0].tolist() == [-.5, .5, .5, -.5]
            and not bool(adv[1:].any()), "Wrong centered advantage or group filter")
    normalized, _ = rl.advantages(rewards, norm_std=True)
    require(normalized[0].tolist() == [-1., 1., 1., -1.], "Wrong GRPO population std")
    ratios = torch.tensor([[1.5, .65], [1.5, .65]], dtype=torch.float64)
    clipped, flags = rl.clipped_objective(ratios.log(), torch.zeros_like(ratios),
                                           torch.tensor([1., -1.]), torch.ones_like(ratios, dtype=torch.bool))
    expected = torch.tensor([[-1.28, -.65], [1.5, .80]], dtype=torch.float64)
    require(maxdiff(clipped, expected) < 1e-12 and bool(flags.all()), "Wrong asymmetric clip")
    logp = torch.zeros(2, 4, requires_grad=True)
    mask = torch.tensor([[True, False, False, False], [True, True, True, True]])
    obj, _ = rl.clipped_objective(logp, torch.zeros_like(logp), torch.tensor([.5, .5]), mask)
    rl.objective_sum(obj, mask, max_tokens=4, samples=2).backward()
    require(bool((logp.grad[mask] == -.0625).all()) and not bool(logp.grad[~mask].any()),
            "Dr.GRPO length bias or padding leak")
    require(abs(float(rl.objective_sum(obj.detach(), mask, max_tokens=4, samples=2, classic=True)) + .5)
            < 1e-7, "Classic GRPO length normalization")
    return dict(centered_advantages=adv[0].tolist(), norm_std=normalized[0].tolist(),
                clip_low=.20, clip_high=.28, clip_oracle_max_diff=maxdiff(clipped, expected),
                per_token_gradient_short=float(logp.grad[0, 0]), per_token_gradient_long=float(logp.grad[1, 0]),
                uniform_groups_removed=int((~live).sum()))


@torch.no_grad()
def check_decode(root):
    seed_all(8102)
    policy = load_policy(root / "stage3")
    model = policy.model.eval()
    ids = torch.tensor([[0, 15, 16, 15, 16, 17, 15, 16, 15, 16, 17, 15],
                        [0, 21, 21, 23, 21, 21, 0, 24, 21, 21, 24, 21]])
    with route_trace(model) as trace:
        rows = target_rows(model, ids)
    target = rows.logp(torch.arange(ids.size(1)))
    oracle = torch.stack([next_probabilities(model, ids[:, :i + 1]) for i in range(ids.size(1))], 1)
    oracle_error = maxdiff(target.exp(), oracle)
    require(oracle_error < 1e-6, "Different from production next_probabilities")
    cache = KVCache(policy, 2, ids.size(1), speculative=True)
    actual = torch.cat([cache.append(ids[:, :5]), cache.append(ids[:, 5:8]),
                        cache.append(ids[:, 8:9]), cache.append(ids[:, 9:])], 1)
    full_diff = maxdiff(actual, target)
    require(full_diff < 1e-4 and torch.equal(cache.routes, trace_tensor(trace, ids)),
            "KV-cache target law or expert mismatch")
    y = torch.cat((ids[:, 1:], ids[:, 3:4]), 1).masked_fill(
        torch.cat((ids[:, 1:], ids[:, 3:4]), 1).eq(BOS), IGNORE)
    _, info = model(ids, y)
    nll = -target.gather(-1, y.clamp_min(0)[..., None]).squeeze(-1).masked_fill(y < 0, 0.)
    fused_error = maxdiff(info["mix"], nll)
    require(fused_error < 1e-5, "Fused NLL differs from full-law scoring")
    greedy = generate(policy, ids, 12, greedy=True)
    spec = generate(policy, ids, 12, greedy=True, speculative=True)
    require(torch.equal(greedy.ids, spec.ids), "Greedy k=1 changed a verified token")
    p = torch.tensor([[0., 1.], [1., 0.]])
    q = torch.tensor([[1., 0.], [1., 0.]])
    corrected, keep = resolve(p.log(), q.log(), torch.zeros(2, dtype=torch.long), False)
    require(corrected.tolist() == [1, 0] and keep.tolist() == [False, True], "Rejection correction")
    old_error = 0.
    proposed = accepted = observed = 0
    for use_flash in (False, True):
        for temperature in (.73, 1.):
            r = generate(policy, ids, 17, temperature=temperature, speculative=use_flash)
            scores, _, routes = rl.teacher_scores(model, r, slice(None), temperature=temperature, chunk=5)
            old_error = max(old_error, rl.parity(scores, routes, r, slice(None)))
            corrupted = routes.clone()
            corrupted[0, 0, 0, 0] += 1
            must_reject(lambda: rl.parity(scores, corrupted, r, slice(None)), RuntimeError)
            proposed += r.drafted
            accepted += r.accepted
            observed += int(r.mask.sum())
    require(proposed and old_error < 1e-4, "No verified speculative prefix")
    # Cross the 256-row draft history boundary and roll a rejected last row back.
    cfg = replace(mini_510m(), context=320)
    long = Policy(Kora510M(cfg).eval(), None, "mini")
    long.model.load_state_dict(model.state_dict())
    long.attach().load_state_dict(policy.flash.state_dict())
    sequence = torch.randint(8, 24, (2, 274))
    sequence[:, 0] = BOS
    sequence[1, 257] = BOS
    history = KVCache(long, 2, 280, speculative=True)
    history.append(sequence[:, :271], last_only=True)
    history.append(torch.stack((sequence[:, 271], torch.full((2,), 111)), 1))
    corrected = history.replace_last(sequence[:, 272])
    reference = target_rows(long.model, sequence[:, :273]).logp(torch.tensor([272]))[:, 0]
    rollback = maxdiff(corrected, reference)
    _, info = long.model.features(sequence, taps=True)
    draft = long.flash(long.model.emb.weight, sequence, info, torch.arange(2), torch.tensor([273, 273]))
    ring_error = maxdiff(history.propose(sequence[:, 273]), draft.log_softmax(-1))
    require(rollback < 1e-4 and ring_error < 1e-4, "Stale rejected KV or projected history")
    return dict(max_diff=old_error, fp32_limit=.0001, valid_generated_tokens=observed,
                kv_all_vocab_max_diff=full_diff, production_next_probability_error=oracle_error,
                production_fused_nll_error=fused_error, ordered_top2_mismatches=0, prefill_route_mismatch_rejected=True,
                greedy_spec_equals_serial=True, stochastic_drafted=proposed, stochastic_accepted=accepted,
                rejection_correction=True, rollback_max_diff=rollback, history_256_max_diff=ring_error)


def check_free_rl(root, codec):
    """Fit competing strings on the mini proxy, then generate without answer constraints."""
    seed_all(588)
    policy = load_policy(root / "base")
    policy.attach()
    sft.configure(policy)
    model = policy.model
    tasks = [
        owned(kind="math", prompt="What is one plus zero?", answer="1"),
        owned(kind="python", prompt="Write f returning two.", entry_point="f",
              tests=["assert f() == 2"], solution="def f():\n    return 2"),
    ]
    samples = []
    for task in tasks:
        rl.validate_task(task)
        for i in (1, 2):
            answer = f"#### {i}" if task["kind"] == "math" else f"def f():\n    return {i}"
            samples.append(dict(prompt=task["prompt"], response=answer))
    # This synthetic fixture warmup is separate from all scored training trajectories.
    pack = sft.stack_packs([next(sft.pack_conversations(codec, [s], 52)) for s in samples])
    warmup = torch.optim.AdamW(model.parameters(), lr=.004, weight_decay=.005, betas=(.9, .95))
    for _ in range(60):
        warmup.zero_grad(set_to_none=True)
        loss, _ = sft.assistant_loss(model, pack)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        warmup.step()
    warmup.zero_grad(set_to_none=True)
    seed_all(4829)
    model.eval()
    policy.freeze_drafts()
    args = options(root, "stage4", extra=["--speculative", "--max-tokens", "25", "--temperature", ".72"])
    opt = Update(policy, 2, args.lr, args.weight_decay, max_norm=1.)
    reference = copy.deepcopy(model).eval().requires_grad_(False)
    metrics = []
    for _ in range(2):
        groups = [rl.collect(policy, codec, task, args) for task in tasks]
        for group in groups:
            samples = group.rollout.texts(codec)
            legal = group.rollout.ids[group.rollout.mask]
            require("allowed_ids" not in group.task and not bool((legal >= 105).any()),
                    "Unconstrained fixture used a whole-answer token")
            require(any("\n" in text for text in samples) if group.task["kind"] == "python"
                    else any(text.startswith("#### ") for text in samples), "No structured response")
        event = rl.update_groups(policy, reference, opt, groups, args)
        require(not event["skipped"] and event["active_groups"] == 2 and event["drafted"] > 0
                and 0 < event["grad_norm"] < math.inf and event["replay_max_diff"] < 1e-4,
                "Unconstrained multi-token update failed")
        metrics.append(event)
    require(opt.step == 2 and metrics[-1]["kl_div"] > 0, "No policy or reference drift")
    return dict(optimizer_steps=opt.step, training_fixture_warmup=60, constrained_actions=False,
                generated_responses=2 * len(tasks) * args.group_size,
                generated_tokens=sum(m["response_tokens"] for m in metrics),
                speculative_proposals=sum(m["drafted"] for m in metrics),
                accepted=sum(m["accepted"] for m in metrics),
                gradient_norms=[m["grad_norm"] for m in metrics],
                replay_max_diff=max(m["replay_max_diff"] for m in metrics),
                both_rewards_in_each_group=True, multiline_python=True)


def check_rl(root, codec):
    theory = check_rl_math()
    decoding = check_decode(root)
    args = options(root, "stage4")
    policy = load_policy(root / "stage3")
    sets, _ = training_data(args)
    group = rl.collect(policy, codec, sets["train"][0], args)
    zeros, ones = replace(group, rewards=torch.zeros_like(group.rewards)), replace(
        group, rewards=torch.ones_like(group.rewards))
    # No optimizer or policy is supplied. Calling forward/backward would fail this test.
    skipped = rl.update_groups(None, None, None, [zeros, ones], args)
    require(skipped["skipped"] and skipped["optimizer_updates"] == 0
            and skipped["zero_var_group_frac"] == 1, "Zero-variance backward not bypassed")
    with contextlib.redirect_stdout(io.StringIO()):
        result = rl.train(args)
    steps = [e for e in result["history"] if not e["skipped"]]
    require(result["complete"] and len(steps) == 2, "Two rollout, verify, update steps required")
    for event in steps:
        require(event["active_groups"] == 2 and event["group_kinds"] == ["math", "python"]
                and 0 < event["grad_norm"] < math.inf and event["replay_max_diff"] < 1e-4,
                "Non-live math or code rollout group")
        for key in ("pass@1", "pass@G", "format_rate", "mean_response_len", "kl_div", "clip_frac",
                    "zero_var_group_frac", "entropy", "moe_router_drift"):
            require(math.isfinite(event[key]), f"Missing telemetry {key}")
    require(steps[1]["kl_div"] > 0., "Reference drift should be visible after a step")
    final = load_policy(root / "stage4")
    require(weights_digest(final.model.export_weights()) != weights_digest(policy.model.export_weights()),
            "Policy did not change")
    for name in policy.model.state_dict():
        if name.endswith((".experts.bias", ".b1", ".b2")):
            require(torch.equal(policy.model.state_dict()[name], final.model.state_dict()[name]),
                    "Rollout usage changed a router bias")
    return dict(theory=theory, decoding=decoding, zero_variance_skipped_without_backward=True,
                optimizer_steps=len(steps), groups_per_step=["math", "python"], group_size=args.group_size,
                synthetic_action_support="two one-token choices per task, sampled by the model",
                gradient_norms=[e["grad_norm"] for e in steps],
                rollout_replay_max_diff=max(e["replay_max_diff"] for e in steps),
                reference_kl=[e["kl_div"] for e in steps],
                telemetry_complete=True, resume=check_resume(root, "stage4", rl),
                unconstrained=check_free_rl(root, codec), alternative_modes=check_modes(root))


def still_active(pid):
    if os.name == "nt":
        from ctypes import wintypes as w
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.argtypes = [w.DWORD, w.BOOL, w.DWORD]
        kernel.OpenProcess.restype = w.HANDLE
        kernel.WaitForSingleObject.argtypes = [w.HANDLE, w.DWORD]
        kernel.WaitForSingleObject.restype = w.DWORD
        kernel.CloseHandle.argtypes = [w.HANDLE]
        handle = kernel.OpenProcess(0x00100000, False, pid)
        if not handle:
            require(ctypes.get_last_error() == 87, "Cannot verify worker process liveness")
            return False
        try:
            return kernel.WaitForSingleObject(handle, 0) != 0
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


def check_sandbox(root):
    good = "def f(x):\n    return x + 1"
    tests = ["assert f(2) == 3", "assert f(-1) == 0"]
    cases = {
        "passing": (good, tests, "passed"),
        "failing": ("def f(x): return x", tests, "assertion"),
        "syntax": ("def f(:\n    pass", tests, "syntax"),
        "runtime": ("def f(x): return 1 / 0", tests, "runtime"),
        "empty": (good, ["if False:\n    assert f(2) == 3"], "empty"),
        "nested": (good, "def check(candidate):\n    assert candidate(3) == 4\ncheck(f)", "passed"),
        "humaneval_129_print": (good, "def check(candidate):\n    print\n    assert candidate(3) == 4\ncheck(f)", "passed"),
        "mbpp_367_tree_class": (
            "class Node:\n    def __init__(self, data):\n        self.data = data\n        self.left = None\n        self.right = None\n"
            "def f(root):\n    return 0 if root is None else 1 + f(root.left) + f(root.right)\n",
            ["root = Node(1)\nroot.left = Node(2)\nroot.right = Node(3)\nassert f(root) == 3"],
            "passed",
        ),
        "safe_stdlib_ops": (
            "import sys, cmath\nfrom operator import itemgetter\nfrom array import array\n"
            "def f(xs):\n    arr = array('i', xs)\n    del arr[0]\n    return (type(xs) is list, itemgetter(0)(arr) < sys.maxsize, int(cmath.sqrt(4).real))",
            ["assert f([9, 2, 3]) == (True, True, 2)"],
            "passed",
        ),
        "unsafe_import": ("import subprocess\n" + good, tests, "rejected"),
        "unsafe_eval": ("def f(x): return eval('x+1')", tests, "rejected"),
        "unsafe_sys_modules": ("import sys\ndef f(x): return sys.modules", tests, "runtime"),
        "unsafe_format_dunder": ("def f(x): return '{0.__class__}'.format(x)", tests, "rejected"),
        "filesystem": ("def f(x): return open('untrusted')", tests, "rejected"),
        "safe_import": ("import math\ndef f(x): return math.floor(x) + 1", tests, "passed"),
        "infinite_loop": ("def f(x):\n    while True: pass", tests, "timeout"),
    }
    outcomes, pids = {}, []
    for name, (solution, harness, expected) in cases.items():
        result = verify_python(solution, harness, entry="f", per_test=.65 if name == "infinite_loop" else 2.5,
                               total=5., temp_root=root)
        require(result.reason == expected and result.passed == (expected == "passed")
                and result.reaped, f"Unexpected sandbox result for {name}: {result}")
        outcomes[name] = result.reason
        pids.extend(result.pids)
    result = verify_python("def f(x):\n    if x == 1:\n        while True: pass\n    return x",
                           ["assert f(0) == 0", "assert f(1) == 1"], per_test=3., total=1.2, temp_root=root)
    require(result.reason == "timeout" and result.tests_passed == 1 and result.reaped, "Total deadline")
    pids.extend(result.pids)
    remaining = sum(still_active(pid) for pid in pids)
    require(remaining == 0 and not list(root.glob("verify-*")), "Orphan worker or residue")
    return dict(backend=result.backend, cases=outcomes, per_test_timeout_killed=True,
                total_timeout_killed=True, workers_checked=len(pids), orphan_processes=remaining,
                temporary_directories_remaining=0)


def check_math():
    good = [("1,234.50", "1234.5"), ("3/4", ".75"), (r"\boxed{42}", 42),
            ("Final answer: -17", "-17.0"), ("notes\n#### -3.50e2", -350),
            (r"$\boxed{\frac{3}{4}}$.", ".75"), (r"\boxed{-\frac{3}{4}}", "-0.75"),
            ("<think>17</think>\n#### 0", 0), ("50%", "1/2"),
            (r"\boxed{\sqrt{144}}", 12), ("1e-3", "1/1000"), ("-1,200.0", -1200)]
    bad = [("The unrelated trailing item is #42", 42), ("I counted 42", 42),
           (r"\boxed{13} 42", 42), (r"\boxed{42} followed by 10", 42),
           (r"\boxed{1}\boxed{42}", 42), (r"\boxed{42", 42), ("#### 3/0", 3),
           ("1,23", 123), ("42 and 42", 42), ("#### 4\n42", 42),
           ("Answer: 2\n#### 42", 42), ("1e9999", 1), ("0.333333", "1/3"),
           ("<think>#### 42", 42), ("0.75 + 0", ".75")]
    for text, gold in good:
        grade = verify_math(text, gold)
        require(grade.strict_format and grade.relaxed_extract, f"Failed canonical form {text}")
    for text, gold in bad:
        grade = verify_math(text, gold)
        require(not grade.strict_format and not grade.relaxed_extract, f"False positive {text}")
    worked = verify_math("#### 42", "The answer is calculated from six groups of seven.\n#### 42")
    require(worked.strict_format and worked.relaxed_extract, "Designated GSM8K reference field")
    flexible = verify_math("Therefore, the answer is 42 apples.", "42")
    require(not flexible.strict_format and flexible.relaxed_extract, "Dual format reporting")
    must_reject(lambda: verify_math("42", "unparseable gold"))
    return dict(strict_positives=len(good), adversarial_negatives=len(bad), false_positives=0,
                dual_reporting=True, exact_rational=True)


def check_contamination(root):
    held = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu"
    rows = ["prefix " + held.upper() + " suffix", "  SHORT   question? ", "clean independent example"]
    report = decontam_check(rows, {"humaneval": [held], "gsm8k": ["short question?"]})
    require(report["reasons"] == {"13gram": 1, "sha256": 1}, "Planted contamination missed")
    truncated = decontam_check(["prefix " + held.rsplit(" ", 1)[0]], [held])
    require(not truncated["leaks"], "A 12-gram was incorrectly treated as a 13-gram")
    # P0-5: Punctuation-heavy short assert boilerplate must NOT trigger false 13-word-gram leaks.
    punct_boiler = "assert func([1, 2, 3]) == [1, 2]"
    require(not decontam_check([punct_boiler], {"mbpp": ["other " + punct_boiler]})["leaks"],
            "Punctuation-heavy short assert falsely matched as a 13-word-gram")
    sets, guard, _ = read_holdout(root / "heldout", mini=True)
    require(all(guard.match(rows[0]) for rows in sets.values()), "Missing benchmark exclusion")
    must_reject(lambda: read_holdout(root / "heldout"))
    for source, license_id in (("kodcode", "CC-BY-NC-4.0"), ("owned-MIT", "CC-BY-NC-4.0"),
                               ("unknown", "MIT"), ("mbpp", "CC-BY-4.0")):
        must_reject(lambda: validate_license(dict(source=source, license=license_id, split="train")))
    # P0-2: Official permissive validation splits pass cleanly; non-permissive & test stay blocked.
    from dataset_manifest import RECIPE
    for src in ("gsm8k", "mbpp", "numina"):
        rec = dict(source=src, license=RECIPE[src]["license"], revision=RECIPE[src]["revision"],
                   split="validation")
        if src == "mbpp":
            rec["task_id"] = 999
        require(validate_license(rec, split="validation") == src, f"Validation split rejected for {src}")
        must_reject(lambda r=dict(rec, split="test"): validate_license(r, split="test"))
        must_reject(lambda r=dict(rec, license="CC-BY-NC-4.0"): validate_license(r, split="validation"))
    args = options(root, "stage3")
    args.train = root / "leaked.jsonl"
    row = owned(messages=[dict(role="user", content=sets["gsm8k"][0]["question"]),
                          dict(role="assistant", content="An answer.")])
    write_rows(args.train, [row])
    must_reject(lambda: training_data(args))
    return dict(planted_13gram_caught=True, short_prompt_sha256_caught=True, clean_12gram=True,
                sources=list(sets), incomplete_holdout_rejected=True, nonpermissive_rejected=True,
                training_leak_rejected=True)


def check_modes(root):
    """Check KL-anchored accumulation and a reference-free multi-epoch checkpoint."""
    a = options(root, "stage2", out="joint", extra=["--joint", "--windows", "2", "--distill", "0"])
    b = options(root, "stage3", init="joint", out="accumulated",
                extra=["--accumulate", "2", "--batch", "2", "--freeze-router-bias"])
    c = options(root, "stage4", init="accumulated", out="classic",
                extra=["--epochs", "2", "--beta-kl", "0", "--classic-grpo"])
    with contextlib.redirect_stdout(io.StringIO()):
        first = mtp.train(a)
        second = sft.train(b)
        third = rl.train(c)
    require(first["complete"] and first["history"][1]["kl_div"] > 0, "CLI joint anchor")
    require(second["complete"] and second["history"][1]["targets"] == 78, "SFT accumulation")
    event = third["history"][0]
    require(third["step"] == 2 and third["cycle"] == 1 and event["kl_kind"] == "sampled_old_to_policy"
            and event["kl_div"] >= 0., "Reference-free PPO telemetry")
    saved = read_snapshot(max((root / "classic" / "checkpoints").glob("*.pt")))
    require(saved["step"] == 2 and saved["cycle"] == 1 and saved["cursor"] == 2, "PPO cursor")
    require(len(load_policy(root / "classic").lineage) == 3, "Missing alternative stage history")
    return dict(joint_accumulation=True, sft_accumulated_targets=78, classic_grpo_epochs=2,
                reference_free_kl=event["kl_div"], multi_epoch_checkpoint=True)


def check_evaluation(root):
    import eval_posttrain as ev
    sets, _, _ = read_holdout(root / "heldout", mini=True)
    for name, field in (("humaneval", "canonical_solution"), ("mbpp", "code")):
        row = sets[name][0]
        require(rl.code_grade(row, row[field]).passed, f"Bad benchmark harness for {name}")
    args = ev.parser().parse_args([
        "--checkpoint", str(root / "stage4"), "--baseline", str(root / "stage2"),
        "--tokenizer", str(root / "mini.json"), "--holdout", str(root / "heldout"),
        "--train", str(root / "stage3.jsonl"), "--output", str(root / "paired.json"),
        "--max-tokens", "5", "--mini-fixtures", "--bootstrap", "512", "--speculative"])
    result = ev.evaluate(args)
    keys = ("humaneval_pass@1", "mbpp_pass@1", "gsm8k_strict", "gsm8k_flexible", "natural_bpb",
            "p_accept_greedy", "p_accept_spec")
    require(len(result["candidate"]["lineage"]) == 3 and result["qualification_only"], "Lost provenance")
    for key in keys:
        metric = result["metrics"][key]
        require(len(metric["paired_delta_ci95"]) == 2 and math.isfinite(metric["estimate"]),
                "Missing paired confidence interval")
    for name in ("humaneval", "mbpp", "gsm8k"):
        require(len(result["candidate"][name]["records"]) == result["datasets"][name]["rows"],
                "Wrong pass@1 denominator")
    known = ev.paired_bootstrap([(2, 1), (6, 3)], [(1, 1), (3, 3)], samples=256)
    require(known["estimate"] == 2. and known["paired_delta_ci95"] == [1., 1.], "Bootstrap oracle")
    altered = copy.deepcopy(result["candidate"])
    for row in altered["natural"]:
        row["bits"] *= 2
    _, guard = ev.compare(altered, result["baseline"], args)
    require(result["regression_guard"]["passed"] and not guard["passed"], "Natural BPB guard")
    require(json.loads(args.output.read_text(encoding="utf-8"))["metrics"] == result["metrics"],
            "Machine-readable evaluation export")
    return dict(paired_ci_metrics=list(keys), bootstrap_oracle=True, one_draw_per_task=True,
                natural_bpb_regression_caught=True, training_lineage_stages=3,
                reference_code_checks=True, synthetic_only=True)


def run_audit(output=None):
    require(torch.get_num_threads() == 2 and not torch.cuda.is_initialized(), "CPU-only qualification required")
    require(all(os.environ[k] == "" for k in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES",
                                                "CUDA_VISIBLE_DEVICES")), "Device visibility guard")
    report = dict(format="kora-posttrain-cpu-v1", qualification_only=True, status="RUNNING",
                  execution=dict(device="cpu", threads=2, torch=str(torch.__version__),
                                 python=sys.version.split()[0], platform=sys.platform,
                                 gpu_initialized=False, colab_cu=0, datasets="local synthetic fixtures"),
                  sections={})
    output = Path(output) if output else HERE / "audit_posttrain_cpu.json"
    files = sorted(HERE.glob("*.py"))
    report["source_sha256"] = {p.name: sha256_file(p) for p in files}
    failures = []
    with tempfile.TemporaryDirectory(prefix="qualification-", dir=HERE) as tmp:
        root = Path(tmp)
        codec = fixtures(root)
        tests = [
            ("production", lambda: check_production(root, codec)),
            ("tokenizer", lambda: check_tokenizer(root)),
            ("stage2", lambda: check_mtp(root, codec)),
            ("stage3", lambda: check_sft(root, codec)),
            ("stage4", lambda: check_rl(root, codec)),
            ("sandbox", lambda: check_sandbox(root)),
            ("math", check_math),
            ("decontamination", lambda: check_contamination(root)),
            ("evaluation", lambda: check_evaluation(root)),
        ]
        for name, check in tests:
            try:
                details = check()
                report["sections"][name] = dict(status="PASS", **details)
            except Exception as exc:
                report["sections"][name] = dict(status="FAIL", reason=type(exc).__name__)
                failures.append((name, exc))
            print(name, report["sections"][name]["status"], flush=True)
    require(not torch.cuda.is_initialized(), "Unexpected GPU initialization")
    require(report["source_sha256"] == {p.name: sha256_file(p) for p in files}, "Source changed during audit")
    report.update(status="FAIL" if failures else "PASS", passed=len(tests) - len(failures), total=len(tests))
    atomic_json(output, report)
    if failures:
        raise AssertionError(f"Failed qualification sections {[name for name, _ in failures]}") from failures[0][1]
    return report


if __name__ == "__main__":
    audit = run_audit()
    print(f"{audit['status']} {audit['passed']}/{audit['total']} CPU sections, zero Colab CU")
