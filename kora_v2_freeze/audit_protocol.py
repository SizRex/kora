"""Offline parity of the v7 cache, document, downstream and guard protocols."""

from __future__ import annotations

import copy
import gzip
import hashlib
import itertools
import json
import math
import random
import shutil

import numpy as np
import torch
import torch.nn.functional as F

import v11_bayes_guard as bayes
import v11_data as data
import v11_eval as evaluation
from audit_models import DEVICE, error
from v11_cache import GreedyState
from v11_contract import NAMES
from v11_core import BOS, V


def rejects(kind, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except kind:
        return
    raise AssertionError(f"expected {kind} from {fn.__name__}")


def guard_checks():
    torch.manual_seed(90)
    dtype = torch.float64
    decisions = torch.tensor(list(itertools.product((0, 1), repeat=4)), dtype=torch.bool)
    totals, worst, online_error = [], 0.0, 0.0
    guard32 = bayes.BayesianCopyGuard()
    assert sum(p.numel() for p in guard32.parameters()) == 0 and guard32.d.nbytes == 16
    for t in (1, 7, 53, 256, 511):
        for kind in ("mixed", "helpful", "stale"):
            g = torch.rand(t, dtype=dtype) ** 2 * 0.9
            g[::11] = 0.0
            p0 = torch.rand(t, dtype=dtype) * 0.18 + 0.005
            mass = {
                "mixed": torch.rand(t, dtype=dtype) ** 4,
                "helpful": torch.full_like(g, 0.98),
                "stale": torch.zeros_like(g),
            }[kind]
            p1 = p0 * (1.0 - g) + mass * g
            u, v = p0.log(), p1.log()
            trace = bayes.trace(u, v, g, multiplier=0.7)
            cls = bayes.classes(g)
            # Direct marginalization of 16 full sequence likelihoods in log space.
            strategies = torch.where(decisions[:, cls], v[None], u[None])
            prefixes = strategies.cumsum(-1)
            direct = torch.logaddexp(
                v.cumsum(0), prefixes.logsumexp(0) - math.log(16.0)
            ) - math.log(2.0)
            measured = trace["B3"].cumsum(0)
            discrepancy = error(direct, measured) / math.log(2.0)
            worst = max(worst, discrepancy)
            prior = F.pad(prefixes[:, :-1], (1, 0))
            base_prior = F.pad(v[:-1].cumsum(0), (1, 0))
            weight = torch.cat((prior - math.log(16.0), base_prior[None]), 0).softmax(0)
            direct_gate = g * (weight[-1] + (weight[:-1] * decisions[:, cls]).sum(0))
            assert error(direct_gate, trace["adjusted"]) < 1e-11
            assert ((trace["adjusted"] >= 0.0) & (trace["adjusted"] <= g)).all()
            assert error(trace["B1"].exp(), p0 * 0.3 + p1 * 0.7) < 1e-12
            two = torch.logaddexp(u.cumsum(0), v.cumsum(0)) - math.log(2.0)
            assert error(trace["B2"].cumsum(0), two) / math.log(2.0) < 1e-11
            guard = bayes.BayesianCopyGuard(dtype=dtype)
            guard32.reset()
            gates, online, rounded = [], [], []
            for j in range(t):
                gx = guard.predict(g[j])
                gates.append(gx)
                online.append(torch.log((1.0 - gx) * p0[j] + gx * mass[j]))
                rounded.append(guard32.predict(g[j].float()))
                guard.observe(g[j], u[j], v[j])
                guard32.observe(g[j], u[j], v[j])
            online_error = max(
                online_error, error(torch.stack(online).cumsum(0), direct) / math.log(2.0)
            )
            assert error(torch.stack(gates), direct_gate) < 1e-11
            assert error(torch.stack(rounded), direct_gate.float()) < 2e-6
            guard.reset()
            assert not guard.d.count_nonzero()
            qbits = -measured / math.log(2.0)
            korabits = -v.cumsum(0) / math.log(2.0)
            best = -prefixes.max(0).values / math.log(2.0)
            vs_kora, vs_best = float((qbits - korabits).max()), float((qbits - best).max())
            assert vs_kora <= 1.0 + 1e-11 and vs_best <= 5.0 + 1e-11
            report = bayes.document(torch.stack((u, v, g, torch.ones_like(g)), -1), 0.7)
            assert abs(report["G_oracle"] - float(korabits[-1] - best[-1])) < 1e-11
            totals.append(dict(kind=kind, tokens=t, vs_kora=vs_kora, vs_min16=vs_best))
    assert max(online_error, worst) < 1e-11
    bos = torch.zeros_like(g, dtype=torch.bool)
    bos[[0, 20, 33, 75, 76, 222]] = True
    packed = bayes.trace(u, v, g, bos=bos)
    changed = v.clone()
    changed[:76] += 1.0
    suffix = bayes.trace(u, changed, g, bos=bos)
    assert torch.equal(packed["adjusted"][76:], suffix["adjusted"][76:])
    changed = v.clone()
    changed[263:] -= 7.0
    alter = bayes.trace(u, changed, g, bos=bos)
    assert torch.equal(packed["adjusted"][:264], alter["adjusted"][:264])
    assert (packed["prior"][bos] == 0).all()
    # Optimum of (1+2f)(1-.8f) is f=.375, distinct from either endpoint.
    calibration = torch.tensor([[0.2, 0.6], [0.5, 0.1]], dtype=dtype).log()
    assert abs(bayes.fit_static([calibration]) - 0.375) < 1e-11
    return dict(
        max_factorization_bits=worst,
        max_streaming_bits=online_error,
        state_bytes=guard32.d.nbytes,
        parameters=0,
        causal=True,
        reset=True,
        strategies=len(decisions),
        documents=totals,
        max_vs_kora_bits=max(r["vs_kora"] for r in totals),
        max_vs_min16_bits=max(r["vs_min16"] for r in totals),
    )


def fixtures():
    return dict(
        arc=[
            dict(
                question="Which number follows 2?",
                choices=dict(text=["3", "7", "8"], label=["A", "B", "C"]),
                answerKey="A",
            )
        ],
        hella=[
            dict(
                activity_label="A walk",
                ctx_a="A child",
                ctx_b="opens a gate",
                endings=["and walks.", "and freezes.", "and waits.", "and waves."],
                label="0",
            )
        ],
        piqa=[dict(goal="Hold a warm cup", sol1="Use the handle.", sol2="Drop it.", label=0)],
        lambada=[dict(text="The rain stopped and the sky was blue")],
        human=[
            dict(
                prompt="def f(x):\n", canonical_solution="    return x + 1\n", test="assert f(0)==1"
            )
        ],
        mbpp=[
            dict(
                text="Return a sum.",
                code="def add(a,b):\n    return a+b\n",
                test_list=["assert add(1,2)==3"],
            )
        ],
    )


# Fixture-only helpers. The deployed reader never writes a generation or fits a tokenizer.
def fit(train):
    from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(r"\p{N}"), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True),
        ]
    )
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(
        (s for docs in train.values() for s in docs),
        trainers.BpeTrainer(
            vocab_size=V,
            min_frequency=2,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=False,
        ),
    )
    assert tok.get_vocab_size() == V and len(tok.encode("0123456789").ids) == 10
    return tok


def encode_docs(tok, docs, table):
    seq = []
    for lo in range(0, len(docs), 256):
        for s, e in zip(docs[lo : lo + 256], tok.encode_batch(docs[lo : lo + 256]), strict=True):
            ids = e.ids
            assert ids and b"".join(table[i] for i in ids) == s.encode()
            seq.append(np.asarray(ids, dtype=np.uint16))
    return seq


def cache_meta(meta, mib, tok, train_ids):
    _, freq = data.rare_set(train_ids)
    out = dict(
        meta,
        mib=mib,
        tokenizer_sha=data.sha(tok.to_str().encode()),
        counts_sha=data.sha(freq.tobytes()),
        train_tokens=int(freq.sum()),
        train_bytes=sum(x["train_bytes"] for x in meta["filters"].values()),
    )
    return out


def write_generation(directory, bundle):
    """Serialize token IDs and boundaries without pickle or training text."""
    tok, train_ids, val_ids, bench, meta = bundle
    (directory / "tokenizer.json").write_bytes(tok.to_str().encode())
    payload = json.dumps(bench, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()
    (directory / "benchmarks.json.gz").write_bytes(gzip.compress(payload, compresslevel=3, mtime=0))
    for split, streams in (("train", train_ids), ("val", val_ids)):
        if set(data.STREAMS[split]) != set(streams):
            raise ValueError("cache stream inventory")
        for key in data.STREAMS[split]:
            docs = streams[key]
            offsets = np.zeros(len(docs) + 1, dtype="<u8")
            np.cumsum([len(doc) for doc in docs], out=offsets[1:])
            offsets.tofile(directory / f"{split}_{key}.u64")
            with (directory / f"{split}_{key}.u16").open("wb") as f:
                for lo in range(0, len(docs), 256):
                    part = np.concatenate(docs[lo : lo + 256])
                    if part.dtype != np.uint16 or np.any(part >= V):
                        raise ValueError("cache ID range")
                    f.write(part.astype("<u2", copy=False).tobytes())
    files = {
        name: dict(size=(directory / name).stat().st_size, sha256=data.file_sha(directory / name))
        for name in sorted(data.CACHE_FILES)
    }
    index = dict(schema=data.CACHE_SCHEMA, vocab=V, context=data.C, meta=meta, files=files)
    raw = json.dumps(index, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    digest = data.sha(raw)
    (directory / "index.json").write_bytes(raw)
    (directory / "index.sha256").write_text(digest + "\n", encoding="ascii")
    return digest


def both_budgets(tmp, tok, table, encoded, bench, metadata):
    """Use repeated synthetic BPE IDs to read both full byte budgets without a corpus."""
    canonical = tmp / "shared_cache_v7"
    canonical.mkdir()
    rejects(FileNotFoundError, data.load_verified, canonical, 256, canonical)
    item = max((i for i, t in enumerate(table) if t.isascii()), key=lambda i: len(table[i]))
    unit = table.index(b".")
    block = np.full(8192, item, dtype=np.uint16)
    assert len(table[item]) >= 4
    outputs = {}
    for budget in (256, 512):
        meta = copy.deepcopy(metadata)
        train = {}
        for domain, target in data.byte_goals(budget).items():
            repeats, extra = divmod(target, len(table[item]))
            tiles, tail = divmod(repeats, len(block))
            suffix = np.concatenate((block[:tail], np.full(extra, unit, dtype=np.uint16)))
            docs = [block] * tiles + ([suffix] if len(suffix) else [])
            train[domain] = docs
            digest = hashlib.sha256()
            tile = table[item] * len(block)
            for _ in range(tiles):
                digest.update(tile)
            digest.update(table[item] * tail + b"." * extra)
            meta["filters"][domain].update(train_docs=len(docs), train_bytes=target)
            meta["document_hashes"]["train"][domain] = digest.hexdigest()
        meta = cache_meta(meta, budget, tok, train)
        stage = canonical / ("fixture_" + str(budget))
        stage.mkdir()
        sha = write_generation(stage, (tok, train, encoded, bench, meta))
        generation = canonical / ("v1_" + sha)
        # Test fixtures are private to the audit. Copying after the index is
        # closed avoids Windows directory rename locks from file indexers.
        shutil.copytree(stage, generation)
        data.save(canonical / f"current_{budget}.json", {"sha256": sha})
        assert data.generation_paths(canonical, budget) == (generation, sha)
        before = {p.name: (p.stat().st_size, p.stat().st_mtime_ns) for p in generation.iterdir()}
        _, ids, _, _, read_meta = data.load_verified(canonical, budget, canonical)
        after = {p.name: (p.stat().st_size, p.stat().st_mtime_ns) for p in generation.iterdir()}
        assert before == after and read_meta["cache_sha256"] == sha
        assert read_meta["cache_status"] == "verified_cache"
        assert read_meta["train_bytes"] == budget * 2**20
        assert all(not doc.flags.writeable for docs in ids.values() for doc in docs)
        assert all(len(ids[key]) == len(train[key]) for key in train)
        outputs[str(budget)] = dict(
            generation=sha,
            train_bytes=read_meta["train_bytes"],
            train_tokens=read_meta["train_tokens"],
            read_only=True,
        )
        del ids
    assert data.generation_paths(canonical, 256)[1] != data.generation_paths(canonical, 512)[1]
    pointer = canonical / "current_256.json"
    data.save(pointer, {"sha256": "../invalid"})
    rejects(ValueError, data.load_verified, canonical, 256, canonical)
    data.save(pointer, {"sha256": outputs["512"]["generation"]})
    rejects(ValueError, data.load_verified, canonical, 256, canonical)
    return outputs


def cache_checks(tmp):
    """Train a real ByteLevel BPE on generated strings and round-trip a 1 MiB fixture."""
    import string

    rng = random.Random(731)
    words = ["".join(rng.choices(string.ascii_lowercase, k=8)) for _ in range(13_000)]
    source = " ".join(words) + "\n"
    raw, val, filters = {}, {}, {}
    for i, (domain, goal) in enumerate(data.byte_goals(1).items()):
        text = (source[i * 83 :] + source[: i * 83]) * (goal // len(source) + 1)
        raw[domain] = [text[j : min(goal, j + 4096)] for j in range(0, goal, 4096)]
        val[domain] = [f"Entry {i} part {j}. " + ("Rare 7891 fox. " * (j + 13)) for j in range(5)]
        filters[domain] = dict(
            train_docs=len(raw[domain]),
            train_bytes=goal,
            val_docs=len(val[domain]),
            val_bytes=sum(len(s.encode()) for s in val[domain]),
        )
    val["wiki"] = [
        ("Topic 1. Topic 1. abc. " * 9),
        ("Note 2. Note 2. Note 2. " * 9),
        ("Table 23. Table 23. " * 9),
    ]
    tok = fit(raw)
    table = data.byte_table(tok)
    train = {k: encode_docs(tok, v, table) for k, v in raw.items()}
    encoded = {k: encode_docs(tok, v, table) for k, v in val.items()}
    bench = {k: v * data.BENCH_COUNTS[k] for k, v in fixtures().items()}
    doc_hashes = {
        split: {key: data.sha("".join(values).encode()) for key, values in streams.items()}
        for split, streams in (("train", raw), ("val", val))
    }
    meta = cache_meta(
        dict(
            mix=data.MIX,
            group_overlap=0,
            benchmarks=data.BENCH_COUNTS,
            document_hashes=doc_hashes,
            filters=filters,
        ),
        1,
        tok,
        train,
    )
    root = tmp / "fixture"
    root.mkdir(exist_ok=True)
    sha = write_generation(root, (tok, train, encoded, bench, meta))
    assert data.generation_paths(root, 1) == (root, sha)
    fresh_tok, new_train, fresh_val, fresh_bench, fresh_meta = data.read_generation(
        root, sha, 1, meta
    )
    assert fresh_meta == meta and fresh_bench == bench and tok.to_str() == fresh_tok.to_str()
    for expected, actual in ((train, new_train), (encoded, fresh_val)):
        for key in expected:
            assert len(actual[key]) == len(expected[key])
            assert all(
                np.array_equal(a, b) for a, b in zip(expected[key], actual[key], strict=True)
            )
    rejects(ValueError, data.check_generation, root, sha, 512)
    rejects(ValueError, data.check_generation, root, sha, 1, dict(meta, counts_sha="0" * 64))
    payload = root / "train_en.u16"
    raw_ids = payload.read_bytes()
    payload.write_bytes(bytes([raw_ids[0] ^ 1]) + raw_ids[1:])
    rejects(ValueError, data.read_generation, root, sha, 1, meta)
    payload.write_bytes(raw_ids)
    for mib in (256, 512):
        goals = data.byte_goals(mib)
        assert sum(goals.values()) == mib * 2**20
        assert all(abs(n - mib * 2**20 * data.MIX[k] / 100) < 1.0 for k, n in goals.items())
    # Token coverage and exact lane order across BOS and carry boundaries.
    streams = dict(
        sample=[
            np.arange(start, start + length, dtype=np.uint16)
            for start, length in ((1, 150), (181, 33), (221, 78), (400, 193), (700, 11))
        ]
    )
    sched = data.PackedSchedule(streams, 2, 64)
    assert sched.sha256 == data.PackedSchedule(streams, 2, 64).sha256
    assert sched.sha256 != data.PackedSchedule(streams, 2, 64, seed=55).sha256
    observed = []
    for lane in range(2):
        ins, labels = sched.x[:, lane].flatten(), sched.y[:, lane].flatten()
        valid = labels < V
        cuts = np.flatnonzero((ins == BOS) & valid)
        for start, end in zip(cuts, [*cuts[1:], int(valid.sum())], strict=True):
            assert np.array_equal(ins[start + 1 : end], labels[start : end - 1])
            observed.append(tuple(labels[start:end]))
    assert sorted(observed) == sorted(map(tuple, streams["sample"]))
    budgets = both_budgets(tmp, tok, table, encoded, bench, meta)
    return (
        dict(
            synthetic_mib=1,
            bpe=tok.get_vocab_size(),
            files=len(data.CACHE_FILES),
            train_tokens=meta["train_tokens"],
            integrity_rejections=6,
            budgets=budgets,
            exact_256_512_mib=True,
            covered_targets=int(sched.valid.sum()),
            preserved_lanes=True,
        ),
        tok,
        train,
        fresh_val,
        list(map(len, table)),
    )


@torch.inference_mode()
def score_fixture(m, inputs, cost, training):
    """Run the same evaluators as the cloud pilot on generated English examples."""
    tok, train, val, lengths = inputs
    rare, _ = data.rare_set(train)
    tasks = evaluation.build_tasks(tok, fixtures())
    overwrite = evaluation.overwrite_docs(tok, n=3)
    r = evaluation.natural(m, val, rare, lengths, DEVICE, 3, overwrite=overwrite)
    if m.vanilla:
        assert r["bayes"] == dict(applicable=False, mode="base_only", domains={})
    else:
        assert r["bayes"]["applicable"] and r["bayes"]["mode"] == "copydoc"
    scores = {
        key: evaluation.benchmark(m, key, items, DEVICE, bs=3) for key, items in tasks.items()
    }
    for key in ("arc", "hella", "piqa"):
        assert 0.0 <= scores[key]["acc"] <= 1.0 and 0.0 <= scores[key]["acc_norm"] <= 1.0
    assert 0.0 <= scores["lambada"]["exact"] <= 1.0
    assert all(0.0 < scores[k]["bpb"] < math.inf for k in ("human", "mbpp"))
    assert set(scores) == set(data.BENCH_COUNTS)
    if m.vanilla:
        for task in ("arc", "hella"):
            assert scores[task]["mix"] == scores[task]["base_only"]
    assert r["weighted_bpb"] == sum(r["domains"][k]["bpb"] * w / 100 for k, w in data.MIX.items())
    assert r["rare_bpb"] is not None
    d = evaluation.draft_probe(m, val, DEVICE, 3, prefix=32, per_domain=3)
    if m.k:
        assert d["applicable"] is True
        assert d["prefixes"] == 12 and d["k"] == m.k
        assert 1.0 <= d["mean_tokens_per_verification"] <= 1.0 + m.k
        assert 0.0 <= d["first_rate"] <= 1.0
        assert "t_plus_3" not in d and d["k"] == 1
        assert d["mean_tokens_per_verification"] == 1.0 + d["first_rate"]
        # Independent cached greedy verification on the same prefix. Changing the
        # final held-out label cannot change any free-running acceptance decision.
        y = torch.as_tensor(np.array(val["en"][0][:32], dtype=np.int64))[None]
        x = F.pad(y[:, :-1], (1, 0), value=BOS)
        correct = evaluation.draft_batch(m, x, y)
        edited = evaluation.draft_batch(m, x, (y + 331) % V)
        assert torch.equal(correct[2 * m.k :], edited[2 * m.k :])
        actual = GreedyState(m, x)
        actual.speculate()
        assert int(correct[2 * m.k :].sum()) == actual.accepted
    else:
        assert d == dict(applicable=False, k=0)
        assert not training["draft_loss_by_depth"] and training["main_anchor_mtp_gate_hit"][2] is None
    r.update(benchmarks=scores, draft=d, cost=cost, train=training, synthetic=True)
    return r


def bootstrap_checks(results):
    ci = evaluation.bootstrap(results)
    assert ci["draws"] == 5000 and ci["unit"] == "document"
    assert len(ci["comparisons"]) == 10
    assert ci == evaluation.bootstrap(results)
    for name, ref in itertools.combinations(reversed(NAMES), 2):
        item = ci["comparisons"][name + "_minus_" + ref[:2]]
        delta = results[name]["weighted_bpb"] - results[ref]["weighted_bpb"]
        assert abs(delta - item["weighted"]["bpb"]["delta"]) < 1e-12
        for key in ("en", "cosmo", "code", "wiki", "weighted"):
            for metric in ("bpb", "rare_bpb"):
                row = item[key][metric]
                assert row["valid_draws"] == 5000 and row["ci95"][0] <= row["ci95"][1]
    bad = copy.deepcopy(results)
    bad[NAMES[-1]]["domains"]["code"]["by_document"][0][1] += 1.0
    rejects(ValueError, evaluation.bootstrap, bad, 3)
    # A fixture with a constant per-byte shift has an exact, degenerate CI.
    pair = {
        k: {
            "domains": {
                d: {"by_document": [[2.0 * b + i * b, b, 2.0 * b + i * b, b] for b in (1, 3, 5)]}
                for d in (*data.MIX, "wiki")
            }
        }
        for i, k in enumerate(NAMES[:2])
    }
    test = evaluation.bootstrap(pair)["comparisons"][NAMES[1] + "_minus_E0"]
    assert np.allclose(test["weighted"]["bpb"]["ci95"], (1.0, 1.0), atol=1e-14)
    return ci


def pilot_loop_checks():
    """Run the actual scheduler, log callbacks and aggregate statistics on CPU."""
    from pilot_v11_kora_v3_moe_freeze import timing_windows, train
    from v11_models import Config, Model

    clocks = [
        dict(
            train_seconds=i * 0.0625,
            tokens=i * 12288,
            retries=int(i == 45),
            optimizer_seconds=0.015625,
        )
        for i in range(1, 353)
    ]
    windows = timing_windows(clocks, 20)
    assert len(windows) == 3 and windows[0]["first"] == 21 and windows[-1]["last"] == 320
    assert windows[0]["retries"] == 1 and windows[1]["retries"] == 0
    assert all(
        w["optimizer_fraction"] == 0.25
        and w["p95_ms"] == w["p50_ms"] == 62.5
        and w["valid_targets"] == 1228800
        and w["tok_s"] == 196608
        for w in windows
    )
    assert len(timing_windows(clocks[:319], 20)) == 2

    cfg = Config(
        d=64,
        ff=128,
        context=64,
        bi=257,
        tri=263,
        mem=8,
        sem_heads=2,
        sem_side=8,
        sem_key=8,
        sem_value=16,
        chunk_tokens=64,
    )
    docs = [np.arange(i * 10, i * 10 + 44, dtype=np.uint16) for i in range(5)]
    schedule = data.PackedSchedule({"fixture": docs}, 2, context=64)
    result = {}
    for name in NAMES:
        torch.manual_seed(data.SEED)
        records = []
        m = Model(name, cfg)
        outcome = train(m, schedule, DEVICE, False, progress=records.append, log_every=1)
        assert outcome["tokens"] == 220 and outcome["steps"] == len(records) == schedule.steps
        assert records[-1]["tokens"] == 220 and all(np.isfinite(r["objective"]) for r in records)
        assert outcome["attention"]["attn"] == "sdpa" and outcome["tok_s"] > 0.0
        assert len(outcome["draft_loss_by_depth"]) == m.k
        result[name] = dict(steps=schedule.steps, tokens=schedule.tokens, draft_depth=m.k)
    return result


def real_replication(inputs, payload_sha):
    """Two independent initializations and shuffles on the same generated English sample.

    This exercises the actual E1/E4 optimizer loop and comparator. Small synthetic
    scores are useful for validation of pairing, never for model selection.
    """
    import gc

    from pilot_v11_kora_v3_moe_freeze import train
    from v11_compare import compare
    from v11_models import Model

    tok, corpus, val, lengths = inputs
    subset = {
        domain: [doc[:256] for doc in docs if len(doc) >= 256][:4]
        for domain, docs in corpus.items()
    }
    rare, _ = data.rare_set(corpus)
    probe = evaluation.ValidationProbe(val, lengths, DEVICE, prefix=64, per_domain=3)
    corpus_sha = data.sha(b"".join(doc.tobytes() for docs in subset.values() for doc in docs))
    runs, order_hashes, init = [], [], {}
    for seed, pair in ((4829, (NAMES[1], NAMES[4])), (9059, (NAMES[4], NAMES[1]))):
        schedule = data.PackedSchedule(subset, 1, seed=seed)
        assert schedule.tokens == 3072 and schedule.steps == 3
        order_hashes.append(data.sha(schedule.y.tobytes()))
        meta = dict(
            seed=seed,
            models=list(pair),
            source_sha=payload_sha,
            cache_sha256=corpus_sha,
            tokenizer_sha=data.sha(tok.to_str().encode()),
            train_tokens=schedule.tokens,
            batch=1,
            compile=False,
            dispatch="auto",
            precision="FP32 CPU",
            clock="synchronized synthetic training",
            optimizer="NorMuon, CWD, balanced Nesterov and AdamW",
            mib=None,
            validation_probe=probe.identity,
            gpu=None,
            torch=str(torch.__version__),
            schedule_sha=schedule.sha256,
        )
        rows = {}
        for name in pair:
            torch.manual_seed(seed)
            m = Model(name)
            digest = data.sha(m.emb.weight.detach().numpy().tobytes())
            assert init.setdefault(seed, digest) == digest
            train_stats = train(m, schedule, DEVICE, False, probe=probe)
            assert all(math.isfinite(pt["objective"]) for pt in train_stats["history"])
            metrics = evaluation.natural(m, val, rare, lengths, DEVICE, 3, guard=False)
            rows[name] = dict(metrics, train=train_stats, synthetic=True)
            del m
            gc.collect()
        assert rows[pair[0]]["train"]["schedule_sha"] == rows[pair[1]]["train"]["schedule_sha"]
        runs.append((meta, rows))
    assert len(set(order_hashes)) == len(set(init.values())) == 2
    report = compare(runs)
    assert report["seeds"] == [4829, 9059]
    paired = report["comparisons"][NAMES[4] + "_minus_E1"]
    assert paired["across_seeds"]["full_mix_delta"]["seeds"] == 2
    assert math.isfinite(paired["across_seeds"]["full_mix_delta"]["sample_sd"])
    return dict(
        synthetic=True,
        device="cpu",
        updates=12,
        full_size=True,
        order_sha=order_hashes,
        initialization_sha={str(k): v for k, v in init.items()},
        comparison=report,
        runs=[dict(manifest=meta, results=rows) for meta, rows in runs],
    )
