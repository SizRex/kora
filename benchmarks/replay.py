"""Recompute historical BPB contrasts from the published per-document arrays, offline."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
WAVES = ROOT / "kora_v27_wave10_11"
MIX = {"en": 45, "cosmo": 30, "code": 25}
DRAWS = 5000
SEED = 4829
WINNER = "V27_J3_D1_D2_D3_D4"
REFERENCE = "V26_J3"
SWAP = "V27_J3_W1_D1_D2_D3_D4_D5"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(ok, label):
    if not ok:
        raise ValueError(f"Evidence mismatch: {label}")


def close(x, y, label):
    require(np.allclose(x, y, rtol=0, atol=2e-13), (label, x, y))


def resample(arms, omit=None, *, wave8=False):
    """Use one draw matrix per stratum for all arms, leaving Wiki outside Mix."""
    rng = np.random.default_rng(SEED)
    values = {}
    for domain in (*MIX, "wiki"):
        rows = np.array([a[domain] for a in arms.values()], dtype=np.float64)
        require(rows.ndim == 3 and rows.shape[2] == (2 if wave8 else 4), domain)
        require(np.isfinite(rows).all() and (rows >= 0).all() and (rows[:, :, 1] > 0).all(), domain)
        require((rows[:, :, 1::2] == rows[:1, :, 1::2]).all(), (domain, "unpaired denominators"))
        if omit:
            rows = np.delete(rows, omit[domain], axis=1)
        n = rows.shape[1]
        totals = [rows.sum(axis=1)[:, None, :]]
        for start in range(0, DRAWS, 125):
            indices = rng.integers(n, size=(min(125, DRAWS - start), n))
            totals.append(rows[:, indices, :].sum(axis=2))
        sums = np.concatenate(totals, axis=1)
        require((sums[:, :, 1::2] > 0).all(), "zero aggregate denominator")
        for i, key in enumerate(("bpb",) if wave8 else ("bpb", "rare_bpb")):
            values[domain, key] = sums[:, :, 2 * i] / sums[:, :, 2 * i + 1]
    return {name: {key: value[i] for key, value in values.items()} for i, name in enumerate(arms)}


def contrast(values, name, reference, metric="bpb", domain="weighted"):
    def delta(k):
        return values[name][k, metric] - values[reference][k, metric]

    if domain == "weighted":
        return sum(delta(k) * w / 100 for k, w in MIX.items())
    return delta(domain)


def compare(trials, expected, label):
    close(trials[0], expected["delta"], label)
    close(np.quantile(trials[1:], [0.025, 0.975]), expected["ci95"], label)
    require(expected.get("valid_draws", DRAWS) == DRAWS, label)
    if "p_better" in expected:
        close(np.mean(trials[1:] < 0), expected["p_better"], label)


def legacy():
    count = 0
    for path in sorted(ROOT.glob("*/by_document.json")):
        if path.parent.name == "kora_v2_local_256":
            continue
        data = load(path)
        doc = load(path.with_name("bootstrap.json"))
        summary = load(path.with_name("summary.json"))
        require(doc["seed"] == SEED and doc["draws"] == DRAWS, path)
        records = data["by_document"]
        require(set(records) == set(summary), path)
        values = resample(records)
        names = {name.split("_")[0]: name for name in records}
        for name, row in summary.items():
            mix = sum(values[name][domain, "bpb"][0] * w / 100 for domain, w in MIX.items())
            close(mix, row["weighted_bpb"], (path, name))
        for label, saved in doc["comparisons"].items():
            name, base = label.rsplit("_minus_", 1)
            for domain, metrics in saved.items():
                for metric, ci in metrics.items():
                    compare(contrast(values, name, names[base], metric, domain), ci, label)
                    count += 1
    require(count == 1200, count)
    print(f"PASS Waves 1-7: {count} paired document intervals")


def wave8():
    g4 = load(ROOT / "kora_v23/t0_validation.json")["T0_VanillaTransformer"]
    archived = {k: np.array(v["by_document"])[:, :2] for k, v in g4["domains"].items()}
    count = 0
    for mib in (64, 256):
        folder = ROOT / f"kora_v2_local_{mib}"
        if mib == 64:
            all_rows = {**load(folder / "f0_f4_results.json"), **load(folder / "t0_f5_f6_results.json")}
            rows = {k: v["domains"] for k, v in all_rows.items()}
            doc = load(folder / "t0_f5_f6_bootstrap.json")
            doc["comparisons"].update(load(folder / "f0_f4_bootstrap.json"))
        else:
            rows = load(folder / "by_document.json")
            doc = load(folder / "bootstrap.json")
        # These archives store nats. The older G4 comparison already uses bits.
        matrix = {name: {d: np.column_stack((np.array(v["per_doc_nats"]) / math.log(2), v["per_doc_bytes"]))
                         for d, v in domains.items()} for name, domains in rows.items()}
        values = resample({**matrix, "archive_T0": archived}, wave8=True)
        for label, ci in doc["comparisons"].items():
            name, base = label.rsplit("_minus_", 1)
            ref = base if base == "archive_T0" else doc["references"][base]["arm"]
            compare(contrast(values, name, ref), ci, label)
            count += 1
    require(count == 25, count)
    print(f"PASS Wave 8: {count} archived Mix intervals (including cross-budget diagnostics)")


def wave9():
    folder = ROOT / "kora_v25_dream"
    count = 0
    for stage in ("stage1_64m_24arms", "stage2b_256m_champion"):
        source = load(folder / f"{stage}_validation.json")
        arms = source["arms"]
        summary = load(folder / f"{stage}_summary.json")
        require(set(arms) == set(summary), stage)
        values = resample({k: v["by_document"] for k, v in arms.items()})
        for name, row in arms.items():
            meta = source["stages"][row["stage"]]
            train = row["train"]
            require((train["tokens"], train["steps"], train["schedule_sha"]) ==
                    (meta["train_tokens"], meta["steps"], meta["schedule_sha"]), name)
            close(train["tokens"] / train["seconds"], train["all_tok_s"], name)
            close(row["weighted_bpb"], summary[name]["mix_bpb"], name)
        for prefix in ([stage] if stage.startswith("stage1") else ["stage2a_256m", stage]):
            for name, ci in load(folder / f"{prefix}_bootstrap.json").items():
                require(ci["vs"] == "F0", name)
                compare(contrast(values, name, "F0"), ci, name)
                count += 1
    require(count == 31, count)
    print(f"PASS Wave 9: {count} Mix entries (Stage 2a also appears in 2b)")


def describe(values, name, base, label):
    delta = contrast(values, name, base)
    wiki = contrast(values, name, base, domain="wiki")
    lo, hi = np.quantile(delta[1:], [0.025, 0.975])
    wins = np.count_nonzero(delta[1:] < 0)
    print(f"{label}: Mix {delta[0]:+.8f} [{lo:+.8f}, {hi:+.8f}], wins {wins}/{DRAWS}, Wiki {wiki[0]:+.8f}")


def panels(doc):
    return {name: {d: r["by_document"] for d, r in row["natural"]["domains"].items()}
            for name, row in doc["arms"].items()}


def erosion(doc):
    base = {r["step"]: r["mix_bpb"] for r in doc["arms"][REFERENCE]["probe_curve"]}
    for key, record in doc["erosion_vs_base"].items():
        gap = {r["step"]: r["mix_bpb"] - base[r["step"]] for r in doc["arms"][key]["probe_curve"]}
        mid = np.mean([gap[i] for i in (2147, 2684, 3221, 3758)])
        late = np.mean([gap[i] for i in (3758, 4294, 4831, 5368)])
        require((round(mid, 5), round(late, 5), round(late - mid, 5), bool(late - mid <= 0.0005)) ==
                (record["mid_40_70_gap"], record["late_70_100_gap"], record["erosion"], record["pass_no_erosion"]), key)
        if key == WINNER:
            separate = np.mean([gap[i] for i in (4294, 4831, 5368)]) - mid
            print(f"Erosion: shared step 3758 {late - mid:+.8f}, disjoint {separate:+.8f}")


def latest():
    w10 = load(WAVES / "wave10_256m_12arms_results.json")
    w11 = load(WAVES / "wave11_256m_17arms_results.json")
    ids = load(WAVES / "validation_ids.json")
    require(w10["arms"][REFERENCE] == w11["arms"][REFERENCE], "transferred reference")
    require(w11["base_key"] == REFERENCE and w10["cache_digest"] == w11["cache_digest"] == ids["cache_digest"],
            "Wave 11 identity")
    count = 0
    for doc in (load(WAVES / "wave10_64m_20arms_results.json"), w10, w11):
        base = doc.get("base_key", "V25_Base")
        require(set(doc["bootstrap_vs_base"]) == set(doc["arms"]) - {base}, "comparison inventory")
        values = resample(panels(doc))
        for name, ci in doc["bootstrap_vs_base"].items():
            for domain in (*MIX, "wiki", "weighted"):
                for metric in ("bpb", "rare_bpb"):
                    saved = ci[f"mix_{metric}"] if domain == "weighted" else ci[domain][metric]
                    compare(contrast(values, name, base, metric, domain), saved, (name, domain, metric))
                    count += 1
    require(count == 460 and len(w11["erosion_vs_base"]) == 16, count)
    print(f"PASS Waves 10-11: {count} paired document intervals and win fractions")
    for x, y, label in ((WINNER, REFERENCE, "D1-D4 vs J3"), (SWAP, "D_Stack", "W1 with D1-D5"),
                        (WINNER, "V27_J3_D1_D2_D3", "D4 after D1-D3"),
                        ("D_Stack", WINNER, "D5 after D1-D4"),
                        ("V27_J3_D1_D2_D3", "V27_J3_D1_D3", "D2 after D1+D3")):
        describe(values, x, y, label)
    probe = ids["probe_indices"]
    rows = panels(w11)
    for k, docs in rows[WINNER].items():
        require(len(docs) == len(ids["ids"][k]) and probe[k] == [i * len(docs) // 8 for i in range(8)], k)
    without = resample({k: rows[k] for k in (WINNER, REFERENCE)}, probe)
    describe(without, WINNER, REFERENCE, "D1-D4 vs J3 excluding all 32 probe documents")
    erosion(w11)


def exact_mcnemar(wins, losses):
    n = wins + losses
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(wins, losses) + 1)) / (1 << n))


def item_tests():
    comparison = load(ROOT / "kora_150m_rlvr_comparison.json")
    evaluation = load(ROOT / "kora_150m_rlvr_eval.json")
    for task in ("human", "mbpp", "gsm8k"):
        row = comparison[task]["pass1"]
        n = evaluation[task]["n"]
        a, b = round(n * row["rlvr"]), round(n * row["sft"])
        require(a == evaluation[task]["passed"], task)
        # Feasible overlaps of two sets of correct answers with known marginals.
        p = [exact_mcnemar(a - shared, b - shared) for shared in range(max(0, a + b - n), min(a, b) + 1)]
        print(f"v1 {task} exact McNemar p bounds [{min(p):.8g}, {max(p):.8g}]")

    rows = load(WAVES / "wave11_256m_17arms_results.json")["arms"]
    for task in ("arc", "hella", "piqa", "lambada"):
        for metric in (("exact",) if task == "lambada" else ("acc", "acc_norm")):
            masks = []
            for name in (WINNER, REFERENCE):
                rec = rows[name]["benchmarks"][task]
                bits = rec["paired_correct"][metric]
                bits = bits if task == "lambada" else bits["mix"]
                require(set(bits) <= {"0", "1"} and len(bits) == rec["n"], (name, task, metric))
                close(bits.count("1") / len(bits), rec[metric], (name, task, metric))
                masks.append(bits)
            pairs = list(zip(*masks, strict=True))
            wins, losses = pairs.count(("1", "0")), pairs.count(("0", "1"))
            p = exact_mcnemar(wins, losses)
            print(f"Wave 11 {task} {metric}: {wins}/{losses} discordant wins/losses, "
                  f"two-sided p={p:.8f}, seven-test adjusted={min(1.0, 7 * p):.8f}")


def rocm():
    audit = load(WAVES / "audit_rocm_pass3.json")
    follow = audit["seed_followup_champion"]
    observations = []
    for model in ("F0", "Champion"):
        primary = audit["heldout_200"][model]
        cases = {str(SEED): primary["runs"]}
        if model == "Champion":
            cases.update(follow["runs"])
        for seed, pair in cases.items():
            rng = np.random.default_rng(SEED)
            require(all(pair[k]["steps"] == 200 and pair[k]["dropped"] == 0 for k in ("p2", "p3")), seed)
            trials = np.zeros(DRAWS + 1)
            for domain, weight in MIX.items():
                a, b = (np.array(pair[k]["heldout"]["domains"][domain]["by_document_nats_bytes_rare"])
                        for k in ("p2", "p3"))
                require(np.array_equal(a[:, 1::2], b[:, 1::2]), (model, seed, domain))
                ids = rng.integers(len(a), size=(DRAWS, len(a)))
                numerator, sizes = b[:, 0] - a[:, 0], a[:, 1]
                ratios = np.r_[numerator.sum() / sizes.sum(), numerator[ids].sum(1) / sizes[ids].sum(1)]
                trials += weight / 100 * ratios / math.log(2)
            expected = primary["p3_minus_p2"] if seed == str(SEED) else follow["comparisons"][seed]
            compare(trials, expected, (model, seed))
            if model == "Champion":
                observations.append(trials[0])
    require(len(observations) == 5, "Champion seed inventory")
    mean, sd = np.mean(observations), np.std(observations, ddof=1)
    close([mean, np.median(observations)], [follow["mean"], follow["median"]], "fixed-order seeds")
    half = 2.7764451051977987 * sd / math.sqrt(5)  # two-sided 95% Student t with 4 df
    print(f"PASS ROCm: 6 paired intervals. Champion mean {mean:+.8f}, SD {sd:.8f}, "
          f"illustrative t interval [{mean - half:+.8f}, {mean + half:+.8f}]")


if __name__ == "__main__":
    legacy()
    wave8()
    wave9()
    latest()
    rocm()
    item_tests()
