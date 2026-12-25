"""Assemble the full local audit. No GPU initialization or benchmark reruns."""

from __future__ import annotations

import json
import statistics

from bench_rocm_pass3 import now, provenance, summary, verified_control
from rocm_kernels_pass3 import (
    ABI,
    ROOT,
    WMMA,
    WORK,
    baseline,
    build_id,
    check,
    dump,
    engine_hash,
    inspect_object,
    qualified_path,
    sha,
)
from status_pass3 import windows_status

MODELS = ("F0", "Champion")


def read(key):
    return json.loads((WORK / (key + ".json")).read_text(encoding="utf-8"))


def both(key):
    return {name: read(key.format(name)) for name in MODELS}


def compact(row):
    return {k: row[k] for k in ("loss_abs", "norm_abs")} | {
        k: {key: v for key, v in row[k].items() if key != "per_tensor_max_rel_cos"}
        for k in ("grad", "logits", "weights", "optimizer")
    }


def pairs(series, joint=False):
    check(series["completed"] and series["engine_hash"] == engine_hash(), "stale timed test")
    check(series["source"] == provenance(), "changed training sources")
    records = series["runs"]
    check(len(records) == (6 if joint else 12), "repeat count")
    for row in records:
        check(
            row["tokens"] == 196608
            and row["steps"] == 20
            and row["warmup"] == 4
            and len(row["metrics"]) == 20
            and row["assignments"] == 3932160
            and row["dropped"] == 0
            and row["all_finite"]
            and row["phase_barriers"]
            and row["micro_batch"] == (12 if joint else 6)
            and abs(row["tok_s"] * row["ms_step"] - 12288000.0) < 1.0e-5
            and row["reserved_gib"] < 13.5
            and row["pdh"]["peak_shared_mib"] < 1024.0,
            ("invalid benchmark", row["model"], row["preset"]),
        )
        if row["model"] == "F0" and row["preset"] == "p2":
            check(row["previous_pass2_trajectory"], "F0 P2 drift")
    cells = summary(records)
    for name in MODELS:
        for preset in ("p3",) if joint else ("p2", "p3"):
            key = f"{name}_B{12 if joint else 6}_{preset}"
            row = cells[key]
            check(
                row["n"] == 3
                and row["model_hashes_equal"]
                and row["optimizer_hashes_equal"]
                and row["loss_norm_routes_equal"],
                ("repeatability", key),
            )
            calls = [r for r in records if r["model"] == name and r["preset"] == preset]
            check(
                {r["repeat"] for r in calls} == {1, 2, 3} and len({r["pid"] for r in calls}) == 3,
                ("independent processes", key),
            )
            row["loss_20"] = row["loss_last"]
            row["grad_norm_20"] = row["grad_norm_last"]
            row["state_sha256"] = calls[0]["state_sha256"]
            row["optimizer_sha256"] = calls[0]["optimizer_sha256"]
            row["max_step_ms_after_warmup"] = max(max(r["wall_ms"][4:]) for r in calls)
    return cells


def reject_bad_metadata():
    # Deliberately pass wrong *host* expectations to the CPU ELF inspector.
    # No modified source, object or launch is created.
    results = {}
    for problem, expectation in (
        ("short_arguments", ("PP", 256)),
        ("pointer_instead_of_int", ("P" * 11, 256)),
        ("oversize_workgroup", (ABI["copy_forward"][0], 1024)),
    ):
        changed = {**ABI, "copy_forward": expectation}
        try:
            inspect_object(qualified_path(), changed, WMMA)
        except ValueError:
            results[problem] = True
        else:
            raise RuntimeError(f"mismatched metadata accepted: {problem}")
    try:
        inspect_object(qualified_path(), ABI, WMMA - {"gqa_forward"})
    except ValueError:
        results["unexpected_wmma"] = True
    else:
        raise RuntimeError("unexpected WMMA was not detected")
    return results


def main():
    before = baseline()
    contracts = read("contracts")
    obj = inspect_object(qualified_path(), ABI, WMMA)
    obj.update(build_id=build_id(), source_sha256=sha((ROOT / "rocm_ops_pass3.hip").read_bytes()))
    engine = engine_hash()
    verified = read("qualified")
    check(
        engine == verified["engine_hash"] and obj["build_id"] == verified["build_id"], "qualification stale"
    )
    paired = read("paired")
    joint = read("paired_b12")
    cells = pairs(paired)
    cells.update(pairs(joint, True))
    controls = both("trajectory_{}")
    equality = both("batch_{}_p3")
    reverse = both("replay_{}")
    joint_check = both("joint_{}")
    followup = read("stability_Champion")
    check(
        followup["complete"]
        and followup["engine_hash"] == engine
        and followup["seeds"] == [4829, 4830, 4831, 4832, 4833],
        "missing seed verification",
    )
    for seed, pair in followup["runs"].items():
        check(
            set(pair) == {"p2", "p3"}
            and all(pair["p2"][k] == pair["p3"][k] for k in ("initial_model", "initial_rng", "final_rng"))
            and all(r["all_finite"] and r["steps"] == 200 and r["dropped"] == 0 for r in pair.values()),
            ("extra run", seed),
        )
    leakage = both("leak_{}")
    quality = both("quality_{}")
    smoke = read("smoke_256")
    check(smoke["mib"] == 256 and smoke["steps"] == 5368 and len(smoke["models"]) == 2, "smoke cache")
    guards = {str(b): both("guard_{}_" + str(b) + "_all") for b in (2, 6, 12)}
    components = {str(b): read(f"components_{b}") for b in (2, 6, 12)}
    kernel_max = {}
    aten_max = {}
    for b in guards:
        check(components[b]["engine_hash"] == engine, "component mismatch")
        for model in MODELS:
            test = guards[b][model]
            check(
                test["engine_hash"] == engine
                and test["binary"] == obj["sha256"]
                and test["canary"]["exact_bf16_layout"],
                "guard code mismatch",
            )
            allruns = [*test["runs"].values(), components[b]["runs"][model]]
            if b == "12":
                allruns.extend((equality[model]["B6A2"], equality[model]["B12A1"]))
                allruns.extend((reverse[model], smoke["models"][model]["padded_update_after_two_steps"]))
            for row in allruns:
                for k, spec in row["hip"].items():
                    kernel_max[k] = max(kernel_max.get(k, 0.0), spec["max_ms"])
                for k, spec in row["aten"].items():
                    aten_max[k] = max(aten_max.get(k, 0.0), spec["max_wait_ms"])
    check(max(kernel_max.values()) < 50 and max(aten_max.values()) < 50, "guard wait")
    check(set(ABI) <= set(kernel_max), ("kernel coverage", set(ABI) - set(kernel_max)))
    results = {}
    for model in MODELS:
        a, b, j = (cells[f"{model}_{x}"] for x in ("B6_p2", "B6_p3", "B12_p3"))
        parity = controls[model]
        eq = equality[model]
        check(
            parity["engine_hash"] == eq["engine_hash"] == engine and all(eq["hash_equal"].values()),
            ("one-step batch parity", model),
        )
        check(
            joint_check[model]["full_hashes_1_20_equal"]
            and joint_check[model]["all_20_equal"]
            and joint_check[model]["engine_hash"] == engine,
            "joint B12 final hash mismatch",
        )
        check(
            parity["strict"]["all_20_loss_norm_routes_equal"] and parity["strict"]["full_hashes_1_20_equal"],
            "eager/strict trajectory",
        )
        check(
            smoke["models"][model]["replay_exact"]
            and smoke["models"][model]["contract"]["build"] == build_id(),
            "checkpoint test",
        )
        check(
            leakage[model]["engine_hash"] == engine and quality[model]["engine_hash"] == engine,
            "verification code changed",
        )
        check(
            reverse[model]["reproduced_p3"]
            and reverse[model]["engine_hash"] == engine
            and reverse[model]["fp64"]["cosine"] > 0.99
            and all(h["signed"]["cosine"] > 0.999 and h["loss_abs"] < 1.0e-5 for h in reverse[model]["head"]),
            "reverse replay did not pass",
        )
        check(
            all(
                run["steps"] == 200
                and run["step_20_match"]
                and run["all_finite"]
                and run["dropped"] == 0
                and sum(d["docs"] for d in run["heldout"]["domains"].values()) == 399
                for run in quality[model]["runs"].values()
            ),
            "invalid sustained test",
        )
        errors = {
            k: max(max(rec[k].values()) for rec in leakage[model].values() if isinstance(rec, dict))
            for k in ("future", "cross_bos")
        }
        check(max(errors.values()) == 0.0, "leakage")
        p3 = next(r for r in paired["runs"] if r["model"] == model and r["preset"] == "p3")
        check(
            all(
                (r["loss"], r["norm"], r["counts"])
                == (q["loss"], q["grad_norm_before_clip"], q["count_sha256"])
                for r, q in zip(parity["p3"]["steps"], p3["metrics"], strict=True)
            ),
            "timed trajectory mismatch",
        )
        check(
            all(
                r["state_sha256"] == p3["state_sha256"]
                and r["optimizer_sha256"] == p3["optimizer_sha256"]
                and r["metrics"] == p3["metrics"]
                for r in joint["runs"]
                if r["model"] == model
            ),
            "B12 training drift",
        )
        per_pair = []
        for i in range(1, 4):
            group = {r["preset"]: r for r in paired["runs"] if r["model"] == model and r["repeat"] == i}
            per_pair.append(100 * (group["p3"]["tok_s"] / group["p2"]["tok_s"] - 1))
        results[model] = dict(
            pass2=a,
            pass3=b,
            pass3_b12=j,
            rate_gain_percent=100 * (b["tok_s"] / a["tok_s"] - 1),
            paired_gains_percent=per_pair,
            median_paired_gain_percent=statistics.median(per_pair),
            b12_vs_b6_percent=100 * (j["tok_s"] / b["tok_s"] - 1),
            b12_20_hash_equal=True,
            meets_65000=b["tok_s"] >= 65000.0,
            allocated_reduction_gib=a["allocated_gib"] - b["allocated_gib"],
            strict_1=compact(parity["strict"]["snapshots"]["1"]["vs_eager"]),
            strict_20=compact(parity["strict"]["snapshots"]["20"]["vs_eager"]),
            fast_1=compact(parity["p3"]["snapshots"]["1"]["vs_eager"]),
            fast_20_independent=compact(parity["p3"]["snapshots"]["20"]["vs_eager"]),
            fast_20_same_initial_state=compact(parity["p3_from_eager_step19"]["snapshots"]["20"]["vs_eager"]),
            fast_20_from_pass3_step19=compact(reverse[model]["p3_state_step20"]),
            fast_max_loss_abs_20=parity["p3"]["max_loss_delta"],
            independent_gradient_cosine_below_zero=parity["p3"]["snapshots"]["20"]["vs_eager"]["grad"][
                "cosine"
            ]
            < 0,
            leakage_max=errors,
            quality_at_200=quality[model]["p3_minus_p2"],
        )
    cli = read("short")
    check(
        cli["contract"]["model"] == "Champion"
        and cli["state"] == cells["Champion_B6_p3"]["state_sha256"]
        and cli["optimizer"] == cells["Champion_B6_p3"]["optimizer_sha256"],
        "CLI failed to reproduce the benchmark",
    )
    strict_timing = read("strict_timing")
    check(
        strict_timing["completed"]
        and strict_timing["engine_hash"] == engine
        and len(strict_timing["runs"]) == 2,
        "missing strict runtime check",
    )
    for r in strict_timing["runs"]:
        check(
            r["preset"] == "strict"
            and all(
                (v["loss"], v["grad_norm_before_clip"], v["count_sha256"])
                == (e["loss"], e["norm"], e["counts"])
                for v, e in zip(r["metrics"], controls[r["model"]]["eager"]["steps"], strict=True)
            ),
            "strict runner mismatch",
        )
    check(verified.get("control_sha256") == verified_control(), "F0 trajectory was not qualified")
    ramp = read("b12_ramp")
    check(ramp["completed"] and ramp["engine_hash"] == engine and len(ramp["runs"]) == 2
          and {r["model"] for r in ramp["runs"]} == set(MODELS)
          and all(r["steps"] == 5 and r["micro_batch"] == 12 and r["b6_primed"] for r in ramp["runs"]),
          "missing B12 priming control")
    windows = windows_status(verified["start"])
    check(not windows["lab_processes"], ("remaining lab workers", windows["lab_processes"]))
    diagnostic = {}
    for key in (
        "profile_p2",
        "ab_copy",
        "ab_optimizer",
        "ab_gqa",
        "ab_trunk",
        "ab_semantic",
        "ab_router",
        "ab_gate",
        "ab_depth",
        "ab_b12_gate",
        "component_costs",
        "tune_F0",
        "tune_Champion",
        "gates",
        "phase_Champion_b6",
        "gqa_5303ab14",
        "gqa_64ee7833",
        "gqa_5e17cdaa",
        "gqa_a0ed9138",
        "gqa_ba9d0cb5",
        "optimizer_diagnostic",
        "diag_baseline",
    ):
        if (WORK / (key + ".json")).is_file():
            diagnostic[key] = read(key)
    files = {p.name: sha(p.read_bytes()) for p in sorted(ROOT.glob("*pass3.py"))}
    files["rocm_ops_pass3.hip"] = obj["source_sha256"]
    report = dict(
        schema="kora.rocm.pass3/1",
        start_utc=verified["start"],
        finish_utc=now(),
        summary=results,
        local_only=True,
        cloud_compute_units=0,
        device=paired["runs"][0]["device"],
        models={m: contracts[m] for m in MODELS},
        protocol=dict(
            seed=4829,
            cache=contracts["runtime"],
            mib=64,
            batch=12,
            context=1024,
            tokens_per_update=12288,
            repeats=3,
            real_updates=20,
            warmup=[1, 4],
            timed=[5, 20],
            timed_tokens=196608,
            summary="median rate and latency, maximum memory",
            optimizer="NorMuon + BalancedNesterov + AdamW, synchronized phase boundaries",
            order="Rotate model and preset order each round. Independent serial processes.",
            baseline="Trajectory-checked P2 F0. Champion uses G3 bridge, differentiable N4 lift, Dream ownership and H3 schedule in an external P2 adapter.",
            fast="BF16 autocast with FP32 masters. Free choices throughout timed runs. Not bitwise eager.",
            strict="P3 native hashing and ReLU square with the strict P2 reduction and projection path.",
            conditional="Additional eager replay fixes discrete addresses only. Unconditional and same-checkpoint comparisons are reported separately.",
            joint="B12 A1, one graph and backward. Physical parameter gradients reduced in two canonical six-sequence stripes. No timing of unmatched P2 B12.",
        ),
        integrity=dict(
            p2_source_verified=before,
            pass3_sources=files,
            dream_sources=contracts["dream"],
            engine_hash=engine,
            p2_f0_trajectory_verified=True,
        ),
        safety=dict(
            windows=windows,
            qualification=verified,
            rejected_cpu_metadata=reject_bad_metadata(),
            code_object=obj,
            bounds=read("static")["bounds"],
            max_hip_ms=max(kernel_max.values()),
            max_new_hip_ms=max(kernel_max[k] for k in ABI),
            hip_max_ms_by_kernel=kernel_max,
            max_aten_wait_ms=max(aten_max.values()),
            aten_max_ms_by_op=aten_max,
            ceiling_ms=50,
            phase_barriers=True,
            hip_event_polling=False,
            max_other_compute_engine_percent=max(
                r["pdh"]["max_other_compute_engine_percent"] for s in (paired, joint) for r in s["runs"]
            ),
        ),
        paired=paired,
        strict_timing_one_run=strict_timing,
        training_cli=cli,
        b12=joint,
        b12_priming=ramp,
        b12_full_hashes_step_1_20=joint_check,
        seed_followup_champion=followup,
        batch_parity=equality,
        strict_and_fast_vs_eager=controls,
        eager_on_pass3_checkpoint=reverse,
        leakage=leakage,
        single_updates=guards,
        components=components,
        checkpoint_and_tail=smoke,
        heldout_200=quality,
        development_only=diagnostic,
        limitations=[
            "Only strict mode reproduced the eager trajectory bitwise. Pass 3 speed measurements use the fast numerical path.",
            "At step 20, independent F0 trajectories had opposite signed components in the CopyDoc gate. Compare both common-state replays and the head-only VJPs before interpreting this as a local derivative error.",
            "The original P2 loader has no complete Champion runner. Its comparison uses a compatibility bridge outside the original training path.",
            "The B12 priming check uses five updates per model. A single B12 forward/backward retains six-lane reduction boundaries for reproducibility.",
            "The primary sustained run covers 200 updates with one seed. Confidence intervals resample paired documents only. The extra Champion runs vary initialization and dropout with data order fixed.",
            "Per-kernel times are fenced diagnostics. ATen times report the blocking wait after the operator returned.",
        ],
        development_findings=[
            "Unordered long FP32 key and depth reductions in an early B12 control changed low bits. Deterministic PyTorch algorithms were enabled on the eager and strict B12 controls.",
            "The first unrestricted B12 graph changed semantic routing and did not qualify for timing. The released graph passed a separate full-gradient and state hash test.",
            "The initial FP32 inference packing policy was sensitive to other tokens changing physical expert ranks. Fixed per-token row positions passed both isolation tests.",
            "A shortcut for semantic ties disagreed with PyTorch in an early fixture. The final small-slice tie order passed the zero, repeated-score, random and actual fixtures.",
        ],
    )
    dump(ROOT / "audit_rocm_pass3.json", report)
    for model, r in results.items():
        print(model, "P2", r["pass2"]["tok_s"], "P3", r["pass3"]["tok_s"], "gain", r["rate_gain_percent"])
    print("Maximum native wait", report["safety"]["max_hip_ms"], "ms")


if __name__ == "__main__":
    main()
