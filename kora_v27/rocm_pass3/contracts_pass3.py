"""CPU contract checks for the exact F0 and c1+h2+h3+h5+n2+n4+g3 arms."""

from __future__ import annotations

import argparse
import ast
import gc

import torch

import arena_cache
import rocm_fast_pass3 as f
import rocm_optim_pass3 as opt
from rocm_kernels_pass3 import ROOT, WORK, baseline, check, dump, sha


def contract(name):
    model, optimizer = f.model_and_optimizer(name, "cpu")
    params = dict(model.named_parameters())
    owners = {id(p): g for g in optimizer.param_groups for p in g["params"]}
    check(len(owners) == len(params) == sum(len(g["params"]) for g in optimizer.param_groups), "ownership")
    check(all(id(p) in owners and p.dtype == torch.float32 for p in params.values()), "FP32 masters")
    plan = opt.MuonPlan(optimizer.muon)
    expected = [[8, 512, 2304], [16, 512, 1152], [204, 512, 576]]
    expected.extend([[12, 256, 512], [144, 64, 512]] if name == "F0" else [[17, 256, 512], [171, 64, 512]])
    check(plan.shapes() == sorted(expected), "five buckets")
    stored = sum(p.numel() for p in params.values())
    active = stored - sum(10 * 2 * layer.experts.up[0].numel() for layer in model.layers if layer.experts)
    check((stored, active) == (103823888, 56637968), "E4 size")
    check(sum(len(layer.experts.up) for layer in model.layers if layer.experts) == 96, "all expert matrices")
    real = sum(m * n for entries in plan.batches.values() for _, _, _, _, m, n in entries)
    check(real == sum(p.numel() for p, g in plan.items), "logical coverage")
    result = dict(
        name=name,
        flags=sorted(model.v25_flags),
        parameters=stored,
        active=active,
        muon=plan.shapes(),
        muon_physical=len(plan.items),
        polar_elements=real,
        optimizer_groups={
            n: [g["group"], g["mult"], g["weight_decay"]] for n, p in params.items() for g in [owners[id(p)]]
        },
    )
    if name == "Champion":
        extra = [
            n for n, p in params.items() if not n.startswith("layers.") and owners[id(p)]["group"] == "muon"
        ]
        check(len(extra) == 11, "H2 matrices")
        check(model.has_backout and model.has_skiphash and model.has_dual_copy, "architecture")
        check([tuple(t.weight.shape) for t in model.memory.tables] == [(262144, 16)] * 2, "N2 layout")
        check(tuple(model.pointer.qn_w.shape) == (2, 32), "N4 layout")
        check(
            all(
                (r.identity_logit.item(), r.value_logits[0].item()) == (torch.tensor(2.2).item(), -1.5)
                for r in model.depth.values()
            ),
            "H5 depth",
        )
        check(
            all((r.gate.bias.item() == torch.tensor(-0.3).item()) for r in model.semantic.values()),
            "H5 gates",
        )
        for group, mult, number in (("canon", 10.0, 24), ("control", 8.0, 52)):
            found = [p for p in params.values() if owners[id(p)]["group"] == group]
            check(
                len(found) == number
                and all(owners[id(p)]["mult"] == mult and owners[id(p)]["weight_decay"] == 0 for p in found),
                group,
            )
        ramp = {}
        for progress in (0.0, 0.8, 0.9, 1.0):
            f.arms.set_reg_anneal(model, progress)
            vals = [float(v) for v in (model.anchor_buf, model.memory.drop_buf, model.pointer.drop_buf)]
            level = {0.0: 0.0, 0.8: 0.0, 0.9: 0.5, 1.0: 1.0}[progress]
            ref = [0.08 - 0.07 * level, 0.15 * (1.0 - level), 0.10 * (1.0 - level)]
            check(max(abs(x - y) for x, y in zip(vals, ref)) < 1.0e-7, "H3 annealing")
            ramp[str(progress)] = vals
        result.update(anneal_anchor_engram_pointer=ramp, trimem=extra)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    arena_cache.add_cache_argument(parser)
    args = parser.parse_args()
    torch.set_num_threads(2)
    st = f.schedule(cache_root=args.cache_root)
    old = baseline()
    checks = dict(
        baseline=old,
        runtime=dict(schedule=st.sha256, tokens=st.tokens, steps=st.steps, generation=st.cache_digest),
    )
    for name in f.MODELS:
        checks[name] = contract(name)
        print(name, checks[name]["muon"])
        gc.collect()
    checks["syntax"] = {}
    for path in ROOT.glob("*pass3.py"):
        ast.parse(path.read_text(encoding="utf-8"))
        checks["syntax"][path.name] = sha(path.read_bytes())
    checks["dream"] = {
        p.name: sha(p.read_bytes()) for p in (f.DREAM / "v25_arms.py", f.DREAM / "v25_optim.py")
    }
    dump(WORK / "contracts.json", checks)


if __name__ == "__main__":
    main()
