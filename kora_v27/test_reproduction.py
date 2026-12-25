"""CPU-only regression tests for archive reuse. Uses real rows, never trains or opens a device."""

from __future__ import annotations

import contextlib
import copy
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

for key in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
    os.environ[key] = ""
os.environ["OMP_NUM_THREADS"] = "2"

import numpy as np
import torch

torch.set_num_threads(2)

import run_v26_rocm as wave10
import run_v27_rocm as wave11
import arena_run as ar
import v25_pilot
import v26_arms
import v27_arms

ROOT = Path(__file__).resolve().parents[1]
ARCHIVES = ROOT / "benchmarks/kora_v27_wave10_11"
BASE = "V26_J3"
WINNER = "V27_J3_D1_D2_D3_D4"


def fixture(pattern):
    return json.loads(next(ARCHIVES.glob(pattern)).read_text(encoding="utf-8"))


class ResumeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.w10 = fixture("wave10_256m*.json")
        cls.w11 = fixture("wave11_256m*.json")
        cls.smoke = fixture("wave11_smoke_*.json")
        domains = cls.w11["arms"][BASE]["natural"]["domains"]
        cls.counts = {k: np.asarray(v["by_document"])[:, 1::2] for k, v in domains.items()}
        cls.ids = {k: [f"{k}-{i}" for i in range(len(x))] for k, x in cls.counts.items()}

    def setUp(self):
        directory = tempfile.TemporaryDirectory(dir=ROOT)
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name)
        self.args = SimpleNamespace(arms=[BASE, WINNER], base_key=None, paired=True, import_base_from=None,
                                    seed=4829, mib=256, steps=None, benchmarks=True, out=self.path / "new",
                                    preflight=False, save_ckpts=False, log_every=200, cache_root=None)
        self.calls = []

    def loader(self, mib, seed, root):
        source = self.smoke if mib == 64 else self.w11
        s = SimpleNamespace(steps=source["steps_total"], tokens=source["tokens_total"],
                            sha256=source["schedule_sha"], valid=np.full(source["steps_total"], 12288))
        s.valid[-1] += s.tokens - int(s.valid.sum())
        return dict(sched=s, cache_digest=source["cache_digest"], meta=dict(tokenizer_sha=v26_arms.TOKENIZER_SHA),
                    validation_ids=self.ids)

    def simulate(self, token, bundle, *, seed, max_steps, **kwargs):
        self.calls.append(token)
        source = self.smoke if max_steps else self.w11 if self.version == "v27" else self.w10
        row = copy.deepcopy(source["arms"][token])
        row.update(seed=seed, token=token)
        return row

    def execute(self, version="v27", *, allow_device_stub=True):
        self.version = version
        resolver = v27_arms.resolve_v27_arm if version == "v27" else v26_arms.resolve_v26_arm
        log = io.StringIO()
        fail = None if allow_device_stub else AssertionError("device guard reached before input validation")
        with (patch.object(ar, "expected_bytes", return_value=self.counts),
              patch.object(ar.importlib.metadata, "version", return_value="fixture"),
              patch.object(ar.be, "training_guard", side_effect=fail),
              patch.object(ar.fast, "prepare_device", return_value={"device": "simulated"}),
              contextlib.redirect_stdout(log)):
            ar.run(self.args, version=version, resolve=resolver, loader=self.loader, train=self.simulate,
                   bootstrap=wave10.paired_bootstrap_vs_base,
                   erosion=wave11.erosion_metric if version == "v27" else None)
        return log.getvalue()

    def result(self):
        return json.loads((self.args.out / "results.json").read_text(encoding="utf-8"))

    def test_roundtrip_all_archived_keys_and_flags(self):
        total = 0
        for doc, resolve in ((self.w10, v26_arms.resolve_v26_arm), (fixture("wave10_64m*.json"), v26_arms.resolve_v26_arm),
                             (self.w11, v27_arms.resolve_v27_arm), (self.smoke, v27_arms.resolve_v27_arm)):
            for key, row in doc["arms"].items():
                expected = key, frozenset(row["flags"])
                self.assertEqual(resolve(key), expected)
                token = BASE if key == BASE else row["token"]
                self.assertEqual(resolve(token), expected)
                total += 1
        self.assertEqual(total, 68)

    def test_reuse_recomputes_bootstrap_and_erosion(self):
        self.assertIn("-0.00778 bootstrap wins=5000/5000", self.execute())
        record = self.result()
        record["bootstrap_vs_base"][WINNER] = {}
        record["erosion_vs_base"] = {}
        ar.save(self.args.out / "results.json", record)
        self.assertIn("SKIP verified", self.execute(allow_device_stub=False))
        self.assertEqual(self.calls, [BASE, WINNER])
        for field in ("bootstrap_vs_base", "erosion_vs_base"):
            self.assertEqual(self.result()[field][WINNER], self.w11[field][WINNER])

    def test_smoke_never_completes_full_schedule(self):
        self.args.arms = [BASE]
        self.args.paired = self.args.benchmarks = False
        self.args.mib, self.args.steps = 64, 25
        self.assertIn("SMOKE", self.execute())
        self.args.mib, self.args.steps = 256, None
        with self.assertRaisesRegex(ValueError, "mib"):
            self.execute(allow_device_stub=False)
        self.args.mib = 64
        with self.assertRaisesRegex(ValueError, "steps_requested|tokens_requested"):
            self.execute(allow_device_stub=False)
        self.assertEqual(self.result()["arms"][BASE]["steps"], 25)

    def test_missing_base_and_explicit_pair(self):
        self.args.arms, self.args.paired = [WINNER], False
        output = self.execute()
        self.assertIn("Mix=0.97862 (N/A)", output)
        self.assertNotIn("+0.00000", output)
        self.args.paired = True
        with self.assertRaisesRegex(ValueError, "requires"):
            self.execute(allow_device_stub=False)
        self.args.paired, self.args.base_key = False, BASE
        with self.assertRaisesRegex(ValueError, "requires"):
            self.execute(allow_device_stub=False)

    def test_seed_suffix_for_both_runners(self):
        for version, arms, expected in (("v26", ["V25_Base", BASE], "-0.00406"),
                                        ("v27", [BASE, WINNER], "-0.00778")):
            self.args.seed, self.args.arms = 9059, arms
            self.args.out = self.path / version
            self.assertIn(expected, self.execute(version))
            self.assertEqual(self.result()["base_key"], arms[0] + "_s9059")
            self.assertIn(arms[1] + "_s9059", self.result()["bootstrap_vs_base"])
            self.args.seed = 4829
            with self.assertRaisesRegex(ValueError, "seed"):
                self.execute(version, allow_device_stub=False)

    def test_historical_import_and_tamper(self):
        self.args.arms = [WINNER]
        self.args.import_base_from = next(ARCHIVES.glob("wave10_256m*.json"))
        self.assertIn("-0.00778", self.execute())
        self.assertEqual(self.calls, [WINNER])
        self.assertEqual(self.result()["imported_base"]["origin"], "archived-wave10")
        self.assertIn("SKIP verified", self.execute(allow_device_stub=False))
        self.args.import_base_from = self.path / "altered.json"
        bad = copy.deepcopy(self.w10)
        bad["arms"][BASE]["steps"] = 25
        ar.save(self.args.import_base_from, bad)
        with self.assertRaisesRegex(ValueError, "contract"):
            self.execute(allow_device_stub=False)
        ar.save(self.args.import_base_from, self.smoke)
        with self.assertRaisesRegex(ValueError, "mib"):
            self.execute(allow_device_stub=False)

    def test_current_import_and_contract_failures(self):
        self.args.arms = ["V25_Base", BASE]
        self.execute("v26")
        self.args.import_base_from = self.args.out / "results.json"
        self.args.out = self.path / "w11"
        self.args.arms = [WINNER]
        self.assertIn("-0.00778", self.execute())
        self.args.import_base_from = None
        original = self.result()
        for path, value in ((("cache_digest",), "bad"), (("schedule_sha",), "bad"),
                            (("contract", "source_sha256"), "bad"), (("contract", "engine"), {}),
                            (("contract", "validation_ids"), {}), (("contract", "benchmarks"), {}),
                            (("arms", BASE, "seed"), 9059), (("arms", BASE, "arm"), WINNER),
                            (("arms", WINNER, "steps"), 25), (("arms", WINNER, "total_steps"), 5),
                            (("arms", WINNER, "tokens"), 4), (("arms", WINNER, "flags"), []),
                            (("arms", WINNER, "token"), BASE), (("arms", WINNER, "benchmarks"), {}),
                            (("arms", WINNER, "probe_curve"), []), (("arms", WINNER, "natural", "document_ids"), {})):
            record = copy.deepcopy(original)
            parent = record
            for field in path[:-1]:
                parent = parent[field]
            parent[path[-1]] = value
            ar.save(self.args.out / "results.json", record)
            with self.subTest(path=path), self.assertRaises(ValueError):
                self.execute(allow_device_stub=False)

    def test_denominators_and_order_fail_closed(self):
        ref = copy.deepcopy(self.w11["arms"][BASE]["natural"])
        ref["document_ids"] = self.ids
        for change in ("all_bytes", "rare_bytes", "ids"):
            altered = copy.deepcopy(ref)
            if change == "ids":
                altered["document_ids"]["en"].reverse()
            else:
                altered["domains"]["en"]["by_document"][0][1 if change == "all_bytes" else 3] += 1
            with self.assertRaises(ValueError):
                wave10.paired_bootstrap_vs_base(ref, altered)
            with self.assertRaises(ValueError):
                v25_pilot.paired_bootstrap_vs_ref({"F0": ref, "candidate": altered}, "F0")

    def test_cache_missing_precedes_device(self):
        for loader in (lambda: wave10.load_arena_data(64, 4829, self.path), lambda: ar.fast.schedule(64, self.path)):
            with self.assertRaisesRegex(ValueError, r"current_256\.json.*--import-from.*cache_digest=.*schedule_sha="):
                loader()
        with self.assertRaisesRegex(ValueError, "tokenizer SHA-256"):
            v26_arms.build_kappa_table(Path(__file__))

    def test_guard_rejects_missing_qualification(self):
        with patch.object(ar.be, "WORK", self.path), self.assertRaisesRegex(ValueError, "hardware qualification"):
            ar.be.training_guard("Champion", "p3", 6)

    def test_wave9_preload_contract(self):
        nat = copy.deepcopy(self.w10["arms"]["V25_Base"]["natural"])
        contract = dict(seed=4829, steps=5368, tokens=65830590, schedule_sha=self.w10["schedule_sha"],
                        cache_digest=self.w10["cache_digest"], source_sha="fixture", benchmarks=[],
                        validation_ids=self.ids, turbo="pass2")
        row = dict(nat, token="F0", canonical=v25_pilot.v25_arms.resolve_arm("F0")[0], init_seed=4829,
                   run_contract=contract, document_ids=self.ids, benchmarks={},
                   train={k: contract[k] for k in ("steps", "tokens", "schedule_sha")})
        self.assertIn("F0", v25_pilot.validate_preload({"F0": row}, contract))
        for field in ("turbo", "validation_ids", "cache_digest", "source_sha"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                v25_pilot.validate_preload({"F0": row}, {**contract, field: "changed"})
        with self.assertRaises(ValueError):
            v25_pilot.validate_preload({"F0": {**row, "train": dict(row["train"], steps=25)}}, contract)

    def test_checkpoint_digest_is_required_for_reuse(self):
        self.execute()
        self.args.save_ckpts = True
        with self.assertRaisesRegex(ValueError, "Missing evaluation weights"):
            self.execute(allow_device_stub=False)

    def test_schedule_tail_and_snapshot_indices(self):
        from check_v27_cpu import check_snapshot_grid

        check_snapshot_grid()
        for steps in (1372, 5368, 343323):
            tail = range(int(0.85 * steps), steps + 1)
            raw = np.array([v25_pilot.schedule_factor_v25(i, steps) for i in tail])
            j3 = np.array([wave10.v26_optim.schedule_factor_v26(i, steps, {"j3"}) for i in tail])
            d3 = np.array([wave11.v27_optim.schedule_factor_v27(i, steps, {"d3"}) for i in tail])
            self.assertTrue(np.all(np.diff(j3) <= 0) and np.all(np.diff(d3) <= 0))
            self.assertLessEqual(float((d3 - raw).max()), 1e-14)
            self.assertAlmostEqual(j3[-1], 0.045)
            self.assertAlmostEqual(d3[-1], 0.020)
            if steps == 5368:
                self.assertEqual(tail[int((j3 - raw).argmax())], 4700)
                self.assertAlmostEqual(float((j3 - raw).max()), 0.0085220453, places=9)

    @torch.inference_mode()
    def test_cache_compaction_and_final_probabilities(self):
        from check_v27_cpu import outputs
        import v11_core

        model = v27_arms.build_v27_model(WINNER).eval()
        inputs = torch.randint(20, 300, (1, 1039), generator=torch.Generator().manual_seed(941))
        inputs[0, 0] = inputs[0, 960] = v11_core.BOS
        for dtype, size in ((torch.float32, 4), (torch.bfloat16, 2)):
            model.cache_dtype = dtype
            cache = model.make_cache()
            for chunk in (1, 13, 50, 960):
                start = cache.pos
                model.features(inputs[:, start:start + chunk], cache=cache, stable_decode=True)
            self.assertEqual((cache.pos, int(cache.start.item())), (1024, 960))
            self.assertEqual(cache.kv.nbytes, 12 * 2 * 4 * 64 * 1024 * size)
            self.assertEqual(cache.copy_kv.nbytes, 2 * 64 * 1024 * size)
            actual = outputs(model, inputs[:, 1024:], cache=cache)
            expected = outputs(model, inputs[:, 960:])
            self.assertEqual(cache.pos, 79)
            for x, y, limit in zip(actual, expected, (1e-4, 1e-4, 1e-6), strict=True):
                torch.testing.assert_close(x, y[:, -15:], rtol=0, atol=limit)
            self.assertTrue(torch.equal(actual[2].argmax(-1), expected[2][:, -15:].argmax(-1)))

    def tearDown(self):
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == "__main__":
    unittest.main(verbosity=2)
