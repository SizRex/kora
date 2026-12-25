"""Negative controls for the read-only figure verifier. All mutations stay in memory."""

import contextlib
import io
import unittest
from pathlib import Path
from unittest.mock import patch

import render_diagrams as diagrams


class DiagramTests(unittest.TestCase):
    def check(self, expected, *options):
        with (contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()),
              patch.object(Path, "write_text", side_effect=AssertionError("unexpected write")),
              patch.object(Path, "write_bytes", side_effect=AssertionError("unexpected write"))):
            self.assertEqual(diagrams.main(list(options) or ["--verify"]), expected)

    def test_verify_and_check_read_only(self):
        self.check(0)
        self.check(0, "--check")

    def test_wrong_ci_bound(self):
        for name in ("WAVE9_CI", "WAVE11_CI"):
            lo, hi = getattr(diagrams, name)
            with self.subTest(name=name), patch.object(diagrams, name, (lo, hi + 0.00001)):
                self.check(1)
                self.check(1, "--write")

    def test_swapped_bank_baseline(self):
        with patch.object(diagrams, "BANK_BASE", diagrams.WAVE11_WINNER):
            self.check(1)

    def test_swapped_j3_control(self):
        load = diagrams._load

        def replaced(path):
            result = load(path)
            if path.name.startswith("wave11_256"):
                result["base_key"] = "D_Stack"
            return result

        with patch.object(diagrams, "_load", replaced):
            self.check(1)

    def test_duplicate_unsorted_label_and_color(self):
        rows = diagrams.WAVE11_TORNADO
        key, label, category = rows[0]
        for replacement in ((rows[0],) * len(rows), (rows[1], rows[0], *rows[2:]),
                            ((key, "Swapped", category), *rows[1:]), ((key, label, "cf"), *rows[1:])):
            with self.subTest(first=replacement[0]), patch.object(diagrams, "WAVE11_TORNADO", replacement):
                self.check(1)

    def test_stale_svg_and_unexpected_file(self):
        read_bytes = Path.read_bytes

        def stale(path):
            return b"wrong" if path.name == "kora_v1_architecture_light.svg" else read_bytes(path)

        with patch.object(Path, "read_bytes", stale):
            self.check(1)
        files = list(diagrams.OUT.glob("*.svg"))
        with patch.object(Path, "glob", return_value=[*files, diagrams.OUT / "unexpected.svg"]):
            self.check(1)

    def test_v1_and_g4_data_substitution(self):
        with patch.dict(diagrams.V1_ARCH, total_params=1):
            self.check(1)
        with patch.dict(diagrams.V25_256, T0=diagrams.V27_LADDER["T0"]):
            self.check(1)
        with patch.dict(diagrams.V25_CURVES, F0=diagrams.V25_CURVES["H4"]):
            self.check(1)

    def test_bad_contrast(self):
        with patch.object(diagrams, "text_ink", return_value="#ffffff"):
            self.check(1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
