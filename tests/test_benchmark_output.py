"""Regression checks for clean-start benchmark output and receipt preservation."""
import tempfile
import unittest
from pathlib import Path
from genesis.benchmark import paired_transfer, multi_seed_transfer


class BenchmarkOutputTests(unittest.TestCase):
    def test_existing_stdout_capture_is_compatible_and_replay_is_clean(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            out = root / "run"
            out.mkdir()
            stdout = out / "paired_stdout.json"
            stdout.write_text("", encoding="utf-8")
            a = paired_transfer(42, 100, 100, 300, out)
            self.assertEqual((a["adaptive_pass"], a["baseline_pass"],
                              a["adaptive_candidate_evaluations"],
                              a["baseline_candidate_evaluations"]),
                             (94, 86, 6006, 10972))
            self.assertEqual(stdout.read_text(encoding="utf-8"), "")
            self.assertEqual(a, paired_transfer(42, 100, 100, 300, root / "replay"))

    def test_reused_output_rejected_without_overwriting_receipts(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "run"
            paired_transfer(42, 20, 10, 100, out)
            before = {p.relative_to(out): p.read_bytes()
                      for p in out.rglob("*") if p.is_file()}
            with self.assertRaises(ValueError):
                paired_transfer(42, 20, 10, 100, out)
            self.assertEqual(before, {p.relative_to(out): p.read_bytes()
                                     for p in out.rglob("*") if p.is_file()})

    def test_partial_multiseed_output_rejected_before_first_seed(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            (out / "seed_101").mkdir()
            with self.assertRaises(ValueError):
                multi_seed_transfer(100, 2, 5, 5, 60, out)
            self.assertFalse((out / "seed_100").exists())

    def test_existing_summary_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            summary = out / "paired_summary.json"
            summary.write_text("preserve", encoding="utf-8")
            with self.assertRaises(ValueError):
                paired_transfer(42, 5, 5, 60, out)
            self.assertEqual(summary.read_text(encoding="utf-8"), "preserve")
            self.assertFalse((out / "adaptive_train").exists())

    def test_file_output_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "file"
            out.write_text("preserve", encoding="utf-8")
            with self.assertRaises(ValueError):
                paired_transfer(42, 5, 5, 60, out)
            self.assertEqual(out.read_text(encoding="utf-8"), "preserve")


if __name__ == "__main__":
    unittest.main()
