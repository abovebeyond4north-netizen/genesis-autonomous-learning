import unittest
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from genesis.memory_cascade import study


class MemoryCascadeTests(unittest.TestCase):
    def test_paired_masking_is_deterministic_and_read_only(self):
        a = study(start_seed=600, runs=2, train_tasks=4, eval_tasks=5, budget=80)
        b = study(start_seed=600, runs=2, train_tasks=4, eval_tasks=5, budget=80)
        self.assertEqual(a["classification"], b["classification"])
        self.assertEqual(a["phase2_full_vs_masked"], b["phase2_full_vs_masked"])
        for trial in a["trials"]:
            phase = trial["phases"][1]
            for panel in ("fresh", "retention"):
                self.assertEqual(phase["persistent"][panel]["task_digest"],
                                 phase["access_masked"][panel]["task_digest"])
            self.assertGreaterEqual(phase["preserved_skills"], 0)

    def test_bounds(self):
        for kwargs in ({"runs": 0}, {"runs": 11}, {"start_seed": -1}, {"budget": 301}):
            with self.assertRaises(ValueError):
                study(**kwargs)

    def test_machine_readable_receipt_is_complete_and_no_clobber(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "receipt.json"
            result = study(runs=1, train_tasks=2, eval_tasks=3, budget=30,
                           output=path)
            receipt = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(receipt, result)
            self.assertEqual(receipt["protocol"], "memory-effect-cascade-v1")
            self.assertEqual(len(receipt["trials"]), 1)
            with self.assertRaises(FileExistsError):
                study(runs=1, train_tasks=2, eval_tasks=3, budget=30,
                      output=path)


if __name__ == "__main__":
    unittest.main()
