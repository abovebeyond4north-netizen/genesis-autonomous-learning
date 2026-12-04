import unittest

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


if __name__ == "__main__":
    unittest.main()
