"""Exact-checkout replay of the frozen exploratory fresh-start study."""
import tempfile
import unittest
from pathlib import Path

from genesis.benchmark import multi_seed_transfer


# Frozen before repository replay: research/FRESH_BENCHMARK_OUTPUT.md.
EXPECTED = (
    (100, 97, 81, 4501, 12204),
    (101, 88, 72, 6428, 14101),
    (102, 97, 79, 4194, 10718),
    (103, 94, 78, 4823, 12228),
    (104, 96, 77, 3642, 12153),
    (105, 85, 76, 7707, 12424),
    (106, 94, 73, 5187, 14287),
    (107, 98, 79, 3377, 10702),
    (108, 97, 78, 4383, 12148),
    (109, 97, 77, 3443, 10773),
    (110, 96, 81, 4476, 10466),
    (111, 95, 73, 4262, 12610),
    (112, 97, 79, 4007, 10786),
    (113, 97, 88, 4492, 9008),
    (114, 93, 88, 4404, 9312),
    (115, 94, 75, 5078, 12798),
    (116, 97, 78, 3717, 11640),
    (117, 93, 82, 4841, 10767),
    (118, 92, 75, 5456, 12578),
    (119, 87, 80, 6187, 10848),
)


class FrozenReplayTests(unittest.TestCase):
    def test_twenty_seed_fresh_start_replication(self):
        with tempfile.TemporaryDirectory() as d:
            result = multi_seed_transfer(100, 20, 100, 100, 300, Path(d) / "replay")
            actual = tuple((row["seed"], row["adaptive_pass"], row["baseline_pass"],
                            row["adaptive_candidate_evaluations"],
                            row["baseline_candidate_evaluations"])
                           for row in result["per_seed"])
            self.assertEqual(len(actual), len(EXPECTED))
            for expected, observed in zip(EXPECTED, actual):
                with self.subTest(seed=expected[0]):
                    self.assertEqual(observed, expected)
            self.assertEqual(result["mean_pass_rate_delta"], 0.1575)
            self.assertEqual(result["mean_relative_evaluation_saving"], 0.5916)
            self.assertTrue((Path(d) / "replay" / "multi_seed_summary.json").is_file())


if __name__ == "__main__":
    unittest.main()
