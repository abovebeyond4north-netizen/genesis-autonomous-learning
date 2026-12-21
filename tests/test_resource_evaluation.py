import hashlib
import json
from pathlib import Path
import unittest

import genesis.resource_evaluation as evaluator


class ResourceEvaluationTests(unittest.TestCase):
    def test_frozen_equal_budget_graph_comparison(self):
        receipt = Path(__file__).parents[1] / "research" / "receipts" / "resource_graph_evaluation_v1.json"
        report = json.loads(receipt.read_text())
        self.assertEqual(report["evaluator_sha256"],
                         hashlib.sha256(Path(evaluator.__file__).read_bytes()).hexdigest())
        self.assertEqual(report["attempts_per_family_arm"], 1)
        self.assertEqual(report["evaluation_read_budget_per_family"], 3)
        self.assertEqual({arm: values["false_corroborations"]
                          for arm, values in report["arms"].items()},
                         {"seed_only": 0, "stateless_linked": 0,
                          "persisted_experience": 0})
        self.assertEqual(report["arms"]["seed_only"]["resolutions"], 0)
        self.assertEqual(report["arms"]["stateless_linked"]["resolutions"], 1)
        self.assertEqual(report["arms"]["persisted_experience"]["resolutions"], 2)

        cases = {(case["family"], case["arm"]): case for case in report["cases"]}
        self.assertTrue(cases[("noise_before_evidence", "persisted_experience")]["resolution"])
        self.assertTrue(cases[("noise_before_evidence", "stateless_linked")]["abstention"])
        self.assertEqual(cases[("unknown_link", "stateless_linked")]["blocked_links"],
                         [["a-index", "unknown"]])
        for family in ("mirror_origins", "conflicting_values", "changed_source",
                       "bounded_cycle"):
            for arm in ("seed_only", "stateless_linked", "persisted_experience"):
                self.assertTrue(cases[(family, arm)]["abstention"])
        self.assertTrue(cases[("bounded_cycle", "persisted_experience")]["frontier_remaining"])


if __name__ == "__main__":
    unittest.main()
