import json
import unittest

from genesis import autodev, experience_pilot as pilot


class ExperiencePilotTests(unittest.TestCase):
    def test_frozen_end_to_end_comparison(self):
        receipt = pilot.run()
        report = receipt["report"]
        self.assertEqual(autodev._digest(report), receipt["sha256"])
        seeds = [set(report[key]) for key in ("history_seeds", "evaluation_seeds")]
        self.assertFalse(seeds[0] & seeds[1])
        self.assertNotIn(report["development_seed"], seeds[0] | seeds[1])
        self.assertEqual(len(pilot.CANDIDATES) * len(pilot.HISTORY_SEEDS), len(report["history"]))
        self.assertEqual(list(pilot.EVALUATION_SEEDS), [row["seed"] for row in report["evaluation"]])
        self.assertGreater(report["totals"]["cold"]["completed"], 0)
        for name, total in report["totals"].items():
            self.assertEqual(len(pilot.EVALUATION_SEEDS), total["completed"] + total["abstained"])
            self.assertEqual(total["evaluation_candidate_evaluations"] +
                             total["acquisition_candidate_evaluations"] +
                             report["shared_development_evaluations"],
                             total["total_candidate_evaluations_including_shared_development"])
            for row in report["evaluation"]:
                arm = row[name]
                self.assertLessEqual(arm["candidate_evaluations"], pilot.CEILING)
                if not arm["abstained"]:
                    self.assertIn(arm["selected_budget"], pilot.CANDIDATES)
                    self.assertLessEqual(arm["higher_budget_validation_passes"], pilot.EPISODES)
        self.assertEqual(0, report["totals"]["cold"]["acquisition_candidate_evaluations"])
        self.assertEqual(sum(row["candidate_evaluations"] for row in report["history"]),
                         report["totals"]["warm"]["acquisition_candidate_evaluations"])
        self.assertEqual(report["comparable_seed_count"],
                         report["warm_wins"] + report["cold_wins"] + report["ties"])
        # Publish the measured receipt in existing CI logs, not a fabricated result.
        print("GENESIS_EXPERIENCE_PILOT " + json.dumps(receipt, sort_keys=True), flush=True)

    def test_repeatability(self):
        self.assertEqual(pilot.run(), pilot.run())


if __name__ == "__main__":
    unittest.main()
