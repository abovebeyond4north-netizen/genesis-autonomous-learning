import json
import unittest

from genesis import autodev, cost_aware, cost_aware_pilot as pilot


class CostAwareTests(unittest.TestCase):
    def test_hurdle_and_negative_controls(self):
        args = dict(acquisition_cost=100, acquisition_ceiling=120, future_runs=4)
        self.assertTrue(cost_aware.decide([26, 30], **args)["use_challenger"])
        for deltas in ([], [100], [25, 30], [0, 100], [-1, 100]):
            with self.subTest(deltas=deltas):
                self.assertFalse(cost_aware.decide(deltas, **args)["use_challenger"])
        with self.assertRaises(ValueError):
            cost_aware.decide([100, 100], **{**args, "acquisition_cost": 121})
        for bad in (True, 0, -1):
            with self.assertRaises(ValueError):
                cost_aware.utility(2, 40, value_per_pass=bad)
        self.assertEqual(160, cost_aware.utility(2, 40, value_per_pass=100))

    def test_frozen_followup_accounting_and_seed_isolation(self):
        receipt = pilot.run(value_per_pass=100)
        r = receipt["report"]
        self.assertEqual(receipt["sha256"], autodev._digest(r))
        self.assertFalse(set(r["acquisition_seeds"]) & set(r["evaluation_seeds"]))
        self.assertEqual(list(pilot.EVALUATION_SEEDS), [row["seed"] for row in r["evaluation"]])
        self.assertEqual(2, len(r["acquisition"]))
        spent = sum(row["baseline"]["candidate_evaluations"] +
                    row["challenger"]["candidate_evaluations"] for row in r["acquisition"])
        self.assertLessEqual(spent, r["acquisition_ceiling"])
        self.assertEqual(spent, r["decision"]["acquisition_cost"])
        self.assertEqual(r["selected_utility_before_acquisition"] - spent -
                         r["baseline_utility"], r["net_incremental_utility"])
        expected = pilot.CHALLENGER if r["decision"]["use_challenger"] else pilot.BASELINE
        self.assertEqual(expected, r["selected_budget"])
        for row in r["evaluation"]:
            for key in ("baseline", "selected"):
                self.assertLessEqual(row[key]["candidate_evaluations"], r["evaluation_ceiling_per_arm"])
            if expected == pilot.BASELINE:
                self.assertEqual(row["baseline"], row["selected"])
        print("GENESIS_COST_AWARE_PILOT " + json.dumps(receipt, sort_keys=True), flush=True)


if __name__ == "__main__":
    unittest.main()
