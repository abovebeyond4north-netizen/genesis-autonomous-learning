import json
from pathlib import Path
import unittest

from genesis import autodev, research_stopping as stopping


class ResearchStoppingTests(unittest.TestCase):
    def test_irreversible_stop_conditions(self):
        args = dict(acquisition_cost=100, acquisition_ceiling=300,
                    future_runs=4, next_pair_ceiling=100)
        self.assertEqual("acquire_next_pair", stopping.next_step([], **args)["action"])
        for delta in (-1, 0):
            self.assertEqual("nonpositive_observation_irreversible",
                             stopping.next_step([delta], **args)["reason"])
        self.assertEqual("repayment_impossible_under_frozen_rule",
                         stopping.next_step([25], **args)["reason"])
        self.assertEqual("acquire_next_pair", stopping.next_step([26], **args)["action"])
        self.assertEqual("evaluate_challenger", stopping.next_step([26, 30], **args)["action"])
        self.assertEqual("insufficient_remaining_acquisition_budget",
                         stopping.next_step([26], **{**args, "next_pair_ceiling": 201})["reason"])

    def test_stop_is_sound_for_all_bounded_continuations(self):
        from genesis.cost_aware import decide
        for first in range(-2, 5):
            for spent in range(0, 10):
                step = stopping.next_step([first], acquisition_cost=spent,
                    acquisition_ceiling=100, future_runs=2, next_pair_ceiling=10)
                if step["reason"] in ("nonpositive_observation_irreversible",
                                       "repayment_impossible_under_frozen_rule"):
                    for second in range(-2, 12):
                        for added in range(0, 5):
                            self.assertFalse(decide([first, second], acquisition_cost=spent+added,
                                acquisition_ceiling=100, future_runs=2)["use_challenger"])

    def test_frozen_retrospective_and_digest_binding(self):
        path = Path(__file__).resolve().parents[1] / "research/receipts/cost_aware_pilot_v1.json"
        receipt = json.loads(path.read_text())
        result = stopping.audit_frozen(receipt)
        self.assertEqual(1078, result["observed_actual_acquisition_cost"])
        self.assertEqual(510, result["counterfactual_prefix_cost"])
        self.assertEqual(568, result["counterfactual_avoided_candidate_evaluations"])
        self.assertEqual(41, result["prefixes"][0]["seed"])
        self.assertEqual("stop", result["prefixes"][0]["action"])
        self.assertEqual(1, len(result["prefixes"]))
        receipt["report"]["acquisition"][0]["utility_delta"] = 100
        receipt["sha256"] = autodev._digest(receipt["report"])
        with self.assertRaises(ValueError):
            stopping.audit_frozen(receipt)

    def test_invalid_inputs(self):
        args = dict(acquisition_cost=0, acquisition_ceiling=100,
                    future_runs=4, next_pair_ceiling=20)
        for changes in ({"required_seeds": 1}, {"next_pair_ceiling": 0},
                        {"acquisition_cost": 101}, {"future_runs": True}):
            with self.assertRaises(ValueError):
                stopping.next_step([], **{**args, **changes})


if __name__ == "__main__":
    unittest.main()
