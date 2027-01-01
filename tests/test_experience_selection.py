import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from genesis import autodev, budget_outcome, checkpoint, experience_selection as selection


class ExperienceSelectionTests(unittest.TestCase):
    def events(self, root, solved=False):
        path = root / "events.jsonl"
        path.write_text("".join(json.dumps({"episode": i, "depth": 4,
            "solved_validation": solved, "evaluations": 10}) + "\n" for i in range(3)))
        return path

    def pilot(self, root, seed=3, high=20):
        root.mkdir()
        plan = root / "plan.json"
        tasks = []
        for name, budget in (("budget-control", 10), ("budget-increase", high)):
            tasks.append({"id": name, "priority": 10, "operation": "checkpoint_training",
                "depends_on": [], "blocked_reason": None, "max_attempts": 1,
                "config": {"episodes": 3, "seed": seed, "budget": budget, "use_macros": True}})
        plan.write_text(json.dumps({"schema": autodev.PLAN_SCHEMA, "tasks": tasks}))
        for task in tasks:
            cfg = task["config"]
            checkpoint.run_checkpointed(root / (task["id"] + ".json"), 3, seed, cfg["budget"])
        receipt = budget_outcome.retain(budget_outcome.analyze(plan, root), root)
        return (plan, root, receipt)

    def select(self, events, history, **kw):
        args = dict(observed_budget=10, candidate_budgets=[20, 30], episodes=3,
                    seed=8, max_evaluations=120)
        args.update(kw)
        return selection.select(events, history, **args)

    def test_rank_policy_replication_conflict_and_cost(self):
        rows = {20: {1: {"a": selection.WIN}, 2: {"b": selection.WIN}},
                30: {1: {"a": selection.LOSS}, 2: {"b": selection.LOSS}},
                40: {1: {"a": selection.WIN, "b": selection.LOSS}}}
        ranked = selection._rank(rows, [20, 30, 40, 50, 60], observed_budget=10,
                                 episodes=3, seed=8, max_evaluations=180)
        self.assertEqual([20, 50], [r["higher_budget"] for r in ranked if r["priority"] is not None])
        self.assertEqual({20: "replicated_favorable_observations",
                          30: "deprioritized_control_dominance", 40: "conflicting_history",
                          50: "unexplored", 60: "over_ceiling"},
                         {r["higher_budget"]: r["status"] for r in ranked})
        reused = selection._rank(rows, [20], observed_budget=10, episodes=3,
                                 seed=1, max_evaluations=180)
        self.assertEqual("already_observed_seed", reused[0]["status"])

    def test_real_history_duplicate_seed_and_read_only_selection(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            events = self.events(root)
            prior = self.pilot(root / "prior")
            with patch.object(checkpoint, "synthesize", side_effect=AssertionError("no training")):
                result = self.select(events, [prior, prior])
            rows = {r["higher_budget"]: r for r in result["ranked_candidates"]}
            self.assertEqual(1, rows[20]["distinct_historical_seeds"])
            self.assertEqual("unexplored", rows[30]["status"])
            self.assertEqual(30, result["selected_budget"])
            self.assertIsNotNone(result["proposal"]["proposed_plan"])
            self.assertEqual(result, self.select(events, [prior]))
            repeated = self.select(events, [prior], seed=3, candidate_budgets=[20])
            self.assertIsNone(repeated["selected_budget"])

    def test_changed_receipt_rejected_and_no_qualifying_gap(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            events = self.events(root, solved=True)
            self.assertIsNone(self.select(events, [])["selected_budget"])
            prior = self.pilot(root / "prior")
            receipt = json.loads(prior[2].read_text())
            receipt["report"]["comparison"] = "fabricated"
            receipt["sha256"] = autodev._digest(receipt["report"])
            prior[2].write_text(json.dumps(receipt))
            with self.assertRaisesRegex(ValueError, "does not match"):
                self.select(events, [prior])

    def test_incompatible_history_and_invalid_candidates(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            events = self.events(root)
            prior = self.pilot(root / "prior", high=40)
            result = self.select(events, [prior])
            self.assertEqual(1, result["ignored_history_count"])
            self.assertEqual(20, result["selected_budget"])
            self.assertIsNone(self.select(events, [], max_evaluations=89)["selected_budget"])
            for invalid in ([20, 20], [True], [10], []):
                with self.assertRaises(ValueError):
                    self.select(events, [], candidate_budgets=invalid)


if __name__ == "__main__":
    unittest.main()
