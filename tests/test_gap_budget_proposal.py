import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from genesis import autodev, gap_budget_proposal, plan_audit


class GapBudgetProposalTests(unittest.TestCase):
    def write(self, root, events):
        path = root / "events.jsonl"
        path.write_text("".join(json.dumps(e) + "\n" for e in events))
        return path

    def events(self):
        return [{"episode": i, "depth": d, "solved_validation": ok,
                 "evaluations": n, "final_accuracy": 1.0}
                for i, (d, ok, n) in enumerate([
                    (4, False, 20), (4, False, 20), (3, False, 10),
                    (4, True, 20), (2, False, 20)])]

    def propose(self, path, **kw):
        args = dict(observed_budget=20, higher_budget=40, episodes=5,
                    seed=71, max_evaluations=300)
        args.update(kw)
        return gap_budget_proposal.propose(path, **args)

    def test_valid_proposal_preflight_and_no_execution(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = self.write(root, self.events())
            with patch.object(autodev, "run_checkpointed", side_effect=AssertionError("no training")):
                result = self.propose(path)
            self.assertEqual([4], [g["depth"] for g in result["qualifying_gaps"]])
            self.assertEqual(300, result["required_candidate_evaluations"])
            self.assertEqual(["events.jsonl"], [p.name for p in root.iterdir()])
            plan = root / "plan.json"
            plan.write_text(json.dumps(result["proposed_plan"]))
            audit = plan_audit.audit_plan(plan, max_evaluations=300)
            self.assertTrue(audit["within_ceiling"])
            self.assertEqual(300, audit["reachable_retry_ceiling"])
            tasks, _ = autodev._read_plan(plan)
            self.assertEqual([20, 40], [t["config"]["budget"] for t in tasks])
            self.assertEqual([71, 71], [t["config"]["seed"] for t in tasks])

    def test_holdout_changes_do_not_change_proposal(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            events = self.events()
            before = self.propose(self.write(root, events))
            for e in events:
                e["final_accuracy"] = 0.0
                e["program"] = ["untrusted"]
            self.assertEqual(before, self.propose(self.write(root, events)))

    def test_abstention_at_ceiling_and_no_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.write(Path(directory), self.events())
            self.assertIsNone(self.propose(path, max_evaluations=299)["proposed_plan"])
            self.assertIsNone(self.propose(path, min_failures=3)["proposed_plan"])

    def test_reject_malformed_events_and_parameters(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for changes in ({"episode": 99}, {"depth": True}, {"evaluations": 21},
                            {"solved_validation": 1}):
                events = self.events()
                events[0].update(changes)
                with self.assertRaises(ValueError):
                    self.propose(self.write(root, events))
            path = self.write(root, self.events())
            for changes in ({"higher_budget": 20}, {"observed_budget": False},
                            {"episodes": 0}, {"max_evaluations": 0}):
                with self.assertRaises(ValueError):
                    self.propose(path, **changes)


if __name__ == "__main__":
    unittest.main()
