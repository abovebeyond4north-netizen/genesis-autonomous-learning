import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from genesis import autodev, budget_outcome, checkpoint


class BudgetOutcomeTests(unittest.TestCase):
    def setup_pilot(self, root):
        plan = root / "plan.json"
        tasks = []
        for name, budget in (("budget-control", 10), ("budget-increase", 20)):
            tasks.append({"id": name, "priority": 10, "operation": "checkpoint_training",
                          "depends_on": [], "blocked_reason": None, "max_attempts": 1,
                          "config": {"episodes": 5, "seed": 71, "budget": budget, "use_macros": True}})
        plan.write_text(json.dumps({"schema": autodev.PLAN_SCHEMA, "tasks": tasks}))
        work = root / "work"
        work.mkdir()
        for task in tasks:
            cfg = task["config"]
            checkpoint.run_checkpointed(work / (task["id"] + ".json"),
                cfg["episodes"], cfg["seed"], cfg["budget"])
        return plan, work

    def test_real_checkpoint_analysis_is_read_only_and_reproducible(self):
        with tempfile.TemporaryDirectory() as directory:
            plan, work = self.setup_pilot(Path(directory))
            before = {p.name: p.read_bytes() for p in work.iterdir()}
            with patch.object(checkpoint, "synthesize", side_effect=AssertionError("no training")):
                receipt = budget_outcome.analyze(plan, work)
                self.assertEqual(receipt, budget_outcome.analyze(plan, work))
            report = receipt["report"]
            self.assertEqual(autodev._digest(report), receipt["sha256"])
            for name, key in (("budget-control", "control"), ("budget-increase", "higher_budget")):
                events = json.loads(before[name + ".json"])["payload"]["events"]
                self.assertEqual(sum(e["solved_validation"] for e in events), report[key]["validation_passes"])
                self.assertEqual(sum(e["evaluations"] for e in events), report[key]["candidate_evaluations"])
            self.assertEqual(before, {p.name: p.read_bytes() for p in work.iterdir()})

    def test_holdout_changes_do_not_change_comparison(self):
        with tempfile.TemporaryDirectory() as directory:
            plan, work = self.setup_pilot(Path(directory))
            before = budget_outcome.analyze(plan, work)["report"]
            path = work / "budget-control.json"
            payload = checkpoint._read(path)
            for event in payload["events"]:
                event["final_accuracy"] = 1 - event["final_accuracy"]
            checkpoint._write(path, payload)
            after = budget_outcome.analyze(plan, work)["report"]
            self.assertNotEqual(before["control"]["checkpoint_sha256"], after["control"]["checkpoint_sha256"])
            before["control"].pop("checkpoint_sha256")
            after["control"].pop("checkpoint_sha256")
            self.assertEqual(before, after)

    def test_incomplete_mismatched_and_corrupt_checkpoint_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            plan, work = self.setup_pilot(Path(directory))
            path = work / "budget-increase.json"
            original = path.read_bytes()
            for mutation in ("incomplete", "seed", "invalid_count", "corrupt"):
                path.write_bytes(original)
                payload = checkpoint._read(path)
                if mutation == "incomplete":
                    payload["events"].pop()
                elif mutation == "seed":
                    payload["config"]["seed"] += 1
                elif mutation == "invalid_count":
                    payload["events"][0]["evaluations"] = 21
                if mutation == "corrupt":
                    path.write_bytes(b"{}")
                else:
                    checkpoint._write(path, payload)
                with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                    budget_outcome.analyze(plan, work)

    def test_receipt_retention_idempotent_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            plan, work = self.setup_pilot(root)
            receipt = budget_outcome.analyze(plan, work)
            out = root / "receipts"
            out.mkdir()
            path = budget_outcome.retain(receipt, out)
            self.assertEqual(path, budget_outcome.retain(receipt, out))
            self.assertEqual(receipt, json.loads(path.read_text()))
            self.assertEqual([path], list(out.iterdir()))
            path.write_text("changed")
            with self.assertRaisesRegex(ValueError, "content mismatch"):
                budget_outcome.retain(receipt, out)
            self.assertEqual("changed", path.read_text())
            self.assertEqual([path], list(out.iterdir()))


if __name__ == "__main__":
    unittest.main()
