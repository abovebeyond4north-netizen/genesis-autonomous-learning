import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from genesis import autodev, plan_audit


def task(name, *, deps=(), blocked=None, episodes=3, budget=10, attempts=2, priority=1, seed=0):
    return {
        "id": name, "priority": priority, "operation": "checkpoint_training",
        "depends_on": list(deps), "blocked_reason": blocked, "max_attempts": attempts,
        "config": {"episodes": episodes, "budget": budget, "seed": seed, "use_macros": True},
    }


class PlanAuditTests(unittest.TestCase):
    def write(self, root, tasks):
        path = root / "plan.json"
        path.write_text(json.dumps({"schema": autodev.PLAN_SCHEMA, "tasks": tasks}))
        return path

    def test_bounds_blocked_transitive_and_duplicates(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = self.write(root, [
                task("blocked", blocked="external approval"),
                task("descendant", deps=("blocked",)),
                task("deep", deps=("descendant",)),
                task("a", priority=4),
                task("b", deps=("a",)),
                task("c", seed=9, attempts=1),
            ])
            with patch.object(autodev, "run_checkpointed", side_effect=AssertionError("no training")):
                result = plan_audit.audit_plan(path, max_evaluations=150)
            self.assertEqual(330, result["all_tasks_retry_ceiling"])
            self.assertEqual(150, result["reachable_retry_ceiling"])
            self.assertEqual(180, result["blocked_retry_ceiling"])
            self.assertTrue(result["within_ceiling"])
            self.assertEqual(["a", "c"], result["ready_tasks"])
            self.assertEqual([["a", "b"]], result["identical_reachable_config_groups"])
            rows = {row["id"]: row for row in result["tasks"]}
            self.assertEqual(["blocked"], rows["deep"]["blocked_roots"])
            self.assertEqual("waiting", rows["b"]["status"])
            self.assertEqual(["plan.json"], sorted(p.name for p in root.iterdir()))

    def test_strict_budget_boundary_and_repeatability(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.write(Path(directory), [task("one")])
            self.assertTrue(plan_audit.audit_plan(path, max_evaluations=60)["within_ceiling"])
            a = plan_audit.audit_plan(path, max_evaluations=59)
            self.assertFalse(a["within_ceiling"])
            self.assertEqual(a, plan_audit.audit_plan(path, max_evaluations=59))
            for invalid in (False, 0, -1, 1.5, 10**12 + 1):
                with self.subTest(invalid=invalid):
                    with self.assertRaises(ValueError):
                        plan_audit.audit_plan(path, max_evaluations=invalid)

    def test_multiple_blocked_roots_and_all_blocked(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.write(Path(directory), [
                task("a", blocked="a"), task("b", blocked="b"),
                task("c", deps=("a", "b"), blocked="c"),
            ])
            result = plan_audit.audit_plan(path, max_evaluations=1)
            self.assertTrue(result["within_ceiling"])
            self.assertEqual(0, result["reachable_retry_ceiling"])
            self.assertEqual([], result["ready_tasks"])
            self.assertEqual(["a", "b", "c"], result["tasks"][-1]["blocked_roots"])

    def test_invalid_plan_and_cli_exit_code(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = self.write(root, [task("a", deps=("b",)), task("b", deps=("a",))])
            with self.assertRaisesRegex(ValueError, "cycle"):
                plan_audit.audit_plan(path, max_evaluations=100)
            path = self.write(root, [task("a")])
            for limit, expected in ((60, 0), (59, 2)):
                completed = subprocess.run(
                    [sys.executable, "-m", "genesis.plan_audit", "--plan", str(path),
                     "--max-evaluations", str(limit)],
                    capture_output=True, text=True, timeout=10, check=False,
                )
                self.assertEqual(expected, completed.returncode, completed.stderr)
                self.assertEqual(expected == 0, json.loads(completed.stdout)["within_ceiling"])
            self.assertEqual(["plan.json"], sorted(p.name for p in root.iterdir()))


if __name__ == "__main__":
    unittest.main()
