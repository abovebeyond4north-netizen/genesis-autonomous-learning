"""Opt-in recovery reporting must not change persisted completion evidence."""
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from contextlib import closing
from types import SimpleNamespace
from unittest.mock import patch

from genesis import autodev, checkpoint


class ProgressTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.plan = self.root / "plan.json"
        self.work = self.root / "work"
        self.state = self.root / "state"
        self.tasks = [
            dict(id=name, priority=i, depends_on=deps, blocked_reason=None,
                 operation="checkpoint_training", max_attempts=1,
                 config=dict(seed=i, budget=i, episodes=2, use_macros=True))
            for i, (name, deps) in enumerate([("a", []), ("b", ["a"])], 1)
        ]
        self.plan.write_text(json.dumps(dict(schema=autodev.PLAN_SCHEMA, tasks=self.tasks)))
        judge = SimpleNamespace(validation_accuracy=lambda p: 0, final_accuracy=lambda p: 0)
        self.enterContext(patch.object(checkpoint, "make_task", return_value=(None, judge)))
        self.search = self.enterContext(patch.object(
            checkpoint, "synthesize",
            return_value=SimpleNamespace(program=None, evaluated=1, macro_uses=0),
        ))

    def run_batch(self, **kwargs):
        return autodev.run_plan(self.plan, self.state, self.work, max_tasks=2, **kwargs)

    def rows(self):
        with closing(sqlite3.connect(self.state)) as db:
            return db.execute("SELECT status, attempts, result, result_sha256 FROM tasks ORDER BY id").fetchall()

    def test_complete_then_fresh_and_cli_recovery(self):
        checkpoint.run_checkpointed(self.work / "a.json", 2, 1, 1)
        self.search.reset_mock()
        report = self.run_batch(report_progress=True)
        first, second = report["completed"]
        self.assertEqual(["a", "b"], [first["id"], second["id"]])
        self.assertEqual(dict(checkpoint_present=True, prior_episodes=2, new_episodes=0),
                         first.pop("progress"))
        self.assertEqual(dict(checkpoint_present=False, prior_episodes=0, new_episodes=2),
                         second.pop("progress"))
        self.assertEqual([2, 2], [call.args[2] for call in self.search.call_args_list])
        rows = self.rows()
        self.assertEqual([], self.run_batch(report_progress=True)["completed"])
        self.assertEqual(2, self.search.call_count)
        self.state = self.root / "default"
        self.assertEqual(report, self.run_batch())
        self.assertEqual(rows, self.rows())
        output = subprocess.check_output([
            sys.executable, "-m", "genesis.autodev", "--plan", str(self.plan),
            "--state", str(self.root / "cli"), "--workdir", str(self.work),
            "--report-progress",
        ], timeout=15)
        self.assertEqual(0, json.loads(output)["completed"][0]["progress"]["new_episodes"])

    def test_partial_then_invalid(self):
        checkpoint.run_checkpointed(self.work / "a.json", 1, 1, 1)
        path = self.work / "b.json"
        checkpoint.run_checkpointed(path, 1, 2, 2)
        payload = checkpoint._read(path)
        payload["events"][0]["episode"] = 7
        checkpoint._write(path, payload)
        self.search.reset_mock()
        report = self.run_batch(report_progress=True)
        item, = report["completed"]
        self.assertEqual(dict(checkpoint_present=True, prior_episodes=1, new_episodes=1),
                         item["progress"])
        self.assertEqual("b", report["failed_task"])
        self.assertEqual(("failed", 1, None, None), self.rows()[1])
        self.assertEqual(1, self.search.call_count)

    def test_typed_prefix_mismatch_rejected(self):
        result = checkpoint.run_checkpointed(self.work / "a.json", 2, 1, 1)
        prior = checkpoint._read(self.work / "a.json")["events"][:1]
        prior[0]["episode"] = False  # compares equal to integer zero in Python
        with self.assertRaisesRegex(ValueError, "Invalid completed checkpoint"):
            autodev._checkpoint_evidence(self.tasks[0], self.work, result, prior_events=prior)
