"""Controller recovery after a partial ledger restore."""
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from genesis import autodev, checkpoint


class AncestorTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.plan = root / "plan"
        self.state = root / "ledger"
        self.work = root / "work"
        edges = [("a", []), ("b", []), ("join", ["a", "b"]), ("leaf", ["join"])]
        tasks = [
            dict(id=name, depends_on=deps, priority=i, blocked_reason=None,
                 max_attempts=1, operation="checkpoint_training",
                 config=dict(seed=i, episodes=1, budget=1, use_macros=True))
            for i, (name, deps) in enumerate(edges, 1)
        ]
        self.plan.write_text(json.dumps(dict(schema=autodev.PLAN_SCHEMA, tasks=tasks)))
        judge = SimpleNamespace(validation_accuracy=lambda p: 0, final_accuracy=lambda p: 0)
        self.enterContext(patch.object(checkpoint, "make_task", return_value=(None, judge)))
        self.search = self.enterContext(patch.object(
            checkpoint, "synthesize",
            return_value=SimpleNamespace(program=None, evaluated=1, macro_uses=0),
        ))
        self.assertEqual(["b", "a", "join"], self.execute(3))
        self.search.reset_mock()

    def execute(self, limit=1):
        report = autodev.run_plan(self.plan, self.state, self.work, max_tasks=limit)
        return [item["id"] for item in report["completed"]]

    def restore_row(self, name, status):
        with closing(sqlite3.connect(self.state)) as db:
            db.execute("UPDATE tasks SET status=?, attempts=?, result=NULL, "
                       "result_sha256=NULL WHERE id=?", (status, int(status == "failed"), name))
            db.commit()

    def snapshot(self):
        with closing(sqlite3.connect(self.state)) as db:
            rows = db.execute("SELECT * FROM tasks ORDER BY id").fetchall()
            revisions = db.execute("SELECT * FROM plan_revisions ORDER BY sequence").fetchall()
        return rows, revisions, {p.name: p.read_bytes() for p in self.work.iterdir()}

    def check_inconsistent(self, status):
        self.restore_row("b", status)
        before = self.snapshot()
        with patch.object(autodev, "_execute", wraps=autodev._execute) as execute:
            with self.assertRaisesRegex(ValueError, "Completed task join has unmet prerequisite: b"):
                self.execute()
            execute.assert_not_called()
        self.search.assert_not_called()
        self.assertEqual(before, self.snapshot())

    def test_queued_second_parent(self):
        self.check_inconsistent("queued")

    def test_failed_second_parent(self):
        self.check_inconsistent("failed")

    def test_coherent_join_recovery(self):
        self.restore_row("join", "queued")
        files = self.snapshot()[2]
        self.assertEqual(["join"], self.execute())
        self.search.assert_not_called()
        self.assertEqual(files, self.snapshot()[2])
        self.assertEqual(["leaf"], self.execute())
        self.assertEqual([], self.execute())
        self.search.assert_called_once()
