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
                 max_attempts=2 if name == "leaf" else 1, operation="checkpoint_training",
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

    def check_blocked_restore(self, *, after_sync):
        # Restore only completion data from a different, unblocked plan.
        with closing(sqlite3.connect(self.state)) as db:
            result, digest = db.execute(
                "SELECT result, result_sha256 FROM tasks WHERE id='b'"
            ).fetchone()
        plan = json.loads(self.plan.read_text())
        parent, child = plan["tasks"][1:3]
        parent["blocked_reason"] = "fixture pending"
        child["depends_on"] = ["b"]
        plan["tasks"] = [parent, child]
        self.plan.write_text(json.dumps(plan))
        self.state = self.state.with_name("blocked-ledger")
        source = self.work / "b.json"
        self.work = self.work.with_name("blocked-work")
        self.assertEqual([], self.execute())

        def restore():
            (self.work / "b.json").write_bytes(source.read_bytes())
            with closing(sqlite3.connect(self.state)) as db:
                db.execute("UPDATE tasks SET status='completed', attempts=1, "
                           "result=?, result_sha256=? WHERE id='b'", (result, digest))
                db.commit()
            return self.snapshot()

        sync = autodev._sync_plan
        before = None if after_sync else restore()

        def sync_then_restore(*args):
            nonlocal before
            sync(*args)
            if after_sync:
                before = restore()

        with patch.object(autodev, "_sync_plan", side_effect=sync_then_restore), \
                patch.object(autodev, "_execute", wraps=autodev._execute) as execute:
            with self.assertRaisesRegex(ValueError, "Blocked task marked completed: b"):
                self.execute()
            execute.assert_not_called()
        self.search.assert_not_called()
        self.assertEqual(before, self.snapshot())

    def test_blocked_completion_at_sync(self):
        self.check_blocked_restore(after_sync=False)

    def test_blocked_completion_before_selection(self):
        self.check_blocked_restore(after_sync=True)

    def check_blocked_attempt(self, attempts, *, after_sync):
        plan = json.loads(self.plan.read_text())
        plan["tasks"].append(dict(plan["tasks"][-1], id="held", depends_on=[],
                                  blocked_reason="fixture pending"))
        self.plan.write_text(json.dumps(plan))
        sync = autodev._sync_plan
        tasks, digest = autodev._read_plan(self.plan)
        with closing(autodev._connect(self.state)) as db:
            sync(db, tasks, digest, self.work)

        def restore():
            status = "queued" if attempts == 1 else "failed"
            with closing(sqlite3.connect(self.state)) as db:
                db.execute("UPDATE tasks SET attempts=?, status=?, last_error=? WHERE id='held'",
                           (attempts, status, "RuntimeError: fixture"))
                db.commit()
            return self.snapshot()

        before = None if after_sync else restore()

        def sync_then_restore(*args):
            nonlocal before
            sync(*args)
            if after_sync:
                before = restore()

        # Leaf is independently ready, so merely skipping held is insufficient.
        with patch.object(autodev, "_sync_plan", side_effect=sync_then_restore), \
                patch.object(autodev, "_execute", side_effect=RuntimeError("unexpected")) as execute:
            with self.assertRaisesRegex(ValueError, "Blocked task has attempts: held"):
                self.execute()
            execute.assert_not_called()
        self.assertEqual(before, self.snapshot())

    def test_blocked_retry_at_sync(self):
        self.check_blocked_attempt(1, after_sync=False)

    def test_blocked_retry_before_selection(self):
        self.check_blocked_attempt(1, after_sync=True)

    def test_blocked_terminal_at_sync(self):
        self.check_blocked_attempt(2, after_sync=False)

    def test_blocked_terminal_before_selection(self):
        self.check_blocked_attempt(2, after_sync=True)

    def fail_leaf(self, attempts):
        with patch.object(autodev, "_execute", side_effect=RuntimeError("fixture")):
            for attempt in range(1, attempts + 1):
                report = autodev.run_plan(self.plan, self.state, self.work)
                self.assertEqual(report["failed_task"], "leaf")
                self.assertEqual(report["terminal"], attempt == 2)

    def check_attempted_restore(self, attempts, *, after_sync):
        self.fail_leaf(attempts)
        sync = autodev._sync_plan

        def restore():
            self.restore_row("join", "queued")
            return self.snapshot()

        before = None if after_sync else restore()

        def sync_then_restore(*args):
            nonlocal before
            sync(*args)
            if after_sync:
                before = restore()

        with patch.object(autodev, "_sync_plan", side_effect=sync_then_restore), \
                patch.object(autodev, "_execute", wraps=autodev._execute) as execute:
            with self.assertRaisesRegex(ValueError, "Attempted task leaf has unmet prerequisite: join"):
                self.execute()
            execute.assert_not_called()
        self.search.assert_not_called()
        self.assertEqual(before, self.snapshot())

    def test_retry_at_sync(self):
        self.check_attempted_restore(1, after_sync=False)

    def test_retry_before_selection(self):
        self.check_attempted_restore(1, after_sync=True)

    def test_terminal_at_sync(self):
        self.check_attempted_restore(2, after_sync=False)

    def test_terminal_before_selection(self):
        self.check_attempted_restore(2, after_sync=True)

    def test_retry_with_completed_parent(self):
        self.fail_leaf(1)
        self.assertEqual(["leaf"], self.execute())
        self.assertEqual([], self.execute())
        self.search.assert_called_once()

    def test_terminal_with_completed_parent(self):
        self.fail_leaf(2)
        self.assertEqual([], self.execute())
        self.search.assert_not_called()

    def test_coherent_join_recovery(self):
        self.restore_row("join", "queued")
        files = self.snapshot()[2]
        self.assertEqual(["join"], self.execute())
        self.search.assert_not_called()
        self.assertEqual(files, self.snapshot()[2])
        self.assertEqual(["leaf"], self.execute())
        self.assertEqual([], self.execute())
        self.search.assert_called_once()
