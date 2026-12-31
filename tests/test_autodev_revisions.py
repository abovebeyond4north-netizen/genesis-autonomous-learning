"""A partial restore must not replenish an exhausted task's attempts."""
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from genesis import autodev


def snapshot(state):
    with closing(sqlite3.connect(state)) as db:
        return (db.execute("SELECT * FROM tasks ORDER BY id").fetchall(),
                db.execute("SELECT * FROM plan_revisions ORDER BY sequence").fetchall(),
                db.execute("SELECT * FROM sqlite_sequence ORDER BY name").fetchall())


class RevisionTests(unittest.TestCase):
    def check_restore(self, limit, mode):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        plan, source, restored, work = (root / name for name in ("plan", "src", "dst", "work"))
        job = dict(id="job", priority=2, depends_on=[], blocked_reason=None,
                   operation="checkpoint_training", max_attempts=limit,
                   config=dict(episodes=1, seed=3, budget=1, use_macros=False))
        held = dict(job, id="held", blocked_reason="pending")

        def write(tasks):
            plan.write_text(json.dumps(dict(schema=autodev.PLAN_SCHEMA, tasks=tasks)))

        write([held] if mode == "append" else [held, job])
        with patch.object(autodev, "_execute", side_effect=RuntimeError("fixture")) as execute:
            if mode == "append":
                autodev.run_plan(plan, source, work)
                execute.assert_not_called()
            else:
                for attempt in range(1, limit + 1):
                    report = autodev.run_plan(plan, source, work)
                    self.assertEqual(report["terminal"], attempt == limit)
                self.assertEqual(execute.call_count, limit)
            execute.reset_mock()
            rows, revisions, _ = snapshot(source)
            with closing(autodev._connect(restored)) as db:
                db.executemany("INSERT INTO plan_revisions VALUES (?, ?)", revisions)
                db.executemany("INSERT INTO tasks VALUES (?,?,?,?,?,?,?,?,?)",
                               [r for r in rows if mode != "omit" or r[0] != "job"])
            write([job, held] if mode == "reorder" else [held, job])
            if mode == "omit":
                before = snapshot(restored)
                with self.assertRaisesRegex(ValueError, "Missing tasks for known plan revision"):
                    autodev.run_plan(plan, restored, work)
                execute.assert_not_called()
                self.assertEqual(before, snapshot(restored))
            else:
                report = autodev.run_plan(plan, restored, work)
                if mode == "append":
                    execute.assert_called_once_with(job, work)
                    self.assertEqual(report["terminal"], limit == 1)
                else:
                    execute.assert_not_called()
                    self.assertEqual(rows, snapshot(restored)[0])
            self.assertEqual([], list(work.iterdir()))

    def test_revision_recovery(self):
        for limit in (1, 2):
            for mode in ("omit", "intact", "append", "reorder"):
                with self.subTest(limit=limit, mode=mode):
                    self.check_restore(limit, mode)
