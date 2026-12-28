"""Completed evidence must respect the plan's macro setting."""
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from genesis import autodev, checkpoint


class MacroAccountingTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.plan, self.state, self.work = root / "plan", root / "ledger", root / "work"
        self.path = self.work / "a.json"
        # The second identical challenge can reuse the first two-op solution.
        challenge = SimpleNamespace(max_depth=2, examples=[(i, i + 2) for i in range(8)])
        judge = SimpleNamespace(validation_accuracy=lambda p: 1., final_accuracy=lambda p: 1.)
        self.enterContext(patch.object(checkpoint, "make_task", return_value=(challenge, judge)))
        self.enterContext(patch.object(checkpoint.Curriculum, "pick", return_value=2))

    def prepare(self, enabled=False, *, initial=2):
        config = dict(episodes=2, seed=0, budget=48, use_macros=enabled)
        task = dict(id="a", priority=1, operation="checkpoint_training", max_attempts=1,
                    depends_on=[], blocked_reason=None, config=config)
        self.plan.write_text(json.dumps(dict(schema=autodev.PLAN_SCHEMA, tasks=[task])))
        checkpoint.run_checkpointed(self.path, **dict(config, episodes=initial))
        events = checkpoint._read(self.path)["events"]
        self.assertEqual([0, int(enabled)][:initial], [e["macro_uses"] for e in events])

    def execute(self):
        return autodev.run_plan(self.plan, self.state, self.work)

    def inconsistent(self):
        payload = checkpoint._read(self.path)
        payload["events"][-1]["macro_uses"] = 1
        checkpoint._write(self.path, payload)
        return self.path.read_bytes()

    def check_integer_flag(self, enabled):
        self.prepare(enabled=enabled, initial=1)
        payload = checkpoint._read(self.path)
        payload["config"]["use_macros"] = int(enabled)
        self.check_invalid_prefix(payload)

    def test_float_python_major_cannot_resume(self):
        self.prepare(initial=1)
        payload = checkpoint._read(self.path)
        version = payload["identity"]["python"]
        version[0] = float(version[0])
        self.check_invalid_prefix(payload)

    def test_float_rng_version_cannot_resume(self):
        self.prepare(initial=1)
        payload = checkpoint._read(self.path)
        payload["rng"][0] = float(payload["rng"][0])
        self.check_invalid_prefix(payload)

    def check_invalid_prefix(self, payload):
        checkpoint._write(self.path, payload)
        before = self.path.read_bytes()
        with patch.object(checkpoint, "synthesize", wraps=checkpoint.synthesize) as search, \
                patch.object(checkpoint, "_write", wraps=checkpoint._write) as write:
            result = self.execute()
        with closing(sqlite3.connect(self.state)) as db:
            row = db.execute("SELECT status, attempts, result, result_sha256 FROM tasks").fetchone()
        self.assertEqual((0, 0, True, True), (
            search.call_count, write.call_count, before == self.path.read_bytes(), result["terminal"]))
        self.assertEqual(("failed", 1, None, None), row)

    def test_integer_zero_cannot_resume_disabled(self):
        self.check_integer_flag(False)

    def test_integer_one_cannot_resume_enabled(self):
        self.check_integer_flag(True)

    def test_inconsistent_prefix_stops_before_resume(self):
        self.prepare(initial=1)
        before = self.inconsistent()
        with patch.object(checkpoint, "synthesize", wraps=checkpoint.synthesize) as search, \
                patch.object(checkpoint, "_write", wraps=checkpoint._write) as write:
            self.assertTrue(self.execute()["terminal"])
            search.assert_not_called()
            write.assert_not_called()
        self.assertEqual(before, self.path.read_bytes())
        with closing(sqlite3.connect(self.state)) as db:
            self.assertEqual(("failed", 1, None, None), db.execute(
                "SELECT status, attempts, result, result_sha256 FROM tasks").fetchone())

    def test_clean_disabled_prefix_resumes(self):
        self.prepare(initial=1)
        self.assertEqual(1, self.execute()["counts"]["completed"])
        self.assertEqual([0, 0], [e["macro_uses"] for e in checkpoint._read(self.path)["events"]])

    def test_enabled_prefix_resumes_with_reuse(self):
        self.prepare(enabled=True, initial=1)
        self.assertEqual(1, self.execute()["counts"]["completed"])
        self.assertEqual([0, 1], [e["macro_uses"] for e in checkpoint._read(self.path)["events"]])

    def test_preloaded_disabled(self):
        self.prepare()
        before = self.inconsistent()
        self.assertEqual("a", self.execute()["failed_task"])
        with closing(sqlite3.connect(self.state)) as db:
            self.assertEqual(("failed", None, None), db.execute(
                "SELECT status, result, result_sha256 FROM tasks").fetchone())
        self.assertEqual(before, self.path.read_bytes())

    def test_legacy_disabled(self):
        self.prepare()
        raw = self.execute()["completed"][0]["result"]
        with closing(sqlite3.connect(self.state)) as db:
            db.execute("UPDATE tasks SET result=?, result_sha256=?",
                       (autodev._canonical(raw), autodev._digest(raw)))
            db.commit()
            row = db.execute("SELECT * FROM tasks").fetchone()
        before = self.inconsistent()
        with self.assertRaisesRegex(ValueError, "Invalid completed receipt: a"):
            self.execute()
        with closing(sqlite3.connect(self.state)) as db:
            self.assertEqual(row, db.execute("SELECT * FROM tasks").fetchone())
        self.assertEqual(before, self.path.read_bytes())

    def test_enabled_reuse_and_restart(self):
        self.prepare(enabled=True)
        self.assertEqual(1, self.execute()["counts"]["completed"])
        self.assertEqual([], self.execute()["completed"])
