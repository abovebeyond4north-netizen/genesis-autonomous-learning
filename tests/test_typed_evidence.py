"""Completed evidence only: no training, partial resume or executor changes."""
from contextlib import closing
import hashlib
import json
from pathlib import Path
import random
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from genesis import autodev as controller, checkpoint
from test_autodev import task, write_plan


class TypedEvidenceTests(unittest.TestCase):
    def test_captured_metadata_before_reconstruction(self):
        for mode in ("fresh", "bound", "legacy"):
            for field in ("valid", "seed", "budget", "use_macros", "python", "rng", "source"):
                with self.subTest(mode=mode, field=field), tempfile.TemporaryDirectory() as d:
                    self.check_case(Path(d), mode, field)

    def check_case(self, root, mode, field):
        plan, state, work = root / "plan", root / "state", root / "work"
        spec = task("one", 1, episodes=1, seed=1, attempts=1)
        write_plan(plan, [spec])
        path = work / "one.json"
        config = dict(seed=1, budget=40, use_macros=True)
        event = dict(episode=0, depth=1, solved_validation=False, final_accuracy=0,
                     evaluations=1, macro_uses=0, program=None)
        payload = dict(version=1, identity=checkpoint._identity(), config=config,
                       rng=list(random.Random(1).getstate()), events=[event])
        checkpoint._write(path, payload)
        result = checkpoint.run_checkpointed(path, 1, 1, 40, resume=True)
        if mode != "fresh":
            controller.run_plan(plan, state, work)
        if field in config:
            config[field] = {"seed": True, "budget": 40.0, "use_macros": 1}[field]
        elif field == "python":
            payload["identity"]["python"][0] = float(payload["identity"]["python"][0])
        elif field == "rng":
            payload["rng"][0] = 3.0
        elif field == "source":
            payload["identity"]["sources"]["checkpoint.py"] = "changed"
        checkpoint._write(path, payload)
        before = path.read_bytes()
        if mode != "fresh":
            with closing(sqlite3.connect(state)) as db, db:
                stored = json.loads(db.execute("SELECT result FROM tasks").fetchone()[0])
                stored["checkpoint_sha256"] = hashlib.sha256(before).hexdigest()
                if mode == "legacy":
                    stored = result
                row = controller._canonical(stored), controller._digest(stored)
                db.execute("UPDATE tasks SET result=?, result_sha256=?", row)
        with patch.object(checkpoint, "run_checkpointed", wraps=checkpoint.run_checkpointed) as replay:
            if mode == "fresh":
                with patch.object(controller, "_execute", return_value=result):
                    report = controller.run_plan(plan, state, work)
                self.assertEqual(report["counts"]["completed"], int(field == "valid"))
            elif field == "valid":
                report = controller.run_plan(plan, state, work)
                self.assertEqual(report["completed"], [])
                self.assertEqual(report["counts"]["completed"], 1)
            else:
                with self.assertRaisesRegex(ValueError, "Invalid completed receipt"):
                    controller.run_plan(plan, state, work)
            self.assertEqual(replay.called, field == "valid")
        self.assertEqual(path.read_bytes(), before)
        if mode != "fresh":
            with closing(sqlite3.connect(state)) as db:
                after = db.execute("SELECT result, result_sha256 FROM tasks").fetchone()
            if mode == "legacy" and field == "valid":
                self.assertEqual(json.loads(after[0])["schema"], controller.COMPLETION_SCHEMA)
            else:
                self.assertEqual(after, row)
