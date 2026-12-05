import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest

from genesis.resource_discovery import Discovery
from genesis.resource_discovery import digest


class DiscoveryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.put("a-index", {}, ["b-noise", "x-guide", "y-check", "unapproved", "a-index"])
        self.put("b-noise", {}, [])
        self.put("x-guide", {"calibration": 42}, [])
        self.put("y-check", {"calibration": 42}, [])
        self.register({"a-index": "navigation", "b-noise": "noise", "x-guide": "manual", "y-check": "lab"})

    def register(self, entries):
        def entry(name, origin):
            data = json.loads((self.root / (name + ".json")).read_text())
            return {"origin": origin, "file": name + ".json", "sha256": digest(data)}
        (self.root / "registry.json").write_text(json.dumps(
            {"seeds": ["a-index"], "sources": {k: entry(k, v) for k,v in entries.items()}}))

    def put(self, name, observations, links):
        (self.root / (name + ".json")).write_text(json.dumps({"observations": observations, "links": links}))

    def run_discovery(self, budget=8, follow_links=True):
        engine = Discovery(self.root / "registry.json", self.root / "experience.db")
        try:
            return engine.run("calibration", budget, follow_links)
        finally:
            engine.close()

    def test_discovery_resolves_gap_seed_only_cannot(self):
        base = self.run_discovery(follow_links=False)
        actual = self.run_discovery()
        self.assertEqual(base["status"], "insufficient_evidence")
        self.assertEqual((actual["status"], actual["value"]), ("corroborated", 42))
        self.assertEqual(actual["blocked_links"], [("a-index", "unapproved")])

    def test_experience_survives_restart_and_improves_at_same_budget(self):
        self.assertEqual(self.run_discovery(3)["status"], "insufficient_evidence")
        self.assertEqual(self.run_discovery(4)["status"], "corroborated")
        after = self.run_discovery(3)
        self.assertEqual(after["status"], "corroborated")
        self.assertEqual([row["source"] for row in after["reads"]], ["a-index", "x-guide", "y-check"])
        with sqlite3.connect(self.root / "experience.db") as db:
            self.assertEqual(db.execute("SELECT count(*) FROM discovery_runs").fetchone()[0], 3)

    def test_cli_experience_survives_process_restart(self):
        ledger = self.root / "cli-experience.db"

        def run(budget):
            output = subprocess.check_output(
                [sys.executable, "-m", "genesis.resource_discovery",
                 str(self.root / "registry.json"), str(ledger), "calibration",
                 "--budget", str(budget)], text=True)
            return json.loads(output)

        self.assertEqual(run(3)["status"], "insufficient_evidence")
        self.assertEqual(run(5)["status"], "corroborated")
        after = run(3)
        self.assertEqual((after["status"], after["value"]), ("corroborated", 42))
        self.assertTrue(after["experience_prioritized"])
        self.assertEqual([row["source"] for row in after["reads"]],
                         ["a-index", "x-guide", "y-check"])

    def test_conflict_is_not_a_learning_promotion(self):
        self.run_discovery()
        self.put("y-check", {"calibration": 43}, [])
        self.register({"a-index": "navigation", "b-noise": "noise",
                       "x-guide": "manual", "y-check": "lab"})
        actual = self.run_discovery()
        self.assertEqual((actual["status"], actual["value"]), ("conflicting_evidence", None))

    def test_changed_source_cannot_inherit_experience(self):
        self.assertEqual(self.run_discovery(4)["status"], "corroborated")
        self.put("x-guide", {"calibration": 42, "changed": True}, [])
        actual = self.run_discovery(3)
        changed = next(row for row in actual["reads"] if row["source"] == "x-guide")
        self.assertEqual(changed["outcome"], "unreadable")
        self.assertEqual(actual["status"], "insufficient_evidence")

    def test_mirrors_do_not_vote_twice(self):
        self.register({"a-index": "navigation", "b-noise": "noise", "x-guide": "shared", "y-check": "shared"})
        self.assertEqual(self.run_discovery()["status"], "insufficient_evidence")

    def test_unapproved_path_is_never_read(self):
        with tempfile.TemporaryDirectory() as outside_dir:
            outside = Path(outside_dir) / "outside.json"
            outside.write_text('{"observations":{"calibration":42}}')
            (self.root / "y-check.json").unlink()
            (self.root / "y-check.json").symlink_to(outside)
            actual = self.run_discovery()
        self.assertEqual(actual["status"], "insufficient_evidence")
        self.assertEqual(next(r for r in actual["reads"] if r["source"] == "y-check")["outcome"], "unreadable")

    def test_bounded_reads_and_cycles(self):
        actual = self.run_discovery(2)
        self.assertEqual(len(actual["reads"]), 2)
        self.assertTrue(actual["frontier_remaining"])
        with self.assertRaises(ValueError):
            self.run_discovery(65)


if __name__ == "__main__":
    unittest.main()
