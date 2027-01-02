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
        self.put("y-check", {"calibration": 42}, ["x-guide"])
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
        self.assertEqual(after["status"], "provisional_evidence")
        self.assertTrue(after["visited_agreement"]["eligible_pair"])
        self.assertFalse(after["coverage_complete"])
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
        self.assertEqual((after["status"], after["value"]), ("provisional_evidence", None))
        self.assertTrue(after["visited_agreement"]["eligible_pair"])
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
        self.assertEqual(changed["outcome"], "pin_mismatch")
        self.assertEqual(actual["pin_failed_sources"], ["x-guide"])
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

    def test_same_pinned_document_under_two_origin_labels_is_one_vote(self):
        self.put("y-check", {"calibration": 42}, [])
        self.register({"a-index": "navigation", "b-noise": "noise",
                       "x-guide": "manual", "y-check": "lab"})
        actual = self.run_discovery()
        self.assertEqual(actual["status"], "insufficient_evidence")
        self.assertTrue(actual["coverage_complete"])
        self.assertEqual(actual["duplicate_content_groups"], [["x-guide", "y-check"]])
        self.assertEqual(actual["visited_agreement"]["distinct_pinned_records"], 1)
        self.assertFalse(actual["visited_agreement"]["eligible_pair"])

    def test_unread_frontier_prevents_premature_corroboration(self):
        self.put("a-index", {}, ["x-guide", "y-check", "z-counter"])
        self.put("z-counter", {"calibration": 43}, [])
        self.register({"a-index": "navigation", "x-guide": "manual",
                       "y-check": "lab", "z-counter": "audit"})
        bounded = self.run_discovery(3)
        self.assertEqual((bounded["status"], bounded["value"]), ("provisional_evidence", None))
        self.assertEqual(bounded["frontier_remaining"], ["z-counter"])
        self.assertTrue(bounded["visited_agreement"]["eligible_pair"])
        self.assertFalse(bounded["coverage_complete"])
        complete = self.run_discovery(4)
        self.assertEqual(complete["status"], "conflicting_evidence")
        self.assertTrue(complete["coverage_complete"])

    def test_failed_pin_remains_unresolved_even_with_empty_frontier(self):
        self.put("a-index", {}, ["x-guide", "y-check", "z-counter"])
        self.put("z-counter", {"calibration": 43}, [])
        self.register({"a-index": "navigation", "x-guide": "manual",
                       "y-check": "lab", "z-counter": "audit"})
        self.put("z-counter", {"calibration": 44}, [])
        failed = self.run_discovery()
        self.assertEqual(failed["status"], "provisional_evidence")
        self.assertEqual(failed["pin_failed_sources"], ["z-counter"])
        self.assertEqual(failed["frontier_remaining"], [])
        self.assertFalse(failed["coverage_complete"])
        self.put("z-counter", {"calibration": 43}, [])
        complete = self.run_discovery()
        self.assertEqual(complete["status"], "conflicting_evidence")
        self.assertEqual(complete["pin_failed_sources"], [])

    def test_seed_agreement_cannot_hide_linked_conflict(self):
        self.put("a", {"calibration": 42}, ["b"])
        self.put("b", {"calibration": 43}, [])
        self.put("y", {"calibration": 42}, [])
        self.register({name: name for name in "aby"})
        registry = self.root / "registry.json"
        config = json.loads(registry.read_text())
        config["seeds"] = ["a", "y"]
        registry.write_text(json.dumps(config))
        seed = self.run_discovery(3, follow_links=False)
        self.assertEqual([r["source"] for r in seed["reads"]], ["a", "y"])
        self.assertEqual((seed["status"], seed["value"]), ("provisional_evidence", None))
        self.assertFalse(seed["coverage_complete"])
        self.assertEqual(seed["frontier_remaining"], ["b"])
        self.assertEqual(self.run_discovery(2)["status"], "conflicting_evidence")

    def test_complete_seed_history_is_scoped(self):
        registry = self.root / "registry.json"
        config = json.loads(registry.read_text())
        config["seeds"] = ["x-guide", "y-check"]
        registry.write_text(json.dumps(config))
        seed = self.run_discovery(2, follow_links=False)
        self.assertEqual(seed["status"], "corroborated")
        self.assertTrue(self.run_discovery(2, follow_links=False)["experience_prioritized"])
        self.assertFalse(self.run_discovery(2)["experience_prioritized"])

    def test_unscoped_history_is_ignored(self):
        prior = self.run_discovery(4)
        prior.pop("follow_links", None)
        with sqlite3.connect(self.root / "experience.db") as db:
            db.execute("UPDATE discovery_runs SET receipt=?", (json.dumps(prior),))
        self.assertFalse(self.run_discovery(3)["experience_prioritized"])

    def test_old_policy_receipt_cannot_prioritize_sources(self):
        self.run_discovery(1)
        stale = {"gap": "calibration", "status": "corroborated",
                 "reads": [{"source": "x-guide", "digest": "old",
                            "corroborated": True}]}
        with sqlite3.connect(self.root / "experience.db") as db:
            db.execute("INSERT INTO discovery_runs(catalog,gap,receipt) "
                       "SELECT catalog,?,? FROM discovery_runs LIMIT 1",
                       ("calibration", json.dumps(stale)))
        actual = self.run_discovery(3)
        self.assertFalse(actual["experience_prioritized"])
        self.assertEqual([row["source"] for row in actual["reads"]],
                         ["a-index", "b-noise", "x-guide"])
        self.assertEqual(actual["policy_version"], 3)

    def test_complete_distinct_pinned_evidence_is_retained(self):
        actual = self.run_discovery()
        self.assertEqual((actual["status"], actual["value"]), ("corroborated", 42))
        self.assertTrue(actual["coverage_complete"])
        self.assertTrue(actual["visited_agreement"]["eligible_pair"])
        self.assertEqual(actual["visited_agreement"]["distinct_pinned_records"], 2)
        self.assertEqual(actual["pin_failed_sources"], [])
        self.assertEqual(actual["unreadable_sources"], [])


if __name__ == "__main__":
    unittest.main()
