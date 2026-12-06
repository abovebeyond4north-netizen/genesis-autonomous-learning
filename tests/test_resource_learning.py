import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from genesis.resource_learning import learn_resources, select_gaps
from genesis.resource_discovery import digest


class ResourceLearningTests(unittest.TestCase):
    def test_gap_priority_cannot_see_final_accuracy(self):
        rows = [{"depth": 2, "solved_validation": False},
                {"depth": 1, "solved_validation": False},
                {"depth": 2, "solved_validation": False},
                {"depth": 1, "solved_validation": True}]
        expected = [{"key": "synthesis-depth-2", "validation_failures": 2, "development_attempts": 2}]
        for accuracy in (0.0, 1.0):
            self.assertEqual(select_gaps([{**row, "final_accuracy": accuracy} for row in rows]), expected)

    def test_successful_development_does_not_trigger_discovery(self):
        self.assertEqual(select_gaps([{"depth": 1, "solved_validation": True}] * 5), [])

    def test_cli_uses_fresh_genesis_failures_and_respects_global_read_budget(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            registry = root / "registry.json"
            (root / "a-index.json").write_text(json.dumps({"links": ["b-source", "c-source", "d-unapproved"]}))
            observations = {f"synthesis-depth-{i}": "look for operator compositions" for i in range(1, 5)}
            for name in ("b-source", "c-source"):
                (root / f"{name}.json").write_text(json.dumps(
                    {"observations": observations, "links": [name]}))
            def source(name, origin):
                data = json.loads((root / f"{name}.json").read_text())
                return {"origin": origin, "file": f"{name}.json", "sha256": digest(data)}
            entries = {"a-index": source("a-index", "index"),
                       "b-source": source("b-source", "b"),
                       "c-source": source("c-source", "c")}
            registry.write_text(json.dumps({"seeds": ["a-index"], "sources": entries}))
            cmd = [sys.executable, "-m", "genesis.resource_learning", "--registry", str(registry),
                   "--ledger", str(root / "ledger.sqlite"), "--candidate-budget", "1",
                   "--episodes", "20", "--seed", "3", "--read-budget", "3"]
            report = json.loads(subprocess.check_output(cmd, text=True))
            self.assertEqual(report["reads_used"], 3)
            self.assertGreaterEqual(report["gaps"][0]["validation_failures"], 2)
            self.assertEqual(report["gaps"][0]["key"], report["discovery"][0]["gap"])
            self.assertEqual(report["discovery"][0]["status"], "corroborated")
            self.assertEqual(report["discovery"][0]["blocked_links"], [["a-index", "d-unapproved"]])
            self.assertTrue((root / "ledger.sqlite").exists())
            restricted = learn_resources(registry, root / "restricted.sqlite", episodes=20, seed=3,
                                         candidate_budget=1, read_budget=2)
            self.assertEqual(restricted["reads_used"], 2)
            self.assertEqual(restricted["discovery"][0]["status"], "insufficient_evidence")


if __name__ == "__main__":
    unittest.main()
