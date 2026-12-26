import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from genesis.benchmark import multi_seed_transfer


class MultiseedStreamTests(unittest.TestCase):
    def test_rejects_aliases_before_first_trial(self):
        for start, role in ((-1, "training"), (-2, "transfer")):
            with self.subTest(start=start), patch("genesis.benchmark.paired_transfer") as trial:
                with self.assertRaisesRegex(ValueError, f"Repeated {role} seed"):
                    multi_seed_transfer(start, 3)
                trial.assert_not_called()

    def test_cli_rejects_without_creating_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "run"
            result = subprocess.run(
                [sys.executable, "-m", "genesis", "multiseed", "--seed", "-1",
                 "--runs", "5", "--episodes", "2", "--tasks", "2", "--budget", "10",
                 "--output", str(output)],
                capture_output=True, text=True, timeout=20,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Repeated training seed", result.stderr)
            self.assertEqual(result.stdout, "")
            self.assertFalse(output.exists())

    def test_distinct_signed_ranges_keep_original_labels(self):
        for start, runs in ((0, 5), (-5, 3), (-1, 2)):
            result = multi_seed_transfer(start, runs, 2, 2, 10)
            self.assertEqual([row["seed"] for row in result["per_seed"]],
                             list(range(start, start + runs)))
