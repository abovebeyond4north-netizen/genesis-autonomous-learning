import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from genesis import __main__ as cli


CASES = (
    ("emerge", "emergence_trial", "1", "invented_representation.json"),
    ("emerge", "emergence_multiseed", "2", "invented_representation.json"),
    ("partial", "partial_multiseed", "2", "trials.jsonl"),
)


class OutputTests(unittest.TestCase):
    def test_reject_before_dispatch(self):
        for command, hook, runs, second in CASES:
            for kind in ("summary", "file", "directory", "both", "dangling"):
                with self.subTest(command=command, runs=runs, kind=kind), tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp)
                    if kind in ("summary", "both"):
                        (root / "summary.json").write_bytes(b"old")
                    if kind in ("directory", "both"):
                        (root / second).mkdir()
                    elif kind == "file":
                        (root / second).write_bytes(b"prior")
                    elif kind == "dangling":
                        (root / second).symlink_to(root / "missing")
                    before = set(root.iterdir())
                    errors = io.StringIO()
                    argv = ["genesis", command, "--runs", runs, "--output", tmp]
                    with (patch("sys.argv", argv), redirect_stderr(errors),
                          patch.object(cli, hook, side_effect=AssertionError) as work,
                          self.assertRaises(SystemExit) as stop):
                        cli.main()
                    self.assertEqual(stop.exception.code, 2)
                    self.assertIn("--output", errors.getvalue())
                    work.assert_not_called()
                    self.assertEqual(set(root.iterdir()), before)
                    if kind in ("summary", "both"):
                        self.assertEqual((root / "summary.json").read_bytes(), b"old")
                    if kind == "file":
                        self.assertEqual((root / second).read_bytes(), b"prior")
                    if kind == "dangling":
                        self.assertTrue((root / second).is_symlink())

    def test_output_parity(self):
        result = {"per_seed": [{"seed": 0}, {"seed": 1}]}
        for command, hook, runs, second in CASES:
            for mode in ("none", "fresh", "logged"):
                with self.subTest(command=command, runs=runs, mode=mode), tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp) / "run"
                    argv = ["genesis", command, "--runs", runs]
                    if mode != "none":
                        argv.extend(["--output", str(root)])
                    if mode == "logged":
                        root.mkdir()
                        (root / "run.log").write_bytes(b"keep")
                    out = io.StringIO()
                    with (patch("sys.argv", argv), redirect_stdout(out),
                          patch.object(cli, hook, return_value=result) as work,
                          patch.object(cli, "representation_snapshot", return_value={"stub": 1})):
                        cli.main()
                    work.assert_called_once()
                    self.assertEqual(json.loads(out.getvalue()), result)
                    if mode == "none":
                        self.assertFalse(root.exists())
                        continue
                    self.assertEqual((root / "summary.json").read_text(), out.getvalue())
                    data = (root / second).read_text()
                    if command == "partial":
                        self.assertEqual([json.loads(line) for line in data.splitlines()], result["per_seed"])
                    else:
                        self.assertEqual(json.loads(data), {"stub": 1})
                    if mode == "logged":
                        self.assertEqual((root / "run.log").read_bytes(), b"keep")
