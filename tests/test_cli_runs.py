import io
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from genesis import __main__ as cli


COMMANDS = {
    "discover": ("discovery_transfer", "multiseed_discovery", 5),
    "crossdomain": ("crossdomain_transfer", "multi_seed_crossdomain", 5),
    "emerge": ("emergence_trial", "emergence_multiseed", 30),
}


class RunCountTests(unittest.TestCase):
    def test_invalid_counts_stop_before_dispatch_or_output(self):
        for command, (single, multi, _) in COMMANDS.items():
            for count in ("-1", "0", "bad"):
                with self.subTest(command=command, count=count), tempfile.TemporaryDirectory() as tmp:
                    output = Path(tmp) / "run"
                    sentinel = output / "summary.json"
                    if count == "0":
                        output.mkdir()
                        sentinel.write_bytes(b"keep")
                    argv = ["genesis", command, "--runs", count, "--output", str(output)]
                    errors = io.StringIO()
                    with (patch("sys.argv", argv), redirect_stderr(errors), redirect_stdout(io.StringIO()),
                          patch.object(cli, single, return_value={}) as trial,
                          patch.object(cli, multi, return_value={}) as batch,
                          patch.object(cli, "representation_snapshot", return_value={}) as snapshot,
                          self.assertRaises(SystemExit) as exit_info):
                        cli.main()
                    self.assertEqual(exit_info.exception.code, 2)
                    self.assertIn("--runs", errors.getvalue())
                    trial.assert_not_called()
                    batch.assert_not_called()
                    snapshot.assert_not_called()
                    if count == "0":
                        self.assertEqual(list(output.iterdir()), [sentinel])
                        self.assertEqual(sentinel.read_bytes(), b"keep")
                    else:
                        self.assertFalse(output.exists())

    def test_single_multiple_and_default_dispatch(self):
        for command, (single, multi, default) in COMMANDS.items():
            for count in (1, 2, None):
                argv = ["genesis", command]
                if count is not None:
                    argv.extend(["--runs", str(count)])
                with (self.subTest(command=command, count=count), patch("sys.argv", argv),
                      redirect_stdout(io.StringIO()), patch.object(cli, single, return_value={}) as trial,
                      patch.object(cli, multi, return_value={}) as batch):
                    cli.main()
                    if count == 1:
                        trial.assert_called_once()
                        batch.assert_not_called()
                    else:
                        trial.assert_not_called()
                        batch.assert_called_once()
                        self.assertEqual(batch.call_args.args[1], default if count is None else count)
