import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from genesis.run_manifest import verify_manifest, write_manifest


ENV = {
    "GITHUB_REPOSITORY": "owner/repo",
    "GITHUB_SHA": "a" * 40,
    "GENESIS_CANDIDATE_SHA": "b" * 40,
    "GITHUB_RUN_ID": "47359642071",
    "GITHUB_RUN_ATTEMPT": "1",
    "GITHUB_WORKFLOW": "Bounded Genesis research validation",
    "GITHUB_EVENT_NAME": "schedule",
    "GITHUB_REF": "refs/heads/main",
}


class RunManifestTests(unittest.TestCase):
    def test_round_trip_and_no_clobber(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "run_manifest.json"
            written = write_manifest(path, ENV)
            self.assertEqual(written, verify_manifest(path, ENV))
            self.assertEqual(written, json.loads(path.read_text(encoding="utf-8")))
            with self.assertRaises(FileExistsError):
                write_manifest(path, ENV)

    def test_module_cli_writes_and_verifies_manifest(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "run_manifest.json"
            environment = {**os.environ, **ENV}
            command = [
                sys.executable,
                "-m",
                "genesis.run_manifest",
            ]
            subprocess.run(
                [*command, "write", "--manifest", str(path)],
                check=True,
                env=environment,
                capture_output=True,
                text=True,
            )
            self.assertEqual(
                json.loads(path.read_text(encoding="utf-8")),
                verify_manifest(path, ENV),
            )
            subprocess.run(
                [*command, "verify", "--manifest", str(path)],
                check=True,
                env=environment,
                capture_output=True,
                text=True,
            )

    def test_rejects_mismatched_sha(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "run_manifest.json"
            write_manifest(path, ENV)
            with self.assertRaisesRegex(ValueError, "commit_sha"):
                verify_manifest(path, dict(ENV, GITHUB_SHA="b" * 40))

    def test_rejects_mismatched_candidate_sha(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "run_manifest.json"
            write_manifest(path, ENV)
            with self.assertRaisesRegex(ValueError, "candidate_sha"):
                verify_manifest(path, dict(ENV, GENESIS_CANDIDATE_SHA="c" * 40))

    def test_rejects_missing_or_malformed_identity(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "run_manifest.json"
            with self.assertRaisesRegex(ValueError, "GITHUB_EVENT_NAME"):
                write_manifest(path, {k: v for k, v in ENV.items() if k != "GITHUB_EVENT_NAME"})
            with self.assertRaisesRegex(ValueError, "GITHUB_SHA"):
                write_manifest(path, dict(ENV, GITHUB_SHA="not-a-sha"))
            with self.assertRaisesRegex(ValueError, "GENESIS_CANDIDATE_SHA"):
                write_manifest(path, dict(ENV, GENESIS_CANDIDATE_SHA="not-a-sha"))

    def test_rejects_non_object_manifest_roots(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "run_manifest.json"
            for value in (None, "manifest", 1, []):
                with self.subTest(value=value):
                    path.write_text(json.dumps(value), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "JSON object"):
                        verify_manifest(path, ENV)


    def test_rejects_numeric_type_aliases_and_duplicate_keys(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "run_manifest.json"
            valid = write_manifest(path, ENV)
            for field, value in (("run_attempt", True), ("run_attempt", 1.0),
                                 ("run_id", float(valid["run_id"]))):
                with self.subTest(field=field, value=value):
                    path.write_text(json.dumps(dict(valid, **{field: value})), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, field):
                        verify_manifest(path, ENV)
            path.write_text('{"run_id":0,' + json.dumps(valid)[1:], encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Duplicate manifest key"):
                verify_manifest(path, ENV)


if __name__ == "__main__":
    unittest.main()
