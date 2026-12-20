import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from genesis.run_manifest import MANIFEST_SCHEMA, verify_manifest, write_manifest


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


class RunManifestPayloadTests(unittest.TestCase):
    def make_artifact(self, root):
        artifact = Path(root) / "results" / "scheduled"
        artifact.mkdir(parents=True)
        payload = artifact / "paired_stdout.json"
        payload.write_text('{"wins": 12}\n', encoding="utf-8")
        manifest = artifact / "run_manifest.json"
        written = write_manifest(manifest, ENV)
        return artifact, payload, manifest, written

    def test_round_trip_binds_payload_bytes(self):
        with TemporaryDirectory() as directory:
            _, _, manifest, written = self.make_artifact(directory)
            self.assertEqual(MANIFEST_SCHEMA, written["schema"])
            self.assertEqual(
                [{"path": "paired_stdout.json",
                  "bytes": 13,
                  "sha256": "5c4163252aaef1770e2875d090b2da4a686c8e7883171ef653855b3f74171d08"}],
                written["payloads"],
            )
            self.assertEqual(written, verify_manifest(manifest, ENV))

    def test_rejects_altered_missing_and_extra_payloads(self):
        mutations = ("altered", "missing", "extra")
        for mutation in mutations:
            with self.subTest(mutation=mutation), TemporaryDirectory() as directory:
                artifact, payload, manifest, _ = self.make_artifact(directory)
                if mutation == "altered":
                    payload.write_text('{"wins": 999}\n', encoding="utf-8")
                elif mutation == "missing":
                    payload.unlink()
                else:
                    (artifact / "extra.json").write_text("{}\n", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "payloads"):
                    verify_manifest(manifest, ENV)

    @unittest.skipIf(not hasattr(os, "symlink"), "symlinks unavailable")
    def test_rejects_symlink_payload_on_write_and_verify(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            artifact = root / "artifact"
            artifact.mkdir()
            outside = root / "outside.json"
            outside.write_text('{"wins": 12}\n', encoding="utf-8")
            linked = artifact / "paired_stdout.json"
            linked.symlink_to(outside)
            with self.assertRaisesRegex(ValueError, "must not be a symlink"):
                write_manifest(artifact / "run_manifest.json", ENV)

        with TemporaryDirectory() as directory:
            _, payload, manifest, _ = self.make_artifact(directory)
            outside = Path(directory) / "outside.json"
            outside.write_bytes(payload.read_bytes())
            payload.unlink()
            payload.symlink_to(outside)
            with self.assertRaisesRegex(ValueError, "must not be a symlink"):
                verify_manifest(manifest, ENV)

    def test_rejects_schema_downgrade(self):
        with TemporaryDirectory() as directory:
            _, _, manifest, written = self.make_artifact(directory)
            written["schema"] = "genesis-run-manifest-v1"
            written.pop("payloads")
            manifest.write_text(json.dumps(written), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Unsupported manifest schema"):
                verify_manifest(manifest, ENV)

    def test_rejects_payload_resource_limit_breaches(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            payload = root / "payload.json"
            payload.write_text("{}\n", encoding="utf-8")
            with patch("genesis.run_manifest.MAX_PAYLOAD_FILES", 0):
                with self.assertRaisesRegex(ValueError, "file count exceeds limit"):
                    write_manifest(root / "run_manifest.json", ENV)
            with patch("genesis.run_manifest.MAX_PAYLOAD_BYTES", 1):
                with self.assertRaisesRegex(ValueError, "bytes exceed limit"):
                    write_manifest(root / "run_manifest.json", ENV)


if __name__ == "__main__":
    unittest.main()
