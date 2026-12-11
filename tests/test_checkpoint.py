import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from genesis import checkpoint
from genesis.trainer import run_training


class CheckpointTests(unittest.TestCase):
    def test_exact_resume_across_seeds_and_ablations(self):
        with tempfile.TemporaryDirectory() as d:
            for seed in (0, 42, 100):
                for macros in (True, False):
                    with self.subTest(seed=seed, macros=macros):
                        a = Path(d) / f'{seed}-{macros}-full.json'
                        b = Path(d) / f'{seed}-{macros}-resume.json'
                        full = checkpoint.run_checkpointed(a, 60, seed, 120, use_macros=macros)
                        checkpoint.run_checkpointed(b, 17, seed, 120, use_macros=macros)
                        resumed = checkpoint.run_checkpointed(b, 60, seed, 120, resume=True, use_macros=macros)
                        self.assertEqual(full, resumed)
                        self.assertEqual(a.read_bytes(), b.read_bytes())
                        self.assertEqual(full, run_training(60, seed, 120, use_macros=macros))

    def test_interrupted_write_recovers_previous_episode(self):
        with tempfile.TemporaryDirectory() as d:
            a, b = Path(d)/'full.json', Path(d)/'resume.json'
            checkpoint.run_checkpointed(a, 30, 42, 120)
            checkpoint.run_checkpointed(b, 10, 42, 120)
            old = b.read_bytes()
            with patch.object(checkpoint.os, 'replace', side_effect=OSError('injected before commit')):
                with self.assertRaises(OSError):
                    checkpoint.run_checkpointed(b, 30, 42, 120, resume=True)
            self.assertEqual(b.read_bytes(), old)
            checkpoint.run_checkpointed(b, 30, 42, 120, resume=True)
            self.assertEqual(a.read_bytes(), b.read_bytes())

    def test_reject_overwrite_mismatch_and_decreasing_target(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/'run.json'
            checkpoint.run_checkpointed(p, 10, 42, 120)
            old = p.read_bytes()
            with self.assertRaises(FileExistsError):
                checkpoint.run_checkpointed(p, 20, 42, 120)
            for target, seed, budget in ((9,42,120),(20,43,120),(20,42,121)):
                with self.assertRaises(ValueError):
                    checkpoint.run_checkpointed(p,target,seed,budget,resume=True)
            self.assertEqual(old, p.read_bytes())

    def test_corruption_and_invalid_program_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/'run.json'
            checkpoint.run_checkpointed(p, 10, 42, 120)
            envelope = json.loads(p.read_bytes())
            envelope['payload']['events'][0]['program'] = ['__import__']
            p.write_text(json.dumps(envelope))
            with self.assertRaises(ValueError):
                checkpoint.run_checkpointed(p, 20, 42, 120, resume=True)
            envelope['sha256'] = checkpoint._digest(envelope['payload'])
            p.write_text(json.dumps(envelope))
            with self.assertRaises(ValueError):
                checkpoint.run_checkpointed(p, 20, 42, 120, resume=True)

    def test_duplicate_keys_rejected_before_resume(self):
        with tempfile.TemporaryDirectory() as d:
            original = Path(d) / 'original.json'
            checkpoint.run_checkpointed(original, 2, 7, 20, use_macros=False)
            raw = original.read_text()
            envelope = json.loads(raw)
            payload = json.dumps(envelope['payload'], separators=(',', ':'))
            checksum = json.dumps(envelope['sha256'])
            cases = {
                'root': '{"payload":null,"payload":' + payload + ',"sha256":' + checksum + '}',
                'nested': raw.replace('"seed":7', '"seed":999,"seed":7', 1),
            }
            for name, encoded in cases.items():
                with self.subTest(name=name):
                    path = Path(d) / f'{name}.json'
                    path.write_text(encoded)
                    before = path.read_bytes()
                    with self.assertRaisesRegex(ValueError, 'Duplicate checkpoint key'):
                        checkpoint.run_checkpointed(
                            path, 2, 7, 20, resume=True, use_macros=False,
                        )
                    self.assertEqual(before, path.read_bytes())

    def test_same_target_noop(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/'run.json'
            a = checkpoint.run_checkpointed(p, 10, 42, 120)
            old = p.read_bytes()
            self.assertEqual(a, checkpoint.run_checkpointed(p, 10, 42, 120, resume=True))
            self.assertEqual(old,p.read_bytes())

    def test_cli_resume_across_fresh_processes(self):
        with tempfile.TemporaryDirectory() as d:
            a, b = Path(d)/'full.json', Path(d)/'resume.json'
            def run(path, episodes, *flags):
                return json.loads(subprocess.check_output(
                    [sys.executable, "-m", "genesis.checkpoint", "--checkpoint", str(path),
                     "--episodes", str(episodes), "--seed", "42", "--budget", "120", *flags],
                    text=True, timeout=30))
            run(b, 17)
            self.assertEqual(run(a, 60), run(b, 60, "--resume"))
            self.assertEqual(a.read_bytes(), b.read_bytes())

    def test_reject_source_identity_mismatch_and_preserve_file(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/'run.json'
            checkpoint.run_checkpointed(p, 10, 42, 120)
            old = p.read_bytes()
            with patch.object(checkpoint, "_identity", return_value={"changed": True}):
                with self.assertRaises(ValueError):
                    checkpoint.run_checkpointed(p, 20, 42, 120, resume=True)
            self.assertEqual(p.read_bytes(), old)


if __name__ == '__main__':
    unittest.main()
