import json
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from genesis.discovery import (OpaqueHexWorld, infer_mapping, execute, make_task, solve,
                               discovery_transfer, multiseed_discovery)
from genesis.crossdomain import string_transform, STRING_OPS
from genesis.program import PRIMITIVES, transform


class DiscoveryTests(unittest.TestCase):
    def setUp(self):
        self.world = OpaqueHexWorld((4, 2, 5, 1, 0, 3))
        self.cal = (0, 1, 3, 17, 85, 127, 254, 255)
        self.conf = (2, 4, 5, 21, 42, 64, 128, 192)

    def test_mapping_is_inferred_from_unlabeled_observations(self):
        r = infer_mapping(self.world.apply, self.world.size, self.cal, self.conf)
        self.assertFalse(r['abstained'])
        self.assertEqual(r['mapping'], [self.world.target_index(i) for i in range(6)])
        self.assertEqual(r['oracle_queries'], 96)
        self.assertTrue(all(execute(self.world, (r['mapping'][i],), '0102ff') ==
                            bytes(transform(PRIMITIVES[i], x) for x in (1, 2, 255)).hex()
                            for i in range(6)))

    def test_unrelated_string_operations_causes_abstention(self):
        r = infer_mapping(string_transform, len(STRING_OPS), self.cal, self.conf)
        self.assertTrue(r['abstained'])
        self.assertIsNone(r['mapping'])

    def test_tamper_confirmation_causes_abstention(self):
        def tampered(op, text):
            if text == f'{self.conf[0]:02x}':
                return 'ffff'
            return self.world.apply(op, text)
        r = infer_mapping(tampered, 6, self.cal, self.conf)
        self.assertTrue(r['abstained'])
        self.assertTrue(r['rejected_confirmation'])

    def test_reject_ambiguous_queries_and_invalid_anchor_splits(self):
        r = infer_mapping(lambda op, x: x, 6, self.cal, self.conf)
        self.assertTrue(r['abstained'])
        self.assertTrue(r['rejected_ambiguous_or_incompatible'])
        with self.assertRaises(ValueError):
            infer_mapping(self.world.apply, 6, (1, 2), (2, 3))
        with self.assertRaises(ValueError):
            infer_mapping(self.world.apply, 6, (1, 1), (2, 3))
        with self.assertRaises(ValueError):
            infer_mapping(self.world.apply, 6, (-1,), (5,))

    def test_world_rejects_bad_codes_and_programs(self):
        for code in ('', 'a', '0G', '11 ', '0a' * 9):
            with self.assertRaises(ValueError):
                self.world.apply(0, code)
        for index in (-1, True, 6):
            with self.assertRaises(ValueError):
                self.world.apply(index, '0001')

    def test_disjoint_task_observations_and_sealed_judging(self):
        c, judge = make_task(self.world, random.Random(42), 4, 0, 'related')
        self.assertEqual(len(c.examples), 8)
        self.assertTrue(all(len(x) >= 4 for x, _ in c.examples))
        self.assertEqual(len(set(x for x, _ in c.examples)), 8)
        self.assertLessEqual(judge.final_accuracy((0, 1)), 1.0)
        with self.assertRaises(RuntimeError):
            judge.final_accuracy((0, 1))

    def test_bounded_search(self):
        c, _ = make_task(self.world, random.Random(2), 3, 0, 'independent')
        for macros in ((), ((0, 1), (2, 3)), ((-1, 2), (True, 2))):
            r = solve(self.world, c, macros, budget=50, work_budget=400)
            self.assertLessEqual(r.evaluations, 50)
            self.assertLessEqual(r.primitive_work, 400)
        with self.assertRaises(ValueError):
            solve(self.world, c, budget=0)

    def test_experiment_reproducible_and_negative_control(self):
        r = discovery_transfer(seed=2, train_episodes=12, tasks_per_regime=5, budget=80)
        self.assertEqual(r, discovery_transfer(seed=2, train_episodes=12, tasks_per_regime=5, budget=80))
        self.assertTrue(r['mapping_correct_after_sealed_teacher_check'])
        self.assertTrue(r['unrelated_string_mapping_abstained'])
        self.assertEqual(set(r['regimes']), {'related', 'independent'})
        for arm in ('baseline', 'learned', 'shuffled'):
            self.assertIn(arm, r['regimes']['related'])

    def test_duplicate_streams_rejected_before_first_trial(self):
        for start, role in ((-1, 'training'), (-2, 'world')):
            with self.subTest(start=start), patch('genesis.discovery.discovery_transfer') as trial:
                with self.assertRaisesRegex(ValueError, f'Duplicate {role} random stream'):
                    multiseed_discovery(start, 3)
                trial.assert_not_called()

    def test_distinct_signed_and_default_ranges_reach_first_trial(self):
        for start, runs in ((-1, 2), (-3, 3), (0, 5)):
            with self.subTest(start=start), patch('genesis.discovery.discovery_transfer',
                                                 side_effect=StopIteration) as trial:
                with self.assertRaises(StopIteration):
                    multiseed_discovery(start, runs)
                trial.assert_called_once()

    def test_cli_rejects_transformed_alias_without_output(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / 'run'
            result = subprocess.run(
                [sys.executable, '-m', 'genesis', 'discover', '--seed', '-2',
                 '--runs', '3', '--episodes', '2', '--tasks', '2', '--budget', '10',
                 '--output', str(output)], capture_output=True, text=True, timeout=20)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('Duplicate world random stream', result.stderr)
            self.assertFalse(output.exists())

    def test_reserved_outputs_rejected_before_work(self):
        for name in ('summary.json', 'trials.jsonl', 'multi_seed_summary.json',
                     'seed_3', 'seed_4', 'seed_4/summary.json'):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                target = root / name
                target.parent.mkdir(exist_ok=True)
                target.write_bytes(b'keep')
                before = set(root.rglob('*'))
                multi = name.startswith(('multi_', 'seed_'))
                hook = 'discovery_transfer' if multi else 'run_training'
                with patch('genesis.discovery.' + hook, side_effect=AssertionError) as work:
                    with self.assertRaisesRegex(ValueError, 'Discovery output'):
                        if multi:
                            multiseed_discovery(3, 2, output=root)
                        else:
                            discovery_transfer(output=root)
                    work.assert_not_called()
                self.assertEqual(set(root.rglob('*')), before)
                self.assertEqual(target.read_bytes(), b'keep')

    def test_invalid_root_and_dangling_destination(self):
        with tempfile.TemporaryDirectory() as temp, patch('genesis.discovery.run_training') as train:
            root = Path(temp)
            log = root / 'log'
            log.write_bytes(b'keep')
            (root / 'summary.json').symlink_to(root / 'absent')
            link = root / 'alias'
            link.symlink_to(root, target_is_directory=True)
            for output in (log, link, root):
                with self.assertRaisesRegex(ValueError, 'Discovery output'):
                    discovery_transfer(output=output)
            train.assert_not_called()
            self.assertFalse((root / 'absent').exists())

    def test_multiseed_writes_reproducible_records(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp)
            (p / 'log').write_bytes(b'keep')
            r = multiseed_discovery(0, 2, 8, 5, 90, p)
            self.assertEqual((p / 'log').read_bytes(), b'keep')
            self.assertEqual(len(r['per_seed']), 2)
            self.assertTrue((p / 'multi_seed_summary.json').exists())
            self.assertEqual(len((p / 'seed_0' / 'trials.jsonl').read_text().splitlines()), 10)
            self.assertEqual(json.loads((p / 'multi_seed_summary.json').read_text())['runs'], 2)


if __name__ == '__main__':
    unittest.main()
