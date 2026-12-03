import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from genesis import longitudinal as study


class LongitudinalTests(unittest.TestCase):
    def test_streams_and_retention_panel(self):
        a = study._specs(100, "train", 0, 25, (1, 2, 3, 4))
        b = study._specs(100, "fresh", 0, 50, (2, 3, 4))
        c = study._specs(100, "retention", 0, 50, (2, 3, 4))
        d = study._specs(100, "fresh", 1, 50, (2, 3, 4))
        self.assertEqual(len({s[0] for s in a+b+c+d}), 175)
        self.assertEqual(c, study._specs(100, "retention", 0, 50, (2, 3, 4)))
        self.assertEqual(study._task(a[0])[0], study._task(a[0])[0])

    def test_snapshot_identity_and_schema(self):
        with TemporaryDirectory() as d:
            p = Path(d)/"memory.json"
            study._write(p, {"identity": {"session": 1}, "skills": [["inc", "rotl"]]})
            self.assertEqual(study._ops(study._load_snapshot(p, {"session": 1})), [["inc", "rotl"]])
            with self.assertRaises(ValueError):
                study._load_snapshot(p, {"session": 2})
            study._write(p, {"identity": {}, "skills": [["inc", "__import__"]]})
            with self.assertRaises(ValueError):
                study._load_snapshot(p, {})
            study._write(p, {"identity": {}, "skills": [["inc", "rotl"], ["inc", "rotl"]]})
            with self.assertRaises(ValueError):
                study._load_snapshot(p, {})

    def test_bounds_and_existing_output(self):
        with TemporaryDirectory() as d:
            path = Path(d)/"occupied"
            path.mkdir()
            sentinel = path/"sentinel"
            sentinel.write_text("preserve")
            with self.assertRaises(FileExistsError):
                study.study(runs=1, sessions=1, train_tasks=1, eval_tasks=1, output=path)
            self.assertEqual(sentinel.read_text(), "preserve")
        for args in ({"runs": 21}, {"sessions": 5}, {"budget": 301}, {"train_tasks": 0}):
            with self.assertRaises(ValueError):
                study.study(**args)

    def test_frozen_twenty_seed_protocol(self):
        with TemporaryDirectory() as d:
            root = Path(d)/"study"
            r = study.study(output=root)
            self.assertEqual(r["config"], {"start_seed": 100, "runs": 20, "sessions": 4,
                                             "train_tasks": 25, "eval_tasks": 50, "budget": 300})
            self.assertEqual([t["seed"] for t in r["trials"]], list(range(100, 120)))
            self.assertTrue(r["recovery_equivalent"])
            for t in r["trials"]:
                previous = 0
                retention_digest = None
                fresh_digests = set()
                for s in t["sessions"]:
                    arms = s["arms"]
                    p, reset, n, u = (arms[a] for a in study.ARMS)
                    self.assertEqual(p["before_skills"], previous)
                    previous = p["skills"]
                    self.assertEqual(reset["before_skills"], 0)
                    self.assertEqual(n["skills"], 0)
                    self.assertEqual(p["skill_digest"], u["skill_digest"])
                    self.assertGreater(p["checkpoint_bytes"], 0)
                    self.assertEqual(p["fresh"], u["fresh"])
                    self.assertEqual(p["retention"], u["retention"])
                    if retention_digest is None:
                        retention_digest = p["retention"]["task_digest"]
                    self.assertEqual(p["retention"]["task_digest"], retention_digest)
                    fresh_digests.add(p["fresh"]["task_digest"])
                    for panel, count in (("training",25),("fresh",50),("retention",50)):
                        self.assertEqual(len({a[panel]["task_digest"] for a in arms.values()}), 1)
                        for a in arms.values():
                            row = a[panel]
                            self.assertEqual(row["tasks"], count)
                            self.assertEqual(row["passed"]+len(row["failed_indices"]), count)
                            self.assertLessEqual(row["candidate_evaluations"], count*300)
                self.assertEqual(len(fresh_digests), 4)
            self.assertEqual(json.loads((root/"study.json").read_text()), r)
            print("LONGITUDINAL_SUMMARY="+json.dumps({k:v for k,v in r.items() if k!="trials"}, separators=(",",":")), flush=True)
            for t in r["trials"]:
                print("LONGITUDINAL_SEED="+json.dumps(t, separators=(",",":")), flush=True)


if __name__ == "__main__":
    unittest.main()
