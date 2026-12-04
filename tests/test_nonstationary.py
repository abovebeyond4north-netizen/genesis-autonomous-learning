import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from genesis import nonstationary as ns


class NonstationaryTests(unittest.TestCase):
    def test_disjoint_motifs_and_task_streams(self):
        first = {op for motif in ns.PHASE_MOTIFS[0] for op in motif}
        second = {op for motif in ns.PHASE_MOTIFS[1] for op in motif}
        self.assertTrue(first.isdisjoint(second))
        a = ns._specs(500, "train", 0, 20, (1, 2, 3, 4))
        b = ns._specs(500, "train", 1, 20, (1, 2, 3, 4))
        r = ns._specs(500, "retention", 0, 30, (2, 3, 4))
        self.assertEqual(len({x[0] for x in a + b + r}), 70)
        self.assertEqual(a, ns._specs(500, "train", 0, 20, (1, 2, 3, 4)))

    def test_shift_reset_and_evaluation_freeze(self):
        trial = ns._trial(500, 3, 4, 40)
        phase1, phase2 = trial["phases"]
        p1 = phase1["arms"]
        self.assertEqual(p1["persistent"]["skill_digest"],
                         p1["reset_at_shift"]["skill_digest"])
        self.assertEqual(p1["persistent"]["fresh"], p1["reset_at_shift"]["fresh"])
        self.assertEqual(phase2["arms"]["reset_at_shift"]["before_skills"], 0)
        for phase in trial["phases"]:
            for arm in ns.ARMS:
                row = phase["arms"][arm]
                self.assertEqual(row["fresh"]["validated"], None)
                self.assertEqual(row["retention"]["validated"], None)
                if arm == "no_macro":
                    self.assertEqual(row["skills"], 0)

    def test_bounds_and_write_once(self):
        for kwargs in ({"runs": 11}, {"train_tasks": 21}, {"eval_tasks": 31},
                       {"budget": 301}, {"runs": True}):
            with self.assertRaises(ValueError):
                ns.study(**kwargs)
        with TemporaryDirectory() as d:
            path = Path(d) / "study.json"
            path.write_text("preserve")
            with self.assertRaises(FileExistsError):
                ns.study(runs=1, train_tasks=1, eval_tasks=1, budget=10, output=path)
            self.assertEqual(path.read_text(), "preserve")

    def test_frozen_ten_seed_study(self):
        with TemporaryDirectory() as d:
            path = Path(d) / "study.json"
            result = ns.study(output=path)
            self.assertEqual(result["config"], {"start_seed": 500, "runs": 10,
                                                "train_tasks": 20, "eval_tasks": 30,
                                                "budget": 300})
            self.assertEqual([t["seed"] for t in result["trials"]], list(range(500, 510)))
            self.assertIn(result["classification"], {"benefit", "harm", "null"})
            for trial in result["trials"]:
                self.assertEqual(len(trial["phases"]), 2)
                for phase in trial["phases"]:
                    self.assertEqual(set(phase["arms"]), set(ns.ARMS))
                    for panel, count in (("training", 20), ("fresh", 30), ("retention", 30)):
                        self.assertEqual(
                            len({r[panel]["task_digest"] for r in phase["arms"].values()}), 1)
                        for row in phase["arms"].values():
                            data = row[panel]
                            self.assertEqual(data["tasks"], count)
                            self.assertEqual(data["passed"] + len(data["failed_indices"]), count)
                            self.assertLessEqual(data["candidate_evaluations"], count * 300)
            self.assertEqual(json.loads(path.read_text()), result)
            print("NONSTATIONARY_SUMMARY=" +
                  json.dumps({k: v for k, v in result.items() if k != "trials"},
                             separators=(",", ":")), flush=True)


if __name__ == "__main__":
    unittest.main()
