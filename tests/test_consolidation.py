import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from genesis.consolidation import ARMS, Memory, study
from genesis.program import Program
from genesis.tasks import Challenge


class ConsolidationTests(unittest.TestCase):
    def test_semantic_equivalence_and_shorter_representative(self):
        m = Memory("semantic")
        longer = Program(("inc", "dec", "inc", "inc"))
        shorter = Program(("inc", "inc"))
        self.assertEqual(m.promote(longer), 256)
        self.assertEqual(m.promote(shorter), 256)
        self.assertEqual(m.snapshot(), (shorter.ops,))
        self.assertTrue(all(longer(x) == shorter(x) for x in range(256)))
        m.promote(Program(("rotl", "xor1")))
        self.assertEqual(len(m.items), 2)

    def test_recency_and_relevance_caps(self):
        from itertools import product
        from genesis.program import PRIMITIVES
        programs = [Program(x) for x in list(product(PRIMITIVES, repeat=2))[:14]]
        recent, relevance = Memory("recent"), Memory("relevance")
        for p in programs:
            recent.promote(p)
            relevance.promote(p)
        self.assertEqual(recent.snapshot(), tuple(p.ops for p in programs[-12:]))
        recent.promote(programs[2])
        self.assertEqual(recent.items[-1], programs[2])
        target = programs[0]
        c = Challenge(tuple((x,target(x)) for x in range(8)), 2, 1)
        before = relevance.snapshot()
        offered, cost = relevance.offer(c)
        self.assertEqual(len(offered), 12)
        self.assertEqual(cost, 14*8)
        self.assertIn(target, offered)
        self.assertEqual(before, relevance.snapshot())

    def test_unrestricted_matches_existing_library(self):
        from genesis.skills import SkillLibrary
        from itertools import product
        from genesis.program import PRIMITIVES
        a, b = Memory("unrestricted"), SkillLibrary()
        for ops in product(PRIMITIVES, repeat=3):
            p = Program(ops)
            a.promote(p)
            b.add(p)
        self.assertEqual(a.snapshot(), tuple(p.ops for p in b.macros()))
        self.assertEqual(len(a.items),128)

    def test_frozen_full_study(self):
        with TemporaryDirectory() as d:
            out = Path(d)/"study.json"
            r = study(output=out)
            self.assertEqual(r["config"], {"start_seed":200,"runs":20,"sessions":4,
                                           "train_tasks":25,"eval_tasks":50,"budget":300})
            self.assertEqual([t["seed"] for t in r["trials"]], list(range(200,220)))
            for t in r["trials"]:
                self.assertEqual(len(t["sessions"]),4)
                for s in t["sessions"]:
                    self.assertEqual(set(s["arms"]),set(ARMS))
                    for panel,count in (("training",25),("fresh",50),("retention",50)):
                        self.assertEqual(len({a[panel]["task_digest"] for a in s["arms"].values()}),1)
                        for arm,a in s["arms"].items():
                            p=a[panel]
                            self.assertEqual(p["tasks"],count)
                            self.assertEqual(p["passed"]+len(p["failed_indices"]),count)
                            self.assertLessEqual(p["candidates"],count*300)
                            self.assertLessEqual(a["skills"],12 if arm=="recent" else 128)
                            if arm in ("recent","relevance"):
                                self.assertLessEqual(p["offered_total"],count*12)
            self.assertEqual(json.loads(out.read_text()),r)
            with self.assertRaises(FileExistsError):
                study(output=out)
            print("CONSOLIDATION_SUMMARY="+json.dumps({k:v for k,v in r.items() if k!="trials"},separators=(",",":")),flush=True)
            for t in r["trials"]:
                print("CONSOLIDATION_SEED="+json.dumps(t,separators=(",",":")),flush=True)


if __name__ == "__main__":
    unittest.main()
