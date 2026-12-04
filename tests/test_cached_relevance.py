import itertools
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest

from genesis.cached_relevance import ARMS, CachedMemory, study
from genesis.consolidation import Memory
from genesis.program import PRIMITIVES, Program
from genesis.tasks import Challenge


class CachedRelevanceTests(unittest.TestCase):
    def test_exhaustive_tables_and_duplicate_capacity(self):
        m=CachedMemory()
        programs=[Program(p) for p in itertools.product(PRIMITIVES,repeat=3)]
        for p in programs:
            m.promote(p)
        self.assertEqual(len(m.items),128)
        self.assertEqual(m.cache_bytes(),32768)
        for p in m.items:
            self.assertEqual(m.tables[p.ops],bytes(p(x) for x in range(256)))
        self.assertEqual(m.promote(programs[0]),0)
        self.assertEqual(m.promote(programs[-1]),0)
        self.assertEqual(m.promote(Program(("inc",))),0)
        self.assertEqual(len(m.tables),128)

    def test_ranking_equivalence_with_ties_and_fallback(self):
        direct,cached=Memory("relevance"),CachedMemory()
        for ops in list(itertools.product(PRIMITIVES,repeat=3))[:35]:
            p=Program(ops)
            direct.promote(p)
            cached.promote(p)
        rng=random.Random(90210)
        before=dict(cached.tables)
        for i in range(50):
            target=Program(rng.choice(cached.items).ops)
            c=Challenge(tuple((x,target(x)) for x in rng.sample(range(256),8)),2+i%3,i)
            self.assertEqual(direct.offer(c)[0],cached.offer(c)[0])
        c=Challenge(tuple((x,0) for x in (-1,256)),3,51)
        self.assertEqual(direct.offer(c),cached.offer(c))
        self.assertEqual(before,cached.tables)

    def test_bounds_and_output_preservation(self):
        for kwargs in ({"runs":21},{"budget":301},{"train_tasks":0}):
            with self.assertRaises(ValueError):
                study(**kwargs)
        with TemporaryDirectory() as d:
            p=Path(d)/"study.json"
            p.write_text("preserve")
            with self.assertRaises(FileExistsError):
                study(output=p)
            self.assertEqual(p.read_text(),"preserve")

    def test_frozen_full_study(self):
        with TemporaryDirectory() as d:
            p=Path(d)/"study.json"
            r=study(output=p)
            self.assertEqual(r["config"],{"start_seed":300,"runs":20,"sessions":4,
                                          "train_tasks":25,"eval_tasks":50,"budget":300})
            self.assertEqual([t["seed"] for t in r["trials"]],list(range(300,320)))
            self.assertTrue(r["exact_equivalence"])
            for t in r["trials"]:
                self.assertEqual(len(t["sessions"]),4)
                for s in t["sessions"]:
                    arms=s["arms"]
                    self.assertEqual(set(arms),set(ARMS))
                    self.assertEqual(arms["cached"]["cache_payload_bytes"],256*arms["cached"]["skills"])
                    self.assertEqual(arms["cached"]["skill_digest"],arms["direct"]["skill_digest"])
                    for panel,count in (("training",25),("fresh",50),("retention",50)):
                        self.assertEqual(len({a[panel]["task_digest"] for a in arms.values()}),1)
                        for a in arms.values():
                            row=a[panel]
                            self.assertEqual(row["tasks"],count)
                            self.assertEqual(row["passed"]+len(row["failed_indices"]),count)
                            self.assertLessEqual(row["candidates"],300*count)
                        self.assertEqual(arms["cached"][panel]["outcome_digest"],arms["direct"][panel]["outcome_digest"])
                        if panel!="training":
                            self.assertEqual(arms["cached"][panel]["policy_applications"],0)
            self.assertEqual(r["totals"]["cached"]["candidates"],r["totals"]["direct"]["candidates"])
            self.assertEqual(json.loads(p.read_text()),r)
            print("CACHE_SUMMARY="+json.dumps({k:v for k,v in r.items() if k!="trials"},separators=(",",":")),flush=True)
            for t in r["trials"]:
                print("CACHE_SEED="+json.dumps(t,separators=(",",":")),flush=True)


if __name__=="__main__":
    unittest.main()
