import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from genesis import adaptive_retrieval as ar
from genesis.cached_relevance import CachedMemory
from genesis.longitudinal import _specs


class AdaptiveRetrievalTests(unittest.TestCase):
    def test_controller_exploration_and_abstention(self):
        c=ar.Controller()
        self.assertEqual(c.choose(4,12,True),"unrestricted")
        self.assertEqual(c.choose(4,25,False),"unrestricted")
        for expected in ("unrestricted","cached")*3:
            action=c.choose(4,25,True)
            self.assertEqual(action,expected)
            c.observe(4,25,action,True,100 if action=="unrestricted" else 50)
        self.assertEqual(c.choose(4,25,False),"cached")
        self.assertEqual(c.choose(4,13,False),"unrestricted")
        self.assertEqual(c.choose(3,25,False),"unrestricted")
        c.observe(4,25,"cached",False,50)
        self.assertEqual(c.choose(4,25,False),"unrestricted")
        self.assertEqual(c.choose(4,25,True),"unrestricted")

    def test_controller_rejects_invalid_feedback(self):
        c=ar.Controller()
        for action,ok,n in (("other",True,10),("cached",1,10),("cached",True,301)):
            with self.assertRaises(ValueError):
                c.observe(4,25,action,ok,n)
        self.assertEqual(c.snapshot(),{})

    def test_one_search_per_task_and_frozen_evaluation(self):
        c=ar.Controller()
        m=CachedMemory()
        specs=_specs(400,"train",0,25,(1,2,3,4))
        with patch.object(ar,"synthesize",wraps=ar.synthesize) as search:
            ar._panel("adaptive",m,c,specs,300,True)
            self.assertEqual(search.call_count,25)
            before=(c.snapshot(),m.snapshot(),dict(m.tables))
            ar._panel("adaptive",m,c,_specs(400,"fresh",0,50,(2,3,4)),300,False)
            self.assertEqual(search.call_count,75)
            self.assertEqual(before,(c.snapshot(),m.snapshot(),m.tables))

    def test_frozen_full_study(self):
        with TemporaryDirectory() as d:
            p=Path(d)/"study.json"
            r=ar.study(output=p)
            self.assertEqual(r["config"],{"start_seed":400,"runs":20,"sessions":4,
                                          "train_tasks":25,"eval_tasks":50,"budget":300})
            self.assertEqual([t["seed"] for t in r["trials"]],list(range(400,420)))
            for t in r["trials"]:
                self.assertEqual(len(t["sessions"]),4)
                for s in t["sessions"]:
                    self.assertEqual(set(s["arms"]),set(ar.ARMS))
                    for panel,count in (("training",25),("fresh",50),("retention",50)):
                        self.assertEqual(len({a[panel]["task_digest"] for a in s["arms"].values()}),1)
                        for name,a in s["arms"].items():
                            row=a[panel]
                            self.assertEqual(row["tasks"],count)
                            self.assertEqual(sum(row["actions"].values()),count)
                            self.assertEqual(row["passed"]+len(row["failed_indices"]),count)
                            self.assertLessEqual(row["candidates"],300*count)
                            self.assertLessEqual(a["skills"],128)
                            if name!="unrestricted":
                                self.assertEqual(a["cache_payload_bytes"],256*a["skills"])
                            if panel!="training":
                                self.assertIsNone(row["validated"])
                                self.assertEqual(row["policy_applications"],0)
            self.assertEqual(json.loads(p.read_text()),r)
            with self.assertRaises(FileExistsError):
                ar.study(output=p)
            print("ADAPTIVE_SUMMARY="+json.dumps({k:v for k,v in r.items() if k!="trials"},separators=(",",":")),flush=True)
            for t in r["trials"]:
                print("ADAPTIVE_SEED="+json.dumps(t,separators=(",",":")),flush=True)


if __name__=="__main__":
    unittest.main()
