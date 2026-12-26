import json
from contextlib import closing
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from genesis import autonomous as a
from genesis.tasks import Judge


class ControllerTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)

    def test_cli_restarts_match_full_campaign(self):
        def call(name,steps):
            return json.loads(subprocess.check_output([sys.executable,'-m','genesis.autonomous','--state',str(self.root/name),'--steps',str(steps)],text=True,timeout=30))
        first=call('split.sqlite',2)
        self.assertEqual(first['state']['cycle'],2)
        resumed=call('split.sqlite',12); full=call('full.sqlite',12)
        self.assertEqual(resumed['state'],full['state'])
        self.assertEqual([x['sha256'] for x in resumed['records']],[x['sha256'] for x in full['records']])
        self.assertEqual(call('split.sqlite',12)['steps_completed_this_call'],0)
        self.assertEqual(resumed['stop_reason'],'nonimprovement_cap')

    def test_actual_campaign_rejects_and_deduplicates(self):
        r=a.run(self.root/'state.sqlite',12)
        self.assertEqual(r['state']['cycle'],5)
        self.assertEqual(r['state']['library'],[])
        self.assertEqual(len({tuple(x) for x in r['state']['attempted']}),5)
        for x in r['records']:
            q=x['receipt']; self.assertEqual(q['before'],q['after']); self.assertEqual(q['decision'],'rejected')
            self.assertTrue(q['reasons']); self.assertLessEqual(q['total_search_work'],23040)
            self.assertGreater(q['fresh']['metrics']['incumbent'],0)
            self.assertLess(q['fresh']['metrics']['incumbent'],32)

    def test_crash_rollback_and_resume(self):
        path=self.root/'rollback.sqlite'; before=a.run(path,1)
        original=a.advance
        def fail_after_work(state,receipt):
            original(state,receipt)
            raise KeyboardInterrupt('injected before commit')
        with patch.object(a,'advance',side_effect=lambda s,r: fail_after_work(s,r) if r['cycle']==1 else original(s,r)):
            with self.assertRaises(KeyboardInterrupt): a.run(path,1)
        after=a.run(path,0); self.assertEqual(before['state'],after['state'])
        recovered=a.run(path,1); clean=a.run(self.root/'clean.sqlite',2)
        self.assertEqual(recovered['state'],clean['state'])

    def test_one_writer_lock(self):
        path=self.root/'lock.sqlite'; a.run(path,0)
        with a.transaction(path):
            with self.assertRaises(sqlite3.OperationalError): a.run(path,1)
        self.assertEqual(a.run(path,0)['state']['cycle'],0)

    def test_corrupt_receipt_rejected(self):
        path=self.root/'corrupt.sqlite'; a.run(path,1)
        with closing(sqlite3.connect(path)) as db, db: db.execute("UPDATE receipts SET sha='bad' WHERE cycle=0")
        with self.assertRaisesRegex(ValueError,'receipt chain'): a.run(path,1)
        with closing(sqlite3.connect(path)) as db: self.assertEqual(db.execute('SELECT count(*) FROM receipts').fetchone()[0],1)

    def test_identity_change_rejected(self):
        path=self.root/'identity.sqlite'; a.run(path,1)
        with patch.object(a,'identity',return_value={'version':999}):
            with self.assertRaisesRegex(ValueError,'identity'): a.run(path,1)
        self.assertEqual(a.run(path,0)['state']['cycle'],1)

    def test_no_final_access_and_retention_precedes_proposal(self):
        events=[]; evaluate=a.evaluate; propose=a.propose
        def ev(*args): events.append('evaluation'); return evaluate(*args)
        def pr(*args): events.append('proposal'); return propose(*args)
        with patch.object(Judge,'final_accuracy',side_effect=AssertionError('sealed final forbidden')),patch.object(a,'evaluate',side_effect=ev),patch.object(a,'propose',side_effect=pr):
            a.run(self.root/'order.sqlite',1)
        self.assertEqual(events[:2],['evaluation','proposal'])

    def test_gate_positive_and_negative_controls(self):
        ret={'cases':24,'incumbent':12,'gains':0,'losses':0,'no_memory_losses':0,'incumbent_work':1000,'candidate_work':800}
        fresh={'cases':32,'incumbent':16,'gains':1,'losses':0,'no_memory_losses':0,'incumbent_work':1000,'candidate_work':800}
        self.assertEqual(a.gate(ret,fresh,100),[])
        self.assertIn('incumbent_regression',a.gate(ret,dict(fresh,losses=1),100))
        self.assertIn('no_memory_regression',a.gate(dict(ret,no_memory_losses=1),fresh,100))
        self.assertIn('setup_inclusive_work_regression',a.gate(ret,fresh,401))
        self.assertIn('no_fresh_gain',a.gate(ret,dict(fresh,gains=0),100))
        self.assertIn('degenerate_baseline',a.gate(ret,dict(fresh,incumbent=0),100))
        state=a.initial(); candidate=['inc','invert']
        receipt={'cycle':0,'before':[],'proposal':candidate,'decision':'accepted','after':[candidate],'total_search_work':100}
        self.assertEqual(a.advance(state,receipt)['library'],[candidate])
        rejected=dict(receipt,decision='rejected',after=[])
        self.assertEqual(a.advance(state,rejected)['library'],[])
        with self.assertRaisesRegex(ValueError,'rollback'): a.advance(state,dict(rejected,after=[candidate]))

    def test_bounds_and_case_alignment(self):
        for value in (-1,13,True):
            with self.assertRaises(ValueError): a.run(self.root/'bad.sqlite',value)
        row={'case':'a','pass':True,'evaluations':1}
        with self.assertRaisesRegex(ValueError,'misaligned'): a.compare([row],[dict(row,case='b')],[row])


if __name__=='__main__': unittest.main()

