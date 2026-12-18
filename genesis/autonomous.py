"""Bounded, local-only Genesis autonomous development campaign (Python 3.11+)."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import random
import sqlite3
import sys
import time
from contextlib import contextmanager
from .program import Program
from .synth import synthesize
from .tasks import make_task

SEED = 20261210
MAX_CYCLES, MAX_STALE, MAX_MACROS = 12, 5, 8
BUDGET, TRAIN, RETENTION, FRESH = 128, 12, 24, 32
COHORTS = ((('rotl','xor1'),('inc','invert')),
           (('double','dec'),('xor1','rotl')),
           (('invert','dec'),('rotl','inc')))


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def identity():
    root = Path(__file__).parent
    protocol = root.parent / 'PROTOCOL.md'
    return {'version':1, 'protocol_sha256':hashlib.sha256(protocol.read_bytes()).hexdigest(), 'python':list(sys.version_info[:3]), 'implementation':sys.implementation.name,
            'source':{n:hashlib.sha256((root/n).read_bytes()).hexdigest()
                      for n in ('autonomous.py','program.py','tasks.py','synth.py')},
            'seed':SEED,'cycles':MAX_CYCLES,'stale':MAX_STALE,'macros':MAX_MACROS,
            'budget':BUDGET,'train':TRAIN,'retention':RETENTION,'fresh':FRESH,'cohorts':json.loads(canonical(COHORTS))}


def initial():
    return {'version':1,'cycle':0,'stale':0,'library':[],'attempted':[],'last_digest':None}


def program_list(rows):
    return tuple(Program(tuple(row)) for row in rows)


def stop_reason(state):
    if state['cycle'] >= MAX_CYCLES: return 'cycle_cap'
    if state['stale'] >= MAX_STALE: return 'nonimprovement_cap'
    if len(state['library']) >= MAX_MACROS: return 'library_cap'
    return None


def cases(namespace, cycle, count, motifs):
    rng = random.Random(int(digest([SEED,namespace,cycle]),16))
    return [(rng.randrange(2**63),rng.choice((2,3,4)),i,motifs) for i in range(count)]


def challenge_for(spec):
    seed,depth,i,motifs = spec
    return make_task(random.Random(seed),depth,i,motifs)


def evaluate(specs, macros):
    out=[]
    for spec in specs:
        challenge, judge = challenge_for(spec)
        result=synthesize(challenge,macros,BUDGET)
        out.append({'case':digest(spec),'pass':judge.validation_accuracy(result.program)==1.0,
                    'evaluations':result.evaluated})
    return out


def propose(specs, macros, attempted):
    rows=[]
    for spec in specs:
        challenge,judge=challenge_for(spec)
        result=synthesize(challenge,macros,BUDGET)
        valid=judge.validation_accuracy(result.program)==1.0
        ops=list(result.program.ops) if result.program else None
        rows.append({'case':digest(spec),'pass':valid,'program':ops,'evaluations':result.evaluated})
        if valid and ops and 2<=len(ops)<=4 and ops not in attempted:
            return ops,rows
    return None,rows


def compare(inc,candidate,empty):
    if not (len(inc)==len(candidate)==len(empty)) or not inc:
        raise ValueError('inconsistent panel lengths')
    if any(not (a['case']==b['case']==c['case']) for a,b,c in zip(inc,candidate,empty)):
        raise ValueError('misaligned cases')
    return {'cases':len(inc),'incumbent':sum(x['pass'] for x in inc),
            'candidate':sum(x['pass'] for x in candidate),'no_memory':sum(x['pass'] for x in empty),
            'gains':sum(b['pass'] and not a['pass'] for a,b in zip(inc,candidate)),
            'losses':sum(a['pass'] and not b['pass'] for a,b in zip(inc,candidate)),
            'no_memory_losses':sum(c['pass'] and not b['pass'] for b,c in zip(candidate,empty)),
            'incumbent_work':sum(x['evaluations'] for x in inc),
            'candidate_work':sum(x['evaluations'] for x in candidate),
            'no_memory_work':sum(x['evaluations'] for x in empty)}


def gate(ret,fresh,setup):
    failures=[]
    if ret['losses']+fresh['losses']: failures.append('incumbent_regression')
    if ret['no_memory_losses']+fresh['no_memory_losses']: failures.append('no_memory_regression')
    if not fresh['gains']: failures.append('no_fresh_gain')
    if fresh['incumbent']==0 or fresh['incumbent']==fresh['cases']: failures.append('degenerate_baseline')
    if setup+ret['candidate_work']+fresh['candidate_work']>ret['incumbent_work']+fresh['incumbent_work']:
        failures.append('setup_inclusive_work_regression')
    return failures


def campaign_cycle(state):
    if stop_reason(state): raise ValueError('campaign stopped')
    c=state['cycle']; lib=program_list(state['library']); cohort=COHORTS[c%len(COHORTS)]
    retention=cases('retention',0,RETENTION,COHORTS[0]); training=cases('training',c,TRAIN,cohort)
    fresh=cases('fresh',c,FRESH,cohort)
    visible=[digest(challenge_for(s)[0].examples) for s in retention+training+fresh]
    if len(set(visible))!=len(visible): raise ValueError('overlapping development examples')
    # Measure old-task retention before allowing any further proposal generation.
    ri=evaluate(retention,lib)
    candidate,train=propose(training,lib,state['attempted'])
    setup=sum(x['evaluations'] for x in train)
    evidence={'cycle':c,'before':state['library'],'proposal':candidate,'training':train,
              'retention_incumbent':ri,'fresh':None,'retention':None,'setup_work':setup}
    if candidate is None:
        evidence.update(decision='rejected',reasons=['no_distinct_validated_proposal'],after=state['library'],
                        total_search_work=setup+sum(x['evaluations'] for x in ri))
        return evidence
    proposal=tuple(lib)+(Program(tuple(candidate)),)
    rc,rn=evaluate(retention,proposal),evaluate(retention,())
    fi,fc,fn=evaluate(fresh,lib),evaluate(fresh,proposal),evaluate(fresh,())
    ret,fr=compare(ri,rc,rn),compare(fi,fc,fn)
    failures=gate(ret,fr,setup)
    evidence.update(retention={'metrics':ret,'candidate':rc,'no_memory':rn},
                    fresh={'metrics':fr,'incumbent':fi,'candidate':fc,'no_memory':fn},
                    decision='rejected' if failures else 'accepted',reasons=failures,
                    after=state['library'] if failures else state['library']+[candidate],
                    total_search_work=setup+sum(m[k] for m in (ret,fr) for k in ('incumbent_work','candidate_work','no_memory_work')))
    return evidence


def advance(state,receipt):
    if receipt['cycle']!=state['cycle'] or receipt['before']!=state['library']:
        raise ValueError('receipt does not match predecessor')
    candidate=receipt['proposal']; attempted=list(state['attempted'])
    if candidate is not None:
        if candidate in attempted: raise ValueError('duplicate proposal')
        if not 2<=len(candidate)<=4: raise ValueError('invalid proposal length')
        Program(tuple(candidate)); attempted.append(candidate)
    accepted=receipt['decision']=='accepted'
    if receipt['decision'] not in ('accepted','rejected') or (accepted and candidate is None):
        raise ValueError('invalid decision')
    expected=state['library']+[candidate] if accepted else state['library']
    if receipt['after']!=expected: raise ValueError('invalid rollback/acceptance state')
    if not 0<=receipt['total_search_work']<=(TRAIN+3*(RETENTION+FRESH))*BUDGET:
        raise ValueError('work cap exceeded')
    return {'version':1,'cycle':state['cycle']+1,'stale':0 if accepted else state['stale']+1,
            'library':expected,'attempted':attempted,'last_digest':digest(receipt)}


@contextmanager
def transaction(path):
    path=Path(path)
    if path.is_symlink(): raise ValueError('state must not be a symlink')
    path.parent.mkdir(parents=True,exist_ok=True)
    db=sqlite3.connect(path,timeout=0.2,isolation_level=None)
    try:
        db.execute('BEGIN IMMEDIATE')
        tables={x[0] for x in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if not tables:
            db.execute('CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)')
            db.execute('CREATE TABLE receipts (cycle INTEGER PRIMARY KEY, payload TEXT NOT NULL, sha TEXT NOT NULL, elapsed REAL NOT NULL)')
            db.execute('INSERT INTO meta VALUES (?,?)',('identity',canonical(identity()).decode()))
        elif tables!={'meta','receipts'}: raise ValueError('unknown database schema')
        yield db
        db.commit()
    except BaseException:
        db.rollback(); raise
    finally:
        db.close()


def restore(db):
    row=db.execute("SELECT value FROM meta WHERE key='identity'").fetchone()
    if row is None or json.loads(row[0])!=identity(): raise ValueError('incompatible campaign identity')
    state=initial(); receipts=[]
    for cycle,payload,sha,elapsed in db.execute('SELECT cycle,payload,sha,elapsed FROM receipts ORDER BY cycle'):
        receipt=json.loads(payload)
        if cycle!=state['cycle'] or digest(receipt)!=sha or receipt.get('previous')!=state['last_digest'] or stop_reason(state):
            raise ValueError('invalid receipt chain')
        state=advance(state,receipt); receipts.append({'receipt':receipt,'sha256':sha,'elapsed_seconds':elapsed})
    return state,receipts


def run(path,steps=1):
    if type(steps) is not int or not 0<=steps<=MAX_CYCLES: raise ValueError('invalid step count')
    completed=0
    for _ in range(steps or 1):
        with transaction(path) as db:
            state,records=restore(db)
            if steps==0 or stop_reason(state): break
            started=time.perf_counter(); receipt=campaign_cycle(state); receipt['previous']=state['last_digest']
            state=advance(state,receipt)
            elapsed=time.perf_counter()-started
            db.execute('INSERT INTO receipts VALUES (?,?,?,?)',(receipt['cycle'],canonical(receipt).decode(),digest(receipt),elapsed))
            records.append({'receipt':receipt,'sha256':digest(receipt),'elapsed_seconds':elapsed}); completed+=1
    return {'state':state,'stop_reason':stop_reason(state),'steps_completed_this_call':completed,'records':records,
            'scope':'local synthetic development; no independent verification or deployment'}


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--state',type=Path,required=True)
    p.add_argument('--steps',type=int,default=1,help='0 for status; maximum 12; campaign stops automatically')
    a=p.parse_args()
    try: print(json.dumps(run(a.state,a.steps),indent=2,allow_nan=False))
    except (ValueError,sqlite3.Error,OSError) as e: p.exit(2,f'Genesis controller rejected: {e}\n')


if __name__=='__main__': main()

