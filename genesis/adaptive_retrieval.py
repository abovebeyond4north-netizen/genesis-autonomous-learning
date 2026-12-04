"""Validation-only contextual retrieval strategy ablation."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter_ns

from .cached_relevance import CachedMemory
from .checkpoint import _digest
from .consolidation import CAP, Memory
from .longitudinal import _source_identity, _specs, _task
from .synth import synthesize

ARMS = ("unrestricted", "cached", "adaptive")
ACTIONS = ("unrestricted", "cached")


class Controller:
    def __init__(self):
        self.stats = {}

    def snapshot(self):
        return {str(k): {a: list(v) for a, v in sorted(row.items())}
                for k, row in sorted(self.stats.items())}

    def context(self, depth, size):
        return (depth, 0 if size <= CAP else 1 if size <= 24 else 2)

    def choose(self, depth, size, training):
        if size <= CAP:
            return "unrestricted"
        row = self.stats.get(self.context(depth, size), {})
        u, c = (row.get(a, (0, 0, 0)) for a in ACTIONS)
        if training:
            if min(u[0], c[0]) < 3:
                return "unrestricted" if u[0] <= c[0] else "cached"
            n = u[0] + c[0]
            if n % 8 == 7:
                if u[0] == c[0]:
                    return ACTIONS[(n // 8) % 2]
                return "unrestricted" if u[0] < c[0] else "cached"
        if min(u[0], c[0]) < 3:
            return "unrestricted"
        if ((c[1]+1)/(c[0]+2) >= (u[1]+1)/(u[0]+2)-0.05
                and c[2]/c[0] <= 0.9*u[2]/u[0]):
            return "cached"
        return "unrestricted"

    def observe(self, depth, size, action, validation_pass, candidates):
        if size <= CAP:
            return
        if action not in ACTIONS or type(validation_pass) is not bool or not 1 <= candidates <= 300:
            raise ValueError("Invalid controller observation")
        row = self.stats.setdefault(self.context(depth,size), {})
        n, wins, work = row.get(action, (0,0,0))
        row[action] = (n+1, wins+validation_pass, work+candidates)


def _panel(arm, memory, controller, specs, budget, training):
    started = perf_counter_ns()
    before = memory.snapshot()
    tables_before = dict(getattr(memory,"tables",{}))
    policy_before = controller.snapshot() if controller else None
    counts = {a:0 for a in ACTIONS}
    passes = validated = candidates = expanded = applications = offered = 0
    failures, receipts = [], []
    lookups_before = getattr(memory,"lookups",0)
    for spec in specs:
        challenge, judge = _task(spec)
        size = len(memory.items)
        depth = challenge.max_depth
        action = controller.choose(depth,size,training) if controller else arm
        counts[action] += 1
        if action == "cached":
            macros, cost = memory.offer(challenge)
        else:
            macros, cost = tuple(memory.items), 0
        applications += cost
        offered += len(macros)
        result = synthesize(challenge,macros,budget)
        if not 1 <= result.evaluated <= budget:
            raise AssertionError("Candidate budget exceeded")
        ok = judge.validation_accuracy(result.program)==1.0 if training else None
        final = judge.final_accuracy(result.program)
        if training:
            if controller:
                controller.observe(depth,size,action,ok,result.evaluated)
            if ok:
                validated += 1
                applications += memory.promote(result.program)
        passes += final==1.0
        if final!=1.0:
            failures.append(spec[2])
        candidates += result.evaluated
        expanded += result.expanded
        receipts.append((action,ok,final,result.evaluated,result.expanded,
                         result.program.ops if result.program else None,
                         _digest(tuple(p.ops for p in macros))))
    if not training:
        if before != memory.snapshot() or tables_before != getattr(memory,"tables",{}):
            raise AssertionError("Evaluation changed memory")
        if controller and policy_before != controller.snapshot():
            raise AssertionError("Evaluation changed controller")
    return {"tasks":len(specs),"passed":passes,"validated":validated if training else None,
            "failed_indices":failures,"candidates":candidates,"expanded":expanded,
            "policy_applications":applications,"table_lookups":getattr(memory,"lookups",0)-lookups_before,
            "offered_total":offered,"actions":counts,"task_digest":_digest(specs),
            "outcome_digest":_digest(receipts),"elapsed_ns":perf_counter_ns()-started}


def _trial(seed,sessions,train_tasks,eval_tasks,budget):
    memories={"unrestricted":Memory("unrestricted"),"cached":CachedMemory(),"adaptive":CachedMemory()}
    controller=Controller()
    retention=_specs(seed,"retention",0,eval_tasks,(2,3,4))
    train=[_specs(seed,"train",s,train_tasks,(1,2,3,4)) for s in range(sessions)]
    fresh=[_specs(seed,"fresh",s,eval_tasks,(2,3,4)) for s in range(sessions)]
    specs=retention+[v for block in train+fresh for v in block]
    if len({v[0] for v in specs})!=len(specs):
        raise AssertionError("Task seed collision")
    history=[]
    for s in range(sessions):
        offset=(seed+s)%len(ARMS)
        order=ARMS[offset:]+ARMS[:offset]
        rows={}
        for arm in order:
            started=perf_counter_ns()
            m=memories[arm]
            ctl=controller if arm=="adaptive" else None
            panels={"training":_panel(arm,m,ctl,train[s],budget,True),
                    "fresh":_panel(arm,m,ctl,fresh[s],budget,False),
                    "retention":_panel(arm,m,ctl,retention,budget,False)}
            size=m.cache_bytes() if arm!="unrestricted" else 0
            if len(m.items)>128 or (arm!="unrestricted" and
                    (size!=256*len(m.items) or set(m.tables)!={p.ops for p in m.items})):
                raise AssertionError("Cache or memory bound")
            rows[arm]={"skills":len(m.items),"skill_digest":_digest(m.snapshot()),
                       "cache_payload_bytes":size,"controller":ctl.snapshot() if ctl else None,
                       **panels,"elapsed_ns":perf_counter_ns()-started}
        for panel in ("training","fresh","retention"):
            if len({r[panel]["task_digest"] for r in rows.values()})!=1:
                raise AssertionError("Unmatched task plan")
        history.append({"session":s+1,"order":list(order),"arms":rows})
    return {"seed":seed,"sessions":history}


def study(start_seed=400,runs=20,sessions=4,train_tasks=25,eval_tasks=50,budget=300,output=None):
    for name,v,lo,hi in (("start_seed",start_seed,0,2**31-21),("runs",runs,1,20),
                          ("sessions",sessions,1,4),("train_tasks",train_tasks,1,25),
                          ("eval_tasks",eval_tasks,1,50),("budget",budget,1,300)):
        if type(v) is not int or not lo<=v<=hi:
            raise ValueError(f"{name} outside bounded range")
    path=Path(output) if output is not None else None
    if path is not None and (path.exists() or path.is_symlink()):
        raise FileExistsError("Use a fresh output file")
    identity=_source_identity()
    for filename in ("consolidation.py","cached_relevance.py","adaptive_retrieval.py"):
        identity["sources"][filename]=hashlib.sha256(Path(__file__).with_name(filename).read_bytes()).hexdigest()
    trials=[_trial(seed,sessions,train_tasks,eval_tasks,budget) for seed in range(start_seed,start_seed+runs)]
    totals={}
    for arm in ARMS:
        rows=[s["arms"][arm] for t in trials for s in t["sessions"]]
        final=[t["sessions"][-1]["arms"][arm] for t in trials]
        panels=("training","fresh","retention")
        totals[arm]={k:sum(r[p][k] for r in rows for p in panels)
                     for k in ("candidates","expanded","policy_applications","table_lookups","offered_total")}
        totals[arm].update(elapsed_ns=sum(r["elapsed_ns"] for r in rows),
                           final_fresh_rate=mean(r["fresh"]["passed"]/eval_tasks for r in final),
                           final_retention_rate=mean(r["retention"]["passed"]/eval_tasks for r in final),
                           mean_final_skills=mean(r["skills"] for r in final),
                           mean_final_cache_payload_bytes=mean(r["cache_payload_bytes"] for r in final),
                           actions={p:{a:sum(r[p]["actions"][a] for r in rows) for a in ACTIONS} for p in panels})
    comparisons={}
    a=totals["adaptive"]
    for control in ARMS[:2]:
        c=totals[control]
        row={"candidate_saving":1-a["candidates"]/c["candidates"],
             "time_saving":1-a["elapsed_ns"]/c["elapsed_ns"]}
        for panel in ("fresh","retention"):
            diffs=[(t["sessions"][-1]["arms"]["adaptive"][panel]["passed"]-
                    t["sessions"][-1]["arms"][control][panel]["passed"])/eval_tasks for t in trials]
            row[panel]={"mean_delta":mean(diffs),"sample_sd":stdev(diffs) if runs>1 else None,
                        "wins":sum(d>0 for d in diffs),"ties":sum(d==0 for d in diffs),
                        "losses":sum(d<0 for d in diffs),"per_seed_delta":diffs}
        comparisons[control]=row
    result={"protocol":"adaptive-retrieval-v1","identity":identity,
            "config":{"start_seed":start_seed,"runs":runs,"sessions":sessions,
                      "train_tasks":train_tasks,"eval_tasks":eval_tasks,"budget":budget},
            "totals":totals,"comparisons":comparisons,"trials":trials,
            "limitations":"Validation-only heuristic, not calibrated uncertainty; wall time descriptive; synthetic DSL."}
    if path is not None:
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open("x",encoding="utf-8") as f:
            json.dump(result,f,indent=2,allow_nan=False)
            f.write("\n")
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    result=study(output=args.output)
    print(json.dumps({k:v for k,v in result.items() if k!="trials"},indent=2,allow_nan=False))


if __name__=="__main__":
    main()
