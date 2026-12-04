"""Exact cached relevance ablation; bounded finite-domain behavioral tables."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter_ns

from .checkpoint import _digest
from .consolidation import CAP, Memory, _panel
from .longitudinal import _source_identity, _specs

ARMS = ("unrestricted", "direct", "cached")


class CachedMemory(Memory):
    def __init__(self):
        super().__init__("relevance")
        self.tables = {}
        self.lookups = 0

    def promote(self, program):
        before = len(self.items)
        super().promote(program)
        if len(self.items) == before:
            return 0
        self.tables[program.ops] = bytes(program(x) for x in range(256))
        return 256

    def offer(self, challenge):
        if len(self.items) <= CAP:
            return tuple(self.items), 0
        examples = challenge.examples
        # Real finite tasks have byte inputs. Preserve Program's semantics
        # even for out-of-domain examples by falling back to the direct path.
        if any(type(x) is not int or not 0 <= x <= 255 for x, _ in examples):
            return super().offer(challenge)
        def rank(p):
            table = self.tables[p.ops]
            matches = sum(table[x] == y for x, y in examples)
            return (-matches, abs(challenge.max_depth-len(p.ops)), p.ops)
        self.lookups += len(self.items)*len(examples)
        return tuple(sorted(self.items, key=rank)[:CAP]), 0

    def cache_bytes(self):
        return sum(len(t) for t in self.tables.values())


def _run_panel(memory, specs, budget, training):
    before = getattr(memory, "lookups", 0)
    tables_before = dict(getattr(memory, "tables", {})) if not training else None
    row = _panel(memory, specs, budget, training)
    row["table_lookups"] = getattr(memory, "lookups", 0)-before
    if tables_before is not None and tables_before != getattr(memory, "tables", {}):
        raise AssertionError("Evaluation changed behavioral cache")
    return row


def _trial(seed, sessions, train_tasks, eval_tasks, budget):
    memories = {"unrestricted": Memory("unrestricted"), "direct": Memory("relevance"),
                "cached": CachedMemory()}
    retention = _specs(seed, "retention", 0, eval_tasks, (2,3,4))
    training = [_specs(seed, "train", s, train_tasks, (1,2,3,4)) for s in range(sessions)]
    fresh = [_specs(seed, "fresh", s, eval_tasks, (2,3,4)) for s in range(sessions)]
    specs = retention + [v for block in training+fresh for v in block]
    if len({v[0] for v in specs}) != len(specs):
        raise AssertionError("Task seed collision")
    history = []
    for s in range(sessions):
        offset = (seed+s)%len(ARMS)
        order = ARMS[offset:]+ARMS[:offset]
        rows = {}
        for arm in order:
            started = perf_counter_ns()
            m = memories[arm]
            panels = {"training": _run_panel(m, training[s], budget, True),
                      "fresh": _run_panel(m, fresh[s], budget, False),
                      "retention": _run_panel(m, retention, budget, False)}
            if len(m.items)>128:
                raise AssertionError("Memory bound exceeded")
            size = m.cache_bytes() if arm=="cached" else 0
            if arm=="cached" and (size != 256*len(m.items) or
                    set(m.tables) != {p.ops for p in m.items}):
                raise AssertionError("Cache bound or identity mismatch")
            rows[arm] = {"skills":len(m.items),"skill_digest":_digest(m.snapshot()),
                         "cache_payload_bytes":size,**panels,"elapsed_ns":perf_counter_ns()-started}
        direct, cached = rows["direct"], rows["cached"]
        if direct["skill_digest"] != cached["skill_digest"]:
            raise AssertionError("Skill libraries diverged")
        for panel in ("training","fresh","retention"):
            if len({r[panel]["task_digest"] for r in rows.values()}) != 1:
                raise AssertionError("Task mismatch")
            for key in ("tasks","passed","validated","failed_indices","candidates","expanded",
                        "offered_total","task_digest","outcome_digest"):
                if direct[panel][key] != cached[panel][key]:
                    raise AssertionError(f"Cache changed behavior: {seed} {s} {panel} {key}")
        history.append({"session":s+1,"order":list(order),"arms":rows})
    return {"seed":seed,"sessions":history}


def study(start_seed=300,runs=20,sessions=4,train_tasks=25,eval_tasks=50,budget=300,output=None):
    for name,v,lo,hi in (("start_seed",start_seed,0,2**31-21),("runs",runs,1,20),
                          ("sessions",sessions,1,4),("train_tasks",train_tasks,1,25),
                          ("eval_tasks",eval_tasks,1,50),("budget",budget,1,300)):
        if type(v) is not int or not lo<=v<=hi:
            raise ValueError(f"{name} outside bounded range")
    path = Path(output) if output is not None else None
    if path is not None and (path.exists() or path.is_symlink()):
        raise FileExistsError("Use a fresh output file")
    identity = _source_identity()
    for filename in ("consolidation.py","cached_relevance.py"):
        identity["sources"][filename] = hashlib.sha256(Path(__file__).with_name(filename).read_bytes()).hexdigest()
    trials = [_trial(seed,sessions,train_tasks,eval_tasks,budget)
              for seed in range(start_seed,start_seed+runs)]
    totals = {}
    for arm in ARMS:
        rows = [s["arms"][arm] for t in trials for s in t["sessions"]]
        final = [t["sessions"][-1]["arms"][arm] for t in trials]
        totals[arm] = {k:sum(r[p][k] for r in rows for p in ("training","fresh","retention"))
                       for k in ("candidates","expanded","policy_applications","table_lookups","offered_total")}
        totals[arm].update(elapsed_ns=sum(r["elapsed_ns"] for r in rows),
                           final_fresh_rate=mean(r["fresh"]["passed"]/eval_tasks for r in final),
                           final_retention_rate=mean(r["retention"]["passed"]/eval_tasks for r in final),
                           mean_final_skills=mean(r["skills"] for r in final),
                           mean_final_cache_payload_bytes=mean(r["cache_payload_bytes"] for r in final))
    c,d,u = (totals[a] for a in ("cached","direct","unrestricted"))
    # A zero-cost reference cannot establish a relative saving.
    app_saving = 1-c["policy_applications"]/d["policy_applications"] if d["policy_applications"] else None
    comparisons = {"program_application_saving_vs_direct":app_saving,
                   "time_saving_vs_direct":1-c["elapsed_ns"]/d["elapsed_ns"],
                   "time_saving_vs_unrestricted":1-c["elapsed_ns"]/u["elapsed_ns"],
                   "candidate_saving_vs_unrestricted":1-c["candidates"]/u["candidates"]}
    for panel in ("fresh","retention"):
        diffs = [(t["sessions"][-1]["arms"]["cached"][panel]["passed"]-
                  t["sessions"][-1]["arms"]["unrestricted"][panel]["passed"])/eval_tasks for t in trials]
        comparisons[panel] = {"mean_delta":mean(diffs),"sample_sd":stdev(diffs) if runs>1 else None,
                              "wins":sum(d>0 for d in diffs),"ties":sum(d==0 for d in diffs),
                              "losses":sum(d<0 for d in diffs),"per_seed_delta":diffs}
    result = {"protocol":"cached-relevance-v1","identity":identity,
              "config":{"start_seed":start_seed,"runs":runs,"sessions":sessions,
                        "train_tasks":train_tasks,"eval_tasks":eval_tasks,"budget":budget},
              "totals":totals,"comparisons":comparisons,"exact_equivalence":True,"trials":trials,
              "limitations":"Payload bytes exclude Python object overhead. Wall time descriptive, not hard budget. Synthetic DSL."}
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
