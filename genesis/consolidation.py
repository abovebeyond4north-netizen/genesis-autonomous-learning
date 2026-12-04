"""Matched-task study of semantic deduplication, forgetting and relevance."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter_ns

from .checkpoint import _digest
from .longitudinal import _source_identity, _specs, _task
from .program import Program
from .synth import synthesize

ARMS = ("unrestricted", "semantic", "recent", "relevance")
CAP = 12


class Memory:
    """Finite data-only memory. Evaluation may score macros but cannot promote."""
    def __init__(self, policy):
        if policy not in ARMS:
            raise ValueError("Unknown memory policy")
        self.policy = policy
        self.items = []
        self.signatures = {}

    def snapshot(self):
        return tuple(p.ops for p in self.items)

    def promote(self, program):
        """Return number of policy-only program applications."""
        if program is None or not 2 <= len(program.ops) <= 8:
            return 0
        if program in self.items:
            if self.policy == "recent":
                self.items.remove(program)
                self.items.append(program)
            return 0
        if self.policy == "semantic":
            signature = bytes(program(x) for x in range(256))
            if signature in self.signatures:
                i = self.signatures[signature]
                if len(program.ops) < len(self.items[i].ops):
                    self.items[i] = program
                return 256
            if len(self.items) < 128:
                self.signatures[signature] = len(self.items)
                self.items.append(program)
            return 256
        if self.policy == "recent":
            if len(self.items) == CAP:
                self.items.pop(0)
            self.items.append(program)
        elif len(self.items) < 128:
            self.items.append(program)
        return 0

    def offer(self, challenge):
        if self.policy != "relevance" or len(self.items) <= CAP:
            return tuple(self.items), 0
        def rank(p):
            matches = sum(p(x) == y for x, y in challenge.examples)
            return (-matches, abs(challenge.max_depth-len(p.ops)), p.ops)
        return tuple(sorted(self.items, key=rank)[:CAP]), len(self.items)*len(challenge.examples)


def _panel(memory, specs, budget, training):
    started = perf_counter_ns()
    passed = validated = candidates = expanded = policy_work = offered = 0
    failures, receipts = [], []
    before = memory.snapshot()
    for spec in specs:
        challenge, judge = _task(spec)
        macros, cost = memory.offer(challenge)
        policy_work += cost
        offered += len(macros)
        result = synthesize(challenge, macros, budget)
        if not 1 <= result.evaluated <= budget:
            raise AssertionError("Candidate budget exceeded")
        ok = judge.validation_accuracy(result.program) == 1.0 if training else None
        final = judge.final_accuracy(result.program)
        if training and ok:
            validated += 1
            policy_work += memory.promote(result.program)
        passed += final == 1.0
        if final != 1.0:
            failures.append(spec[2])
        candidates += result.evaluated
        expanded += result.expanded
        receipts.append((ok, final, result.evaluated, result.expanded,
                         result.program.ops if result.program else None,
                         _digest(tuple(p.ops for p in macros))))
    if not training and before != memory.snapshot():
        raise AssertionError("Evaluation changed memory")
    return {"tasks": len(specs), "passed": passed, "validated": validated if training else None,
            "failed_indices": failures, "candidates": candidates, "expanded": expanded,
            "policy_applications": policy_work, "offered_total": offered,
            "task_digest": _digest(specs), "outcome_digest": _digest(receipts),
            "elapsed_ns": perf_counter_ns()-started}


def _trial(seed, sessions, train_tasks, eval_tasks, budget):
    memories = {arm: Memory(arm) for arm in ARMS}
    retention = _specs(seed, "retention", 0, eval_tasks, (2, 3, 4))
    training = [_specs(seed, "train", s, train_tasks, (1, 2, 3, 4)) for s in range(sessions)]
    fresh = [_specs(seed, "fresh", s, eval_tasks, (2, 3, 4)) for s in range(sessions)]
    specs = retention + [v for block in training+fresh for v in block]
    if len({spec[0] for spec in specs}) != len(specs):
        raise AssertionError("Task seed collision")
    history = []
    for s in range(sessions):
        offset = (seed+s) % len(ARMS)
        order = ARMS[offset:]+ARMS[:offset]
        rows = {}
        for arm in order:
            started = perf_counter_ns()
            m = memories[arm]
            train = _panel(m, training[s], budget, True)
            fresh_result = _panel(m, fresh[s], budget, False)
            retention_result = _panel(m, retention, budget, False)
            if len(m.items) > (CAP if arm == "recent" else 128):
                raise AssertionError("Memory cap exceeded")
            rows[arm] = {"skills": len(m.items), "skill_digest": _digest(m.snapshot()),
                         "training": train, "fresh": fresh_result, "retention": retention_result,
                         "elapsed_ns": perf_counter_ns()-started}
        for panel in ("training", "fresh", "retention"):
            if len({row[panel]["task_digest"] for row in rows.values()}) != 1:
                raise AssertionError("Task mismatch")
        history.append({"session": s+1, "order": list(order), "arms": rows})
    return {"seed": seed, "sessions": history}


def _compare(trials, arm, panel):
    diffs = [(t["sessions"][-1]["arms"][arm][panel]["passed"] -
              t["sessions"][-1]["arms"]["unrestricted"][panel]["passed"]) /
             t["sessions"][-1]["arms"][arm][panel]["tasks"] for t in trials]
    return {"mean_delta": mean(diffs), "sample_sd": stdev(diffs) if len(diffs)>1 else None,
            "wins": sum(d>0 for d in diffs), "ties": sum(d==0 for d in diffs),
            "losses": sum(d<0 for d in diffs), "per_seed_delta": diffs}


def study(start_seed=200, runs=20, sessions=4, train_tasks=25, eval_tasks=50, budget=300, output=None):
    for name, value, low, high in (("start_seed", start_seed, 0, 2**31-21),
            ("runs", runs, 1, 20), ("sessions", sessions, 1, 4), ("train_tasks", train_tasks, 1, 25),
            ("eval_tasks", eval_tasks, 1, 50), ("budget", budget, 1, 300)):
        if type(value) is not int or not low <= value <= high:
            raise ValueError(f"{name} outside bounded range")
    path = Path(output) if output is not None else None
    if path is not None and (path.exists() or path.is_symlink()):
        raise FileExistsError("Use a fresh output file")
    identity = _source_identity()
    identity["sources"]["consolidation.py"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    trials = [_trial(seed, sessions, train_tasks, eval_tasks, budget)
              for seed in range(start_seed, start_seed+runs)]
    trajectory = []
    for s in range(sessions):
        arms = {}
        for arm in ARMS:
            rows = [t["sessions"][s]["arms"][arm] for t in trials]
            panels = ("training", "fresh", "retention")
            arms[arm] = {"mean_skills": mean(r["skills"] for r in rows),
                         "fresh_rate": mean(r["fresh"]["passed"]/eval_tasks for r in rows),
                         "retention_rate": mean(r["retention"]["passed"]/eval_tasks for r in rows),
                         "training_rate": mean(r["training"]["passed"]/train_tasks for r in rows),
                         "candidates": sum(r[p]["candidates"] for r in rows for p in panels),
                         "expanded": sum(r[p]["expanded"] for r in rows for p in panels),
                         "policy_applications": sum(r[p]["policy_applications"] for r in rows for p in panels),
                         "offered_total": sum(r[p]["offered_total"] for r in rows for p in panels),
                         "elapsed_ns": sum(r["elapsed_ns"] for r in rows)}
        trajectory.append({"session": s+1, "arms": arms})
    totals = {arm: {k: sum(s["arms"][arm][k] for s in trajectory)
                    for k in ("candidates", "expanded", "policy_applications", "offered_total", "elapsed_ns")}
              for arm in ARMS}
    comparisons = {}
    for arm in ARMS[1:]:
        fresh, retention = (_compare(trials, arm, p) for p in ("fresh", "retention"))
        saving = 1-totals[arm]["candidates"]/totals["unrestricted"]["candidates"]
        comparisons[arm] = {"fresh": fresh, "retention": retention, "candidate_saving": saving,
                            "descriptive_gate": fresh["mean_delta"] >= -0.01 and retention["mean_delta"] >= -0.01 and saving >= 0.10}
    result = {"protocol": "consolidation-v1", "identity": identity,
              "config": {"start_seed":start_seed,"runs":runs,"sessions":sessions,
                         "train_tasks":train_tasks,"eval_tasks":eval_tasks,"budget":budget},
              "trajectory": trajectory, "totals": totals, "comparisons": comparisons, "trials": trials,
              "limitations": "Candidate cap not wall cap; policy work separate; synthetic DSL; descriptive gate not statistical noninferiority."}
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write("\n")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    result = study(output=a.output)
    print(json.dumps({k:v for k,v in result.items() if k != "trials"}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
