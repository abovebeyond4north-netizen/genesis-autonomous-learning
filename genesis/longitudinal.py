"""Matched-task longitudinal memory ablation with session-level disk recovery."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
from statistics import mean, stdev
from tempfile import TemporaryDirectory
from time import perf_counter_ns

from .checkpoint import MOTIFS, _digest, _identity, _read, _write
from .program import Program
from .skills import SkillLibrary
from .synth import synthesize
from .tasks import make_task

ARMS = ("persistent", "reset", "no_macro", "uninterrupted")


def _source_identity():
    identity = _identity()
    identity["sources"]["longitudinal.py"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    return identity


def _specs(seed, stream, session, count, depths):
    specs = []
    for i in range(count):
        raw = f"genesis-longitudinal-v1:{seed}:{stream}:{session}:{i}".encode()
        task_seed = int.from_bytes(hashlib.sha256(raw).digest(), "big")
        depth = random.Random(task_seed ^ 0xD37).choice(depths)
        specs.append((task_seed, depth, i))
    return specs


def _task(spec):
    seed, depth, i = spec
    return make_task(random.Random(seed), depth, i, motifs=MOTIFS)


def _ops(library):
    return [list(p.ops) for p in library.macros()]


def _load_snapshot(path, expected):
    payload = _read(path)
    if not isinstance(payload, dict) or set(payload) != {"identity", "skills"} or payload["identity"] != expected:
        raise ValueError("Session snapshot identity mismatch")
    skills = payload["skills"]
    if not isinstance(skills, list) or len(skills) > 128:
        raise ValueError("Invalid session skill library")
    library = SkillLibrary()
    for ops in skills:
        if not isinstance(ops, list) or not 2 <= len(ops) <= 8 or any(type(op) is not str for op in ops):
            raise ValueError("Invalid saved skill")
        if not library.add(Program(tuple(ops))):
            raise ValueError("Duplicate or oversized skill library")
    return library


def _train(library, specs, budget, use_macros):
    validated = final_pass = work = expanded = 0
    failures, records = [], []
    for spec in specs:
        challenge, judge = _task(spec)
        result = synthesize(challenge, library.macros() if use_macros else (), budget)
        ok = judge.validation_accuracy(result.program) == 1.0
        final = judge.final_accuracy(result.program)
        if ok and use_macros and result.program is not None:
            library.add(result.program)
        validated += ok
        final_pass += final == 1.0
        work += result.evaluated
        expanded += result.expanded
        if final != 1.0:
            failures.append(spec[2])
        if not 1 <= result.evaluated <= budget:
            raise AssertionError("Training budget exceeded")
        records.append((ok, final, result.evaluated, result.expanded,
                        result.program.ops if result.program else None))
    return {"tasks": len(specs), "validated": validated, "passed": final_pass,
            "candidate_evaluations": work, "expanded": expanded, "failed_indices": failures,
            "task_digest": _digest(specs), "outcome_digest": _digest(records)}


def _evaluate(macros, specs, budget):
    passed = work = expanded = 0
    failures, records = [], []
    for spec in specs:
        challenge, judge = _task(spec)
        result = synthesize(challenge, macros, budget)
        final = judge.final_accuracy(result.program)
        passed += final == 1.0
        work += result.evaluated
        expanded += result.expanded
        if final != 1.0:
            failures.append(spec[2])
        if not 1 <= result.evaluated <= budget:
            raise AssertionError("Evaluation budget exceeded")
        records.append((final, result.evaluated, result.expanded,
                        result.program.ops if result.program else None))
    return {"tasks": len(specs), "passed": passed, "candidate_evaluations": work,
            "expanded": expanded, "failed_indices": failures,
            "task_digest": _digest(specs), "outcome_digest": _digest(records)}


def _trial(seed, sessions, train_tasks, eval_tasks, budget, root, identity):
    retention = _specs(seed, "retention", 0, eval_tasks, (2, 3, 4))
    training = [_specs(seed, "train", s, train_tasks, (1, 2, 3, 4)) for s in range(sessions)]
    fresh = [_specs(seed, "fresh", s, eval_tasks, (2, 3, 4)) for s in range(sessions)]
    all_specs = retention + [t for block in training + fresh for t in block]
    if len({t[0] for t in all_specs}) != len(all_specs):
        raise AssertionError("Task seed collision")
    root.mkdir()
    uninterrupted = SkillLibrary()
    history = []
    config = {"seed": seed, "sessions": sessions, "train_tasks": train_tasks,
              "eval_tasks": eval_tasks, "budget": budget, "source": identity}
    for s in range(sessions):
        offset = (seed + s) % len(ARMS)
        order = ARMS[offset:] + ARMS[:offset]
        results = {}
        ordered_skills = {}
        for arm in order:
            started = perf_counter_ns()
            path = root / f"{arm}-{s}.json"
            if arm == "persistent" and s:
                library = _load_snapshot(root / f"persistent-{s-1}.json",
                                         {"config": config, "arm": arm, "session": s-1})
            elif arm == "uninterrupted":
                library = uninterrupted
            else:
                library = SkillLibrary()
            before = len(library)
            train = _train(library, training[s], budget, arm != "no_macro")
            ops = _ops(library)
            size = 0
            if arm in ("persistent", "reset"):
                _write(path, {"identity": {"config": config, "arm": arm, "session": s}, "skills": ops})
                size = path.stat().st_size
            macros = library.macros()
            a = _evaluate(macros, fresh[s], budget)
            b = _evaluate(macros, retention, budget)
            if _ops(library) != ops:
                raise AssertionError("Evaluation mutated skill library")
            ordered_skills[arm] = ops
            results[arm] = {"before_skills": before, "skills": len(library), "skill_digest": _digest(ops),
                            "training": train, "fresh": a, "retention": b, "checkpoint_bytes": size,
                            "elapsed_ns": perf_counter_ns() - started}
        p, u = results["persistent"], results["uninterrupted"]
        for key in ("before_skills", "skills", "skill_digest", "training", "fresh", "retention"):
            if p[key] != u[key]:
                raise AssertionError(f"Disk continuation diverged at seed {seed}, session {s}, {key}")
        if ordered_skills["persistent"] != ordered_skills["uninterrupted"]:
            raise AssertionError("Ordered macros diverged")
        for panel in ("training", "fresh", "retention"):
            if len({a[panel]["task_digest"] for a in results.values()}) != 1:
                raise AssertionError("Unmatched tasks")
        history.append({"session": s+1, "order": list(order), "arms": results})
    return {"seed": seed, "sessions": history, "recovery_equivalent": True}


def _comparison(trials, panel, control):
    diffs = [(t["sessions"][-1]["arms"]["persistent"][panel]["passed"] -
              t["sessions"][-1]["arms"][control][panel]["passed"]) /
             t["sessions"][-1]["arms"]["persistent"][panel]["tasks"] for t in trials]
    return {"mean_delta": mean(diffs), "sample_sd": stdev(diffs) if len(diffs) > 1 else None,
            "wins": sum(d > 0 for d in diffs), "ties": sum(d == 0 for d in diffs),
            "losses": sum(d < 0 for d in diffs), "per_seed_delta": diffs}


def study(start_seed=100, runs=20, sessions=4, train_tasks=25, eval_tasks=50, budget=300, output=None):
    for name, value, low, high in (("start_seed", start_seed, 0, 2**31-21), ("runs", runs, 1, 20),
                                   ("sessions", sessions, 1, 4), ("train_tasks", train_tasks, 1, 25),
                                   ("eval_tasks", eval_tasks, 1, 50), ("budget", budget, 1, 300)):
        if type(value) is not int or not low <= value <= high:
            raise ValueError(f"{name} outside bounded range")
    if output is None:
        with TemporaryDirectory() as tmp:
            return study(start_seed, runs, sessions, train_tasks, eval_tasks, budget, Path(tmp)/"run")
    root = Path(output)
    root.mkdir(parents=True, exist_ok=False)
    identity = _source_identity()
    trials = [_trial(seed, sessions, train_tasks, eval_tasks, budget, root/f"seed-{seed}", identity)
              for seed in range(start_seed, start_seed+runs)]
    trajectories = []
    for s in range(sessions):
        arms = {}
        for arm in ARMS:
            rows = [t["sessions"][s]["arms"][arm] for t in trials]
            arms[arm] = {"mean_skills": mean(r["skills"] for r in rows),
                         "fresh_rate": mean(r["fresh"]["passed"]/eval_tasks for r in rows),
                         "retention_rate": mean(r["retention"]["passed"]/eval_tasks for r in rows),
                         "training_evaluations": sum(r["training"]["candidate_evaluations"] for r in rows),
                         "fresh_evaluations": sum(r["fresh"]["candidate_evaluations"] for r in rows),
                         "retention_evaluations": sum(r["retention"]["candidate_evaluations"] for r in rows),
                         "checkpoint_bytes": sum(r["checkpoint_bytes"] for r in rows),
                         "elapsed_ns": sum(r["elapsed_ns"] for r in rows)}
        trajectories.append({"session": s+1, "arms": arms})
    result = {"protocol": "longitudinal-v1", "identity": identity,
              "config": {"start_seed": start_seed, "runs": runs, "sessions": sessions,
                         "train_tasks": train_tasks, "eval_tasks": eval_tasks, "budget": budget},
              "primary": {panel: _comparison(trials, panel, "reset") for panel in ("fresh", "retention")},
              "secondary_no_macro": {panel: _comparison(trials, panel, "no_macro") for panel in ("fresh", "retention")},
              "trajectory": trajectories, "trials": trials, "recovery_equivalent": all(t["recovery_equivalent"] for t in trials),
              "limitations": "Synthetic shared DSL; same-operator, fixed schedule, candidate cap not wall cap; session snapshots are not full adaptive trainer checkpoints."}
    (root/"study.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--start-seed", type=int, default=100)
    p.add_argument("--runs", type=int, default=20)
    a = p.parse_args()
    result = study(start_seed=a.start_seed, runs=a.runs, output=a.output)
    print(json.dumps({k: v for k,v in result.items() if k != "trials"}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
