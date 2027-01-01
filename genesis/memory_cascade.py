"""Frozen paired test of whether preserved macro access has causal effect."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean
from time import perf_counter_ns

from .checkpoint import _digest
from .nonstationary import PHASE_MOTIFS, _specs, _task
from .skills import SkillLibrary
from .synth import synthesize


def _run_panel(library, specs, motifs, budget, *, train=False, access=True):
    before = tuple(p.ops for p in library.macros())
    offered = library.macros() if access else ()
    passed = evaluated = expanded = macro_uses = validated = 0
    records = []
    for spec in specs:
        challenge, judge = _task(spec, motifs)
        result = synthesize(challenge, offered, budget)
        valid = judge.validation_accuracy(result.program) == 1.0 if train else None
        final = judge.final_accuracy(result.program)
        if train and valid:
            validated += 1
            if access and result.program is not None:
                library.add(result.program)
                offered = library.macros()
        passed += final == 1.0
        evaluated += result.evaluated
        expanded += result.expanded
        macro_uses += result.macro_uses
        records.append((valid, final, result.evaluated, result.expanded,
                        result.macro_uses, result.program.ops if result.program else None))
    after = tuple(p.ops for p in library.macros())
    if not train and before != after:
        raise AssertionError("Evaluation changed memory")
    return {"tasks": len(specs), "passed": passed,
            "validated": validated if train else None,
            "offered_macros": len(before) if access else 0,
            "macro_uses": macro_uses, "candidate_evaluations": evaluated,
            "expanded": expanded, "task_digest": _digest((specs, motifs)),
            "outcome_digest": _digest(records)}


def _trial(seed, train_tasks, eval_tasks, budget):
    training = [_specs(seed, "cascade-train", p, train_tasks, (1, 2, 3, 4)) for p in range(2)]
    fresh = [_specs(seed, "cascade-fresh", p, eval_tasks, (2, 3, 4)) for p in range(2)]
    retention = _specs(seed, "cascade-retention", 0, eval_tasks, (2, 3, 4))
    flat = retention + [x for blocks in (training, fresh) for block in blocks for x in block]
    if len({x[0] for x in flat}) != len(flat):
        raise AssertionError("Task seed collision")
    persistent, reset, no_macro = SkillLibrary(), SkillLibrary(), SkillLibrary()
    phases = []
    for phase, motifs in enumerate(PHASE_MOTIFS):
        if phase == 1:
            reset = SkillLibrary()
        started = perf_counter_ns()
        ptrain = _run_panel(persistent, training[phase], motifs, budget, train=True)
        preserved = len(persistent)
        full_fresh = _run_panel(persistent, fresh[phase], motifs, budget)
        masked_fresh = _run_panel(persistent, fresh[phase], motifs, budget, access=False)
        full_retention = _run_panel(persistent, retention, PHASE_MOTIFS[0], budget)
        masked_retention = _run_panel(persistent, retention, PHASE_MOTIFS[0], budget, access=False)
        p_elapsed = perf_counter_ns() - started
        rtrain = _run_panel(reset, training[phase], motifs, budget, train=True)
        ntrain = _run_panel(no_macro, training[phase], motifs, budget, train=True, access=False)
        r_fresh = _run_panel(reset, fresh[phase], motifs, budget)
        n_fresh = _run_panel(no_macro, fresh[phase], motifs, budget, access=False)
        for a, b in ((full_fresh, masked_fresh), (full_retention, masked_retention),
                     (full_fresh, r_fresh), (full_fresh, n_fresh)):
            if a["task_digest"] != b["task_digest"]:
                raise AssertionError("Unmatched paired tasks")
        phases.append({"phase": phase + 1, "preserved_skills": preserved,
                       "skill_digest": _digest(tuple(p.ops for p in persistent.macros())),
                       "persistent": {"training": ptrain, "fresh": full_fresh,
                                      "retention": full_retention, "elapsed_ns": p_elapsed},
                       "access_masked": {"fresh": masked_fresh, "retention": masked_retention},
                       "reset_at_shift": {"training": rtrain, "fresh": r_fresh},
                       "no_macro": {"training": ntrain, "fresh": n_fresh}})
    return {"seed": seed, "phases": phases}


def _paired(trials, panel, eval_tasks):
    deltas, full_work, masked_work, uses = [], 0, 0, 0
    for trial in trials:
        phase = trial["phases"][1]
        full, masked = phase["persistent"][panel], phase["access_masked"][panel]
        deltas.append((full["passed"] - masked["passed"]) / eval_tasks)
        full_work += full["candidate_evaluations"]
        masked_work += masked["candidate_evaluations"]
        uses += full["macro_uses"]
    return {"mean_pass_delta": mean(deltas), "per_seed_delta": deltas,
            "wins": sum(x > 0 for x in deltas), "ties": sum(x == 0 for x in deltas),
            "losses": sum(x < 0 for x in deltas), "macro_uses": uses,
            "full_candidates": full_work, "masked_candidates": masked_work,
            "candidate_ratio": full_work / masked_work}


def study(start_seed=600, runs=10, train_tasks=20, eval_tasks=30, budget=300,
          output=None):
    for name, value, lo, hi in (("start_seed", start_seed, 0, 2**31 - 11),
                                ("runs", runs, 1, 10), ("train_tasks", train_tasks, 1, 20),
                                ("eval_tasks", eval_tasks, 1, 30), ("budget", budget, 1, 300)):
        if type(value) is not int or not lo <= value <= hi:
            raise ValueError(f"{name} outside bounded range")
    started = perf_counter_ns()
    trials = [_trial(seed, train_tasks, eval_tasks, budget)
              for seed in range(start_seed, start_seed + runs)]
    fresh, retention = (_paired(trials, p, eval_tasks) for p in ("fresh", "retention"))
    best = max(fresh["mean_pass_delta"], retention["mean_pass_delta"])
    ratio = max(fresh["candidate_ratio"], retention["candidate_ratio"])
    uses = fresh["macro_uses"] + retention["macro_uses"]
    if uses and best >= .05 and ratio <= 1.10:
        classification = "causal_benefit"
    elif best <= -.05:
        classification = "harm"
    elif abs(best) <= .01 and ratio > 1.10:
        classification = "overhead"
    else:
        classification = "null_or_mixed"
    source = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    result = {"protocol": "memory-effect-cascade-v1", "source_digest": source,
            "config": {"start_seed": start_seed, "runs": runs,
                       "train_tasks": train_tasks, "eval_tasks": eval_tasks, "budget": budget},
            "phase2_full_vs_masked": {"fresh": fresh, "retention": retention},
            "classification": classification, "elapsed_ns": perf_counter_ns() - started,
            "trials": trials,
            "limitations": "Synthetic same-operator DSL; same-operator internal evaluation; descriptive thresholds; candidate cap not matched wall-time cap."}
    if output is not None:
        path = Path(output)
        if path.exists() or path.is_symlink():
            raise FileExistsError("Use a fresh output file")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2, allow_nan=False)
            handle.write("\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = study(output=args.output)
    print(json.dumps({k: v for k, v in result.items() if k != "trials"},
                     sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
