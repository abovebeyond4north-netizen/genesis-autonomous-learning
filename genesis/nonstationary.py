"""Bounded task-law-shift study with persistent, reset and no-memory arms."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
from statistics import mean, stdev
from time import perf_counter_ns

from .checkpoint import _digest
from .longitudinal import _source_identity
from .skills import SkillLibrary
from .synth import synthesize
from .tasks import make_task

ARMS = ("persistent", "reset_at_shift", "no_macro")
PHASE_MOTIFS = (
    (("inc", "rotl"), ("double", "inc")),
    (("dec", "invert"), ("xor1", "dec")),
)


def _specs(seed, stream, phase, count, depths):
    specs = []
    for i in range(count):
        raw = f"genesis-nonstationarity-v1:{seed}:{stream}:{phase}:{i}".encode()
        task_seed = int.from_bytes(hashlib.sha256(raw).digest(), "big")
        depth = random.Random(task_seed ^ 0x51F7).choice(depths)
        specs.append((task_seed, depth, i))
    return specs


def _task(spec, motifs):
    seed, depth, i = spec
    return make_task(random.Random(seed), depth, i, motifs=motifs)


def _panel(library, specs, motifs, budget, training, use_macros):
    before = tuple(p.ops for p in library.macros())
    passed = validated = candidates = expanded = 0
    failures, records = [], []
    for spec in specs:
        challenge, judge = _task(spec, motifs)
        result = synthesize(challenge, library.macros() if use_macros else (), budget)
        ok = judge.validation_accuracy(result.program) == 1.0 if training else None
        final = judge.final_accuracy(result.program)
        if training and ok:
            validated += 1
            if use_macros and result.program is not None:
                library.add(result.program)
        passed += final == 1.0
        candidates += result.evaluated
        expanded += result.expanded
        if final != 1.0:
            failures.append(spec[2])
        if not 1 <= result.evaluated <= budget:
            raise AssertionError("Candidate budget exceeded")
        records.append((ok, final, result.evaluated, result.expanded,
                        result.program.ops if result.program else None))
    after = tuple(p.ops for p in library.macros())
    if not training and before != after:
        raise AssertionError("Evaluation changed memory")
    return {"tasks": len(specs), "passed": passed,
            "validated": validated if training else None,
            "candidate_evaluations": candidates, "expanded": expanded,
            "failed_indices": failures, "task_digest": _digest((specs, motifs)),
            "outcome_digest": _digest(records)}


def _trial(seed, train_tasks, eval_tasks, budget):
    training = [_specs(seed, "train", p, train_tasks, (1, 2, 3, 4)) for p in range(2)]
    fresh = [_specs(seed, "fresh", p, eval_tasks, (2, 3, 4)) for p in range(2)]
    retention = _specs(seed, "retention", 0, eval_tasks, (2, 3, 4))
    all_specs = retention + [v for blocks in (training, fresh) for block in blocks for v in block]
    if len({v[0] for v in all_specs}) != len(all_specs):
        raise AssertionError("Task seed collision")
    libraries = {arm: SkillLibrary() for arm in ARMS}
    phases = []
    for phase, motifs in enumerate(PHASE_MOTIFS):
        order = ARMS[(seed + phase) % len(ARMS):] + ARMS[:(seed + phase) % len(ARMS)]
        rows = {}
        for arm in order:
            started = perf_counter_ns()
            if phase == 1 and arm == "reset_at_shift":
                libraries[arm] = SkillLibrary()
            library = libraries[arm]
            use_macros = arm != "no_macro"
            before = len(library)
            train = _panel(library, training[phase], motifs, budget, True, use_macros)
            skills = tuple(p.ops for p in library.macros())
            current = _panel(library, fresh[phase], motifs, budget, False, use_macros)
            old = _panel(library, retention, PHASE_MOTIFS[0], budget, False, use_macros)
            if tuple(p.ops for p in library.macros()) != skills:
                raise AssertionError("Evaluation changed ordered skills")
            rows[arm] = {"before_skills": before, "skills": len(library),
                         "skill_digest": _digest(skills), "training": train,
                         "fresh": current, "retention": old,
                         "elapsed_ns": perf_counter_ns() - started}
        for panel in ("training", "fresh", "retention"):
            if len({row[panel]["task_digest"] for row in rows.values()}) != 1:
                raise AssertionError("Unmatched tasks")
        if phase == 0:
            for key in ("before_skills", "skills", "skill_digest", "training", "fresh", "retention"):
                if rows["persistent"][key] != rows["reset_at_shift"][key]:
                    raise AssertionError("Pre-shift memory controls diverged")
        phases.append({"phase": phase + 1, "order": list(order), "arms": rows})
    return {"seed": seed, "phases": phases}


def _comparison(trials, control, eval_tasks):
    deltas = []
    for trial in trials:
        rows = trial["phases"][1]["arms"]
        deltas.append((rows["persistent"]["fresh"]["passed"] -
                       rows[control]["fresh"]["passed"]) / eval_tasks)
    p_work = sum(t["phases"][1]["arms"]["persistent"]["fresh"]["candidate_evaluations"]
                 for t in trials)
    c_work = sum(t["phases"][1]["arms"][control]["fresh"]["candidate_evaluations"]
                 for t in trials)
    return {"mean_delta": mean(deltas),
            "sample_sd": stdev(deltas) if len(deltas) > 1 else None,
            "wins": sum(d > 0 for d in deltas), "ties": sum(d == 0 for d in deltas),
            "losses": sum(d < 0 for d in deltas), "per_seed_delta": deltas,
            "persistent_candidates": p_work, "control_candidates": c_work,
            "candidate_ratio": p_work / c_work}


def study(start_seed=500, runs=10, train_tasks=20, eval_tasks=30, budget=300, output=None):
    for name, value, low, high in (
            ("start_seed", start_seed, 0, 2**31 - 11), ("runs", runs, 1, 10),
            ("train_tasks", train_tasks, 1, 20), ("eval_tasks", eval_tasks, 1, 30),
            ("budget", budget, 1, 300)):
        if type(value) is not int or not low <= value <= high:
            raise ValueError(f"{name} outside bounded range")
    path = Path(output) if output is not None else None
    if path is not None and (path.exists() or path.is_symlink()):
        raise FileExistsError("Use a fresh output file")
    identity = _source_identity()
    identity["sources"]["nonstationary.py"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    trials = [_trial(seed, train_tasks, eval_tasks, budget)
              for seed in range(start_seed, start_seed + runs)]
    reset = _comparison(trials, "reset_at_shift", eval_tasks)
    no_macro = _comparison(trials, "no_macro", eval_tasks)
    if reset["mean_delta"] >= 0.05 and reset["candidate_ratio"] <= 1.10:
        classification = "benefit"
    elif reset["mean_delta"] <= -0.05:
        classification = "harm"
    else:
        classification = "null"
    trajectory = []
    for phase in range(2):
        arms = {}
        for arm in ARMS:
            rows = [t["phases"][phase]["arms"][arm] for t in trials]
            arms[arm] = {
                "mean_skills": mean(r["skills"] for r in rows),
                "fresh_rate": mean(r["fresh"]["passed"] / eval_tasks for r in rows),
                "retention_rate": mean(r["retention"]["passed"] / eval_tasks for r in rows),
                "training_candidates": sum(r["training"]["candidate_evaluations"] for r in rows),
                "fresh_candidates": sum(r["fresh"]["candidate_evaluations"] for r in rows),
                "retention_candidates": sum(r["retention"]["candidate_evaluations"] for r in rows),
                "elapsed_ns": sum(r["elapsed_ns"] for r in rows),
            }
        trajectory.append({"phase": phase + 1, "arms": arms})
    result = {
        "protocol": "nonstationarity-v1", "identity": identity,
        "config": {"start_seed": start_seed, "runs": runs, "train_tasks": train_tasks,
                   "eval_tasks": eval_tasks, "budget": budget},
        "phase2_vs_reset": reset, "phase2_vs_no_macro": no_macro,
        "classification": classification, "trajectory": trajectory, "trials": trials,
        "limitations": ("Synthetic same-operator DSL; motif-frequency shift rather than new primitives; "
                        "descriptive thresholds; candidate cap not matched wall-time cap."),
    }
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write("\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = study(output=args.output)
    print(json.dumps({k: v for k, v in result.items() if k != "trials"},
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
