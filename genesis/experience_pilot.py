"""Frozen, bounded development-only comparison of experience and cold selection.

This opt-in pilot is not an independent evaluator, a fixed-task causal study,
or evidence of general learning improvement. No external resources are used.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from . import autodev, budget_outcome, checkpoint, experience_selection, plan_audit

CONTROL_BUDGET = 8
CANDIDATES = (16, 32, 64)
EPISODES = 12
CEILING = EPISODES * (CONTROL_BUDGET + max(CANDIDATES))
DEVELOPMENT_SEED = 7
HISTORY_SEEDS = (11, 12)
EVALUATION_SEEDS = (21, 22, 23)


def _plan(seed: int, budget: int) -> dict:
    return {"schema": autodev.PLAN_SCHEMA, "tasks": [
        {"id": name, "priority": 10, "operation": "checkpoint_training",
         "depends_on": [], "blocked_reason": None, "max_attempts": 1,
         "config": {"episodes": EPISODES, "seed": seed, "budget": value,
                    "use_macros": True}}
        for name, value in (("budget-control", CONTROL_BUDGET), ("budget-increase", budget))
    ]}


def _pilot(root: Path, plan: dict) -> tuple[dict, tuple[Path, Path, Path]]:
    root.mkdir()
    plan_path, work = root / "plan.json", root / "work"
    plan_path.write_text(json.dumps(plan), encoding="utf-8")
    audit = plan_audit.audit_plan(plan_path, max_evaluations=CEILING)
    if not audit["within_ceiling"]:
        raise ValueError("Pilot exceeds frozen workload ceiling")
    receipt = autodev.run_plan(plan_path, root / "state.sqlite", work, max_tasks=2)
    if receipt["counts"] != {"queued": 0, "completed": 2, "failed": 0}:
        raise RuntimeError("Pilot did not complete both tasks")
    outcome = budget_outcome.analyze(plan_path, work)
    retained = budget_outcome.retain(outcome, root)
    return outcome["report"], (plan_path, work, retained)


def _cost(report: dict) -> int:
    return report["control"]["candidate_evaluations"] + report["higher_budget"]["candidate_evaluations"]


def _arm(root: Path, selection: dict) -> dict:
    if selection["selected_budget"] is None:
        return {"selected_budget": None, "abstained": True, "candidate_evaluations": 0,
                "reason": selection["reason"]}
    report, _ = _pilot(root, selection["proposal"]["proposed_plan"])
    return {"selected_budget": selection["selected_budget"], "abstained": False,
            "candidate_evaluations": _cost(report),
            "control_validation_passes": report["control"]["validation_passes"],
            "higher_budget_validation_passes": report["higher_budget"]["validation_passes"],
            "delta_validation_passes": report["delta_validation_passes"],
            "comparison": report["comparison"],
            "same_depth_counts": report["same_depth_counts"]}


def run() -> dict:
    """Run the frozen study in a private temporary directory, return public metrics."""
    with TemporaryDirectory(prefix="genesis-experience-pilot-") as directory:
        root = Path(directory)
        development_path = root / "development.json"
        development = checkpoint.run_checkpointed(
            development_path, EPISODES, DEVELOPMENT_SEED, CONTROL_BUDGET)
        events = root / "events.jsonl"
        # Project only development fields; final scores never enter selection.
        fields = ("episode", "depth", "solved_validation", "evaluations")
        events.write_text("".join(json.dumps({k: e[k] for k in fields}) + "\n"
                          for e in checkpoint._read(development_path)["events"]), encoding="utf-8")
        history = []
        acquisition_cost = 0
        historical_rows = []
        for budget in CANDIDATES:
            for seed in HISTORY_SEEDS:
                outcome, evidence = _pilot(root / f"history-{budget}-{seed}", _plan(seed, budget))
                history.append(evidence)
                acquisition_cost += _cost(outcome)
                historical_rows.append({"seed": seed, "budget": budget,
                    "comparison": outcome["comparison"],
                    "delta_validation_passes": outcome["delta_validation_passes"],
                    "candidate_evaluations": _cost(outcome)})
        rows = []
        for seed in EVALUATION_SEEDS:
            args = dict(observed_budget=CONTROL_BUDGET, candidate_budgets=list(CANDIDATES),
                        episodes=EPISODES, seed=seed, max_evaluations=CEILING, min_failures=1)
            cold = experience_selection.select(events, [], **args)
            warm = experience_selection.select(events, history, **args)
            # Neither arm's evaluation outcomes become history for any selection.
            rows.append({"seed": seed, "cold": _arm(root / f"cold-{seed}", cold),
                         "warm": _arm(root / f"warm-{seed}", warm)})
        totals = {}
        for name in ("cold", "warm"):
            arms = [row[name] for row in rows]
            completed = [arm for arm in arms if not arm["abstained"]]
            evaluations = sum(arm["candidate_evaluations"] for arm in arms)
            totals[name] = {"completed": len(completed), "abstained": len(arms) - len(completed),
                "evaluation_candidate_evaluations": evaluations,
                "acquisition_candidate_evaluations": acquisition_cost if name == "warm" else 0,
                "total_candidate_evaluations_including_shared_development":
                    evaluations + development["total_candidate_evaluations"] +
                    (acquisition_cost if name == "warm" else 0),
                "higher_budget_validation_passes": sum(a["higher_budget_validation_passes"] for a in completed),
                "delta_validation_passes": sum(a["delta_validation_passes"] for a in completed)}
        comparable = [row for row in rows if not row["cold"]["abstained"] and not row["warm"]["abstained"]]
        differences = [row["warm"]["higher_budget_validation_passes"] -
                       row["cold"]["higher_budget_validation_passes"] for row in comparable]
        report = {"schema": "genesis-experience-pilot-v1", "episodes_per_run": EPISODES,
                  "control_budget": CONTROL_BUDGET, "candidate_budgets": list(CANDIDATES),
                  "evaluation_ceiling_per_arm_per_seed": CEILING,
                  "development_seed": DEVELOPMENT_SEED, "history_seeds": list(HISTORY_SEEDS),
                  "evaluation_seeds": list(EVALUATION_SEEDS),
                  "shared_development_evaluations": development["total_candidate_evaluations"],
                  "history": historical_rows, "evaluation": rows, "totals": totals,
                  "comparable_seed_count": len(comparable),
                  "warm_minus_cold_validation_passes_on_comparable_seeds": sum(differences),
                  "warm_wins": sum(d > 0 for d in differences),
                  "cold_wins": sum(d < 0 for d in differences),
                  "ties": sum(d == 0 for d in differences),
                  "scope": ("Equal per-arm evaluation ceilings, not equal actual or lifecycle cost. "
                            "Warm acquisition cost is charged separately. Development-only adaptive "
                            "task sequences may differ; no independent holdout, causal conclusion, "
                            "statistical significance, or promotion.")}
        return {"report": report, "sha256": autodev._digest(report)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    print(json.dumps(run(), indent=2))


if __name__ == "__main__":
    main()
