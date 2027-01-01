"""Frozen follow-up to the negative experience pilot, with fresh seed partitions."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from . import autodev, checkpoint, cost_aware, experience_pilot as previous

EPISODES = 12
CONTROL = 8
BASELINE = 16
CHALLENGER = 32
ACQUISITION_SEEDS = (41, 42)
EVALUATION_SEEDS = (51, 52, 53, 54)
ACQUISITION_CEILING = 2 * EPISODES * (2 * CONTROL + BASELINE + CHALLENGER)
EVALUATION_CEILING = EPISODES * (CONTROL + CHALLENGER)


def _run_arm(root: Path, seed: int, budget: int, value: int) -> dict:
    report, _ = previous._pilot(root, previous._plan(seed, budget))
    cost = previous._cost(report)
    if cost > EPISODES * (CONTROL + budget):
        raise RuntimeError("Unexpected candidate evaluation cost")
    passes = report["higher_budget"]["validation_passes"]
    return {"budget": budget, "validation_passes": passes,
            "candidate_evaluations": cost, "utility": cost_aware.utility(
                passes, cost, value_per_pass=value)}


def run(*, value_per_pass: int) -> dict:
    # Validate before starting work; the utility preference is explicit.
    cost_aware.utility(0, 0, value_per_pass=value_per_pass)
    if (previous.EPISODES != EPISODES or previous.CONTROL_BUDGET != CONTROL
            or set(ACQUISITION_SEEDS + EVALUATION_SEEDS) &
            set(previous.HISTORY_SEEDS + previous.EVALUATION_SEEDS + (previous.DEVELOPMENT_SEED,))):
        raise ValueError("Frozen experiment contract changed")
    with TemporaryDirectory(prefix="genesis-cost-pilot-") as directory:
        root = Path(directory)
        history = []
        spent = 0
        # Account for both acquisition arms before running either.
        pair_ceiling = EPISODES * (2 * CONTROL + BASELINE + CHALLENGER)
        for seed in ACQUISITION_SEEDS:
            if spent + pair_ceiling > ACQUISITION_CEILING:
                break
            a = _run_arm(root / f"acq-base-{seed}", seed, BASELINE, value_per_pass)
            b = _run_arm(root / f"acq-challenge-{seed}", seed, CHALLENGER, value_per_pass)
            spent += a["candidate_evaluations"] + b["candidate_evaluations"]
            history.append({"seed": seed, "baseline": a, "challenger": b,
                            "utility_delta": b["utility"] - a["utility"]})
        decision = cost_aware.decide([h["utility_delta"] for h in history],
                                    acquisition_cost=spent, acquisition_ceiling=ACQUISITION_CEILING,
                                    future_runs=len(EVALUATION_SEEDS))
        chosen = CHALLENGER if decision["use_challenger"] else BASELINE
        rows = []
        for seed in EVALUATION_SEEDS:
            a = _run_arm(root / f"eval-base-{seed}", seed, BASELINE, value_per_pass)
            b = _run_arm(root / f"eval-selected-{seed}", seed, chosen, value_per_pass)
            if max(a["candidate_evaluations"], b["candidate_evaluations"]) > EVALUATION_CEILING:
                raise RuntimeError("Evaluation ceiling exceeded")
            rows.append({"seed": seed, "baseline": a, "selected": b})
        base_utility = sum(row["baseline"]["utility"] for row in rows)
        selected_utility = sum(row["selected"]["utility"] for row in rows)
        report = {"schema": "genesis-cost-aware-pilot-v1",
                  "prior_protocol": "genesis-experience-pilot-v1",
                  "value_per_pass": value_per_pass, "episodes": EPISODES,
                  "acquisition_seeds": list(ACQUISITION_SEEDS),
                  "evaluation_seeds": list(EVALUATION_SEEDS),
                  "acquisition_ceiling": ACQUISITION_CEILING,
                  "evaluation_ceiling_per_arm": EVALUATION_CEILING,
                  "acquisition": history, "decision": decision, "selected_budget": chosen,
                  "evaluation": rows,
                  "baseline_evaluation_cost": sum(r["baseline"]["candidate_evaluations"] for r in rows),
                  "selected_evaluation_cost": sum(r["selected"]["candidate_evaluations"] for r in rows),
                  "baseline_validation_passes": sum(r["baseline"]["validation_passes"] for r in rows),
                  "selected_validation_passes": sum(r["selected"]["validation_passes"] for r in rows),
                  "baseline_utility": base_utility,
                  "selected_utility_before_acquisition": selected_utility,
                  "selected_utility_after_acquisition": selected_utility - spent,
                  "net_incremental_utility": selected_utility - spent - base_utility,
                  "scope": ("Frozen development-only two-candidate study. The baseline is fixed "
                            "from the previous study, not selected on fresh evaluation results. "
                            "No fixed-task causal comparison or independent evaluation. "
                            "Utility is an explicit experimental preference, not financial value.")}
        return {"report": report, "sha256": autodev._digest(report)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--value-per-pass", type=int, required=True)
    a = p.parse_args()
    print(json.dumps(run(value_per_pass=a.value_per_pass), indent=2))


if __name__ == "__main__":
    main()
