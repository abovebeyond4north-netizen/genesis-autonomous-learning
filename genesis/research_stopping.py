"""Early stopping for the frozen strict-repayment acquisition policy.

A negative prefix cannot be repaired by additional observations under a
require-all-positive, worst-observed-delta repayment rule. This module is
advisory: it neither executes experiments nor changes the frozen studies.
"""
from __future__ import annotations

from . import cost_aware


def next_step(deltas: list[int], *, acquisition_cost: int,
              acquisition_ceiling: int, future_runs: int,
              next_pair_ceiling: int, required_seeds: int = 2) -> dict:
    if type(required_seeds) is not int or not 2 <= required_seeds <= 32:
        raise ValueError("Invalid required_seeds")
    if type(next_pair_ceiling) is not int or not 1 <= next_pair_ceiling <= 10**12:
        raise ValueError("Invalid next_pair_ceiling")
    assessment = cost_aware.decide(
        deltas, acquisition_cost=acquisition_cost,
        acquisition_ceiling=acquisition_ceiling, future_runs=future_runs)
    if len(deltas) > required_seeds:
        raise ValueError("Too many acquisition observations")
    remaining = acquisition_ceiling - acquisition_cost
    if deltas and min(deltas) <= 0:
        action, reason = "stop", "nonpositive_observation_irreversible"
    elif deltas and min(deltas) * future_runs <= acquisition_cost:
        action, reason = "stop", "repayment_impossible_under_frozen_rule"
    elif len(deltas) == required_seeds:
        if assessment["use_challenger"]:
            action, reason = "evaluate_challenger", "repayment_hurdle_passed"
        else:
            action, reason = "stop", "repayment_hurdle_not_met"
    elif next_pair_ceiling > remaining:
        action, reason = "stop", "insufficient_remaining_acquisition_budget"
    else:
        action, reason = "acquire_next_pair", "additional_observation_permitted"
    return {"action": action, "reason": reason,
            "observations": len(deltas), "required_seeds": required_seeds,
            "acquisition_cost": acquisition_cost,
            "remaining_acquisition_budget": remaining,
            "next_pair_ceiling": next_pair_ceiling,
            "future_runs": future_runs,
            "scope": "Advisory stopping under the frozen strict repayment rule; not a general research impossibility claim."}


def audit_frozen(receipt: dict) -> dict:
    """Retrospective prefix audit of the preserved two-seed cost-aware study."""
    from .autodev import _digest
    if (not isinstance(receipt, dict) or set(receipt) != {"report", "sha256"}
            or _digest(receipt["report"]) != receipt["sha256"]
            or receipt["sha256"] !=
               "ea0a4918d7e6e8b37dd971199564a4d821aaa16022029772adf165d7e8c9ac52"):
        raise ValueError("Expected the exact frozen cost-aware receipt")
    report = receipt["report"]
    history = report["acquisition"]
    # Frozen protocol: 12 episodes, control 8 twice, baseline 16, challenger 32.
    pair_ceiling = 12 * (2 * 8 + 16 + 32)
    spent = 0
    deltas = []
    prefixes = []
    for row in history:
        spent += row["baseline"]["candidate_evaluations"] + row["challenger"]["candidate_evaluations"]
        deltas.append(row["utility_delta"])
        step = next_step(deltas, acquisition_cost=spent,
                         acquisition_ceiling=report["acquisition_ceiling"],
                         future_runs=len(report["evaluation_seeds"]),
                         next_pair_ceiling=pair_ceiling)
        prefixes.append({"seed": row["seed"], **step})
        if step["action"] != "acquire_next_pair":
            break
    actual = report["decision"]["acquisition_cost"]
    return {"schema": "genesis-stopping-retrospective-v1",
            "frozen_receipt_sha256": receipt["sha256"],
            "observed_actual_acquisition_cost": actual,
            "counterfactual_prefix_cost": spent,
            "counterfactual_avoided_candidate_evaluations": actual - spent,
            "prefixes": prefixes,
            "scope": "Retrospective replay of already observed costs, not a new prospective experiment or independently verified savings."}
