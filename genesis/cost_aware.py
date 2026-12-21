"""Cost-aware selection from bounded development comparisons.

An explicit value per validation pass expresses an operator's experimental
utility preference in candidate evaluation units, not money.
"""
from __future__ import annotations


def decide(deltas: list[int], *, acquisition_cost: int,
           acquisition_ceiling: int, future_runs: int) -> dict:
    """Require two favorable seeds and a worst-observed repayment forecast.

    Each delta is the challenger minus baseline utility on one distinct
    acquisition seed. The caller is responsible for provenance and uniqueness.
    The forecast is a conservative heuristic, not a statistical lower bound.
    """
    for name, value, low, high in (
        ("acquisition_cost", acquisition_cost, 0, 10**12),
        ("acquisition_ceiling", acquisition_ceiling, 1, 10**12),
        ("future_runs", future_runs, 1, 1000),
    ):
        if type(value) is not int or not low <= value <= high:
            raise ValueError(f"Invalid {name}")
    if (not isinstance(deltas, list) or len(deltas) > 32
            or any(type(x) is not int or abs(x) > 10**12 for x in deltas)):
        raise ValueError("Invalid acquisition utility deltas")
    if acquisition_cost > acquisition_ceiling:
        raise ValueError("Acquisition exceeded ceiling")
    forecast = min(deltas) * future_runs if deltas else 0
    eligible = len(deltas) >= 2 and min(deltas) > 0 and forecast > acquisition_cost
    return {"use_challenger": eligible, "acquisition_cost": acquisition_cost,
            "acquisition_ceiling": acquisition_ceiling, "future_runs": future_runs,
            "worst_observed_delta": min(deltas) if deltas else None,
            "forecast_incremental_utility": forecast,
            "forecast_net_utility": forecast - acquisition_cost,
            "reason": ("repayment_hurdle_passed" if eligible else
                       "insufficient_replication" if len(deltas) < 2 else
                       "nonpositive_observed_delta" if min(deltas) <= 0 else
                       "repayment_hurdle_not_met")}


def utility(passes: int, evaluations: int, *, value_per_pass: int) -> int:
    for name, value, low, high in (
        ("passes", passes, 0, 1000), ("evaluations", evaluations, 0, 10**9),
        ("value_per_pass", value_per_pass, 1, 10**6),
    ):
        if type(value) is not int or not low <= value <= high:
            raise ValueError(f"Invalid {name}")
    return value_per_pass * passes - evaluations
