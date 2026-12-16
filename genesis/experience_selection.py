"""Rank advisory budget pilots using explicitly supplied, rechecked experience."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import budget_outcome, gap_budget_proposal
from .autodev import _canonical, _unique_object
from .checkpoint import MAX_EPISODES

MAX_HISTORY = 32
MAX_CANDIDATES = 16
MAX_RECEIPT_BYTES = 65536
WIN = "higher_budget_observed_dominance"
LOSS = "control_observed_dominance"
TIE = "observed_tie"


def _recheck(plan: Path, workdir: Path, receipt: Path) -> dict:
    receipt = Path(receipt)
    if receipt.is_symlink() or not receipt.is_file():
        raise ValueError("Expected a real retained receipt")
    with receipt.open("rb") as stream:
        raw = stream.read(MAX_RECEIPT_BYTES + 1)
    if len(raw) > MAX_RECEIPT_BYTES:
        raise ValueError("Receipt exceeds byte limit")
    retained = json.loads(raw, object_pairs_hook=_unique_object)
    current = budget_outcome.analyze(plan, workdir)
    if _canonical(retained) != _canonical(current):
        raise ValueError("Retained receipt does not match current checkpoint analysis")
    return current["report"]


def _metrics(report: dict) -> str:
    # Ignore full-file provenance hashes (which include report-only fields).
    return _canonical({
        name: {k: v for k, v in report[name].items() if k != "checkpoint_sha256"}
        for name in ("control", "higher_budget")
    })


def _rank(rows: dict[int, dict[int, dict[str, str]]], budgets: list[int],
          *, observed_budget: int, episodes: int, seed: int,
          max_evaluations: int) -> list[dict]:
    result = []
    for budget in budgets:
        history = rows.get(budget, {})
        conflicts = sorted(s for s, observations in history.items() if len(observations) != 1)
        outcomes = [next(iter(obs.values())) for obs in history.values() if len(obs) == 1]
        wins, losses = outcomes.count(WIN), outcomes.count(LOSS)
        ties = outcomes.count(TIE)
        cost = episodes * (observed_budget + budget)
        if conflicts:
            status, priority = "conflicting_history", None
        elif cost > max_evaluations:
            status, priority = "over_ceiling", None
        elif seed in history:
            status, priority = "already_observed_seed", None
        elif wins >= 2 and wins + ties == len(outcomes):
            status, priority = "replicated_favorable_observations", 0
        elif losses >= 2 and losses + ties == len(outcomes):
            status, priority = "deprioritized_control_dominance", None
        elif not outcomes:
            status, priority = "unexplored", 1
        else:
            status, priority = "inconclusive_or_mixed", 2
        result.append({
            "higher_budget": budget, "status": status, "priority": priority,
            "required_candidate_evaluations": cost,
            "distinct_historical_seeds": len(history), "conflicting_seeds": conflicts,
            "favorable_seeds": wins, "unfavorable_seeds": losses, "tie_seeds": ties,
            "tradeoff_seeds": len(outcomes) - wins - losses - ties,
        })
    return sorted(result, key=lambda row: (row["priority"] is None,
                  row["priority"] if row["priority"] is not None else 99,
                  row["required_candidate_evaluations"], row["higher_budget"]))


def select(events: Path, history: list[tuple[Path, Path, Path]], *,
           observed_budget: int, candidate_budgets: list[int], episodes: int,
           seed: int, max_evaluations: int, min_failures: int = 2) -> dict:
    for name, value, low, high in (
        ("observed_budget", observed_budget, 1, 9999),
        ("episodes", episodes, 1, MAX_EPISODES),
        ("seed", seed, -(2**63), 2**63 - 1),
        ("max_evaluations", max_evaluations, 1, 10**12),
        ("min_failures", min_failures, 1, MAX_EPISODES),
    ):
        if type(value) is not int or not low <= value <= high:
            raise ValueError(f"Invalid {name}")
    if (not isinstance(candidate_budgets, list) or not 1 <= len(candidate_budgets) <= MAX_CANDIDATES
            or any(type(b) is not int or not observed_budget < b <= 10000 for b in candidate_budgets)
            or len(set(candidate_budgets)) != len(candidate_budgets)):
        raise ValueError("Invalid candidate budgets")
    if not isinstance(history, list) or len(history) > MAX_HISTORY:
        raise ValueError("Invalid history count")
    rows: dict[int, dict[int, dict[str, str]]] = {}
    ignored = 0
    for plan, workdir, receipt in history:
        report = _recheck(plan, workdir, receipt)
        a, b = report["control_config"], report["higher_budget_config"]
        if (a["budget"] != observed_budget or a["episodes"] != episodes
                or a["use_macros"] is not True or b["budget"] not in candidate_budgets):
            ignored += 1
            continue
        rows.setdefault(b["budget"], {}).setdefault(a["seed"], {})[
            _metrics(report)] = report["comparison"]
    ranked = _rank(rows, candidate_budgets, observed_budget=observed_budget,
                   episodes=episodes, seed=seed, max_evaluations=max_evaluations)
    chosen = next((row for row in ranked if row["priority"] is not None), None)
    proposal = None
    if chosen is not None:
        proposal = gap_budget_proposal.propose(
            events, observed_budget=observed_budget, higher_budget=chosen["higher_budget"],
            episodes=episodes, seed=seed, max_evaluations=max_evaluations,
            min_failures=min_failures)
    return {
        "schema": "genesis-experience-selection-v1",
        "ranked_candidates": ranked, "ignored_history_count": ignored,
        "selected_budget": chosen["higher_budget"] if proposal and proposal["proposed_plan"] else None,
        "proposal": proposal,
        "reason": ("no eligible candidate" if chosen is None else proposal["reason"]),
        "scope": ("Advisory only. Explicit local histories rechecked against current source "
                  "identity and checkpoint content; no independent authentication. Distinct "
                  "seeds are not independent reviewers or fixed-task comparisons. No execution, "
                  "permission change, or promotion."),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--events", type=Path, required=True)
    p.add_argument("--history", nargs=3, action="append", type=Path, default=[],
                   metavar=("PLAN", "WORKDIR", "RECEIPT"))
    p.add_argument("--candidate-budgets", nargs="+", type=int, required=True)
    for name in ("observed-budget", "episodes", "seed", "max-evaluations"):
        p.add_argument("--" + name, type=int, required=True)
    p.add_argument("--min-failures", type=int, default=2)
    a = p.parse_args()
    print(json.dumps(select(**vars(a)), indent=2))


if __name__ == "__main__":
    main()
