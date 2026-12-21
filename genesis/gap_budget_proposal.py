"""Propose a bounded search-budget sensitivity experiment from development events.

The result is advisory. It never runs training, appends a plan, or grants
authorization. Final/holdout fields are not used for selection.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from .autodev import PLAN_SCHEMA, _canonical, _unique_object
from .checkpoint import MAX_EPISODES

MAX_BYTES = 2_000_000


def propose(path: Path, *, observed_budget: int, higher_budget: int,
            episodes: int, seed: int, max_evaluations: int,
            min_failures: int = 2) -> dict:
    for name, value, low, high in (
        ("observed_budget", observed_budget, 1, 9999),
        ("higher_budget", higher_budget, observed_budget + 1 if type(observed_budget) is int else 1, 10000),
        ("episodes", episodes, 1, MAX_EPISODES),
        ("seed", seed, -(2**63), 2**63 - 1),
        ("max_evaluations", max_evaluations, 1, 10**12),
        ("min_failures", min_failures, 1, MAX_EPISODES),
    ):
        if type(value) is not int or not low <= value <= high:
            raise ValueError(f"Invalid {name}")
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError("Expected a real development events file")
    with path.open("rb") as stream:
        raw = stream.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError("Development events exceed byte limit")
    lines = raw.splitlines()
    if not 1 <= len(lines) <= MAX_EPISODES:
        raise ValueError("Invalid event count")
    projected = []
    stats = {d: {"depth": d, "attempts": 0, "failures": 0,
                 "budget_exhausted_failures": 0} for d in range(1, 5)}
    for index, line in enumerate(lines):
        event = json.loads(line, object_pairs_hook=_unique_object)
        if not isinstance(event, dict):
            raise ValueError("Invalid development event")
        episode = event.get("episode")
        depth = event.get("depth")
        solved = event.get("solved_validation")
        used = event.get("evaluations")
        if (type(episode) is not int or episode != index
                or type(depth) is not int or not 1 <= depth <= 4
                or type(solved) is not bool
                or type(used) is not int or not 1 <= used <= observed_budget):
            raise ValueError("Invalid development event")
        projected.append([episode, depth, solved, used])
        row = stats[depth]
        row["attempts"] += 1
        row["failures"] += int(not solved)
        row["budget_exhausted_failures"] += int(not solved and used == observed_budget)
    gaps = sorted((row for row in stats.values() if row["budget_exhausted_failures"] >= min_failures),
                  key=lambda row: (-row["budget_exhausted_failures"], -row["failures"], row["depth"]))
    required = episodes * (observed_budget + higher_budget)
    reason = ("no qualifying budget-exhausted validation gap" if not gaps else
              "proposed pair exceeds workload ceiling" if required > max_evaluations else None)
    tasks = []
    if reason is None:
        for name, budget in (("budget-control", observed_budget), ("budget-increase", higher_budget)):
            tasks.append({"id": name, "priority": 10, "operation": "checkpoint_training",
                          "depends_on": [], "blocked_reason": None, "max_attempts": 1,
                          "config": {"episodes": episodes, "seed": seed,
                                     "budget": budget, "use_macros": True}})
    return {
        "schema": "genesis-gap-budget-proposal-v1",
        "development_projection_sha256": hashlib.sha256(_canonical(projected).encode()).hexdigest(),
        "depth_statistics": list(stats.values()),
        "qualifying_gaps": gaps,
        "required_candidate_evaluations": required,
        "max_evaluations": max_evaluations,
        "reason": reason,
        "proposed_plan": {"schema": PLAN_SCHEMA, "tasks": tasks} if tasks else None,
        "scope": ("Advisory same-seed adaptive-curriculum comparison; not depth-targeted or "
                  "a fixed-task paired benchmark. Development inputs are caller supplied and "
                  "not independently authenticated. No execution or promotion authorization."),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--events", type=Path, required=True)
    for name in ("observed-budget", "higher-budget", "episodes", "seed", "max-evaluations"):
        p.add_argument("--" + name, type=int, required=True)
    p.add_argument("--min-failures", type=int, default=2)
    a = p.parse_args()
    print(json.dumps(propose(a.events, observed_budget=a.observed_budget,
          higher_budget=a.higher_budget, episodes=a.episodes, seed=a.seed,
          max_evaluations=a.max_evaluations, min_failures=a.min_failures), indent=2))


if __name__ == "__main__":
    main()
