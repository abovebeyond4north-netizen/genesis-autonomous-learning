"""Run authorized resource discovery from Genesis development failures, not holdouts."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Iterable

from .resource_discovery import Discovery
from .trainer import run_training


def select_gaps(events: Iterable[dict], minimum_failures: int = 2, max_gaps: int = 2) -> list[dict]:
    if type(minimum_failures) is not int or not 1 <= minimum_failures <= 200:
        raise ValueError("minimum_failures must be between 1 and 200")
    if type(max_gaps) is not int or not 1 <= max_gaps <= 4:
        raise ValueError("max_gaps must be between 1 and 4")
    attempts, failures = Counter(), Counter()
    for event in events:
        depth, solved = event["depth"], event["solved_validation"]
        if type(depth) is not int or depth not in range(1, 5) or type(solved) is not bool:
            raise ValueError("invalid Genesis development event")
        attempts[depth] += 1
        failures[depth] += not solved
    ranked = sorted((d for d in attempts if failures[d] >= minimum_failures),
                    key=lambda d: (-failures[d], d))
    return [{"key": f"synthesis-depth-{d}", "validation_failures": failures[d],
             "development_attempts": attempts[d]} for d in ranked[:max_gaps]]


def learn_resources(registry: Path, ledger: Path, *, episodes: int = 30, seed: int = 0,
                    candidate_budget: int = 80, read_budget: int = 8,
                    minimum_failures: int = 2, max_gaps: int = 2) -> dict:
    if type(episodes) is not int or not 1 <= episodes <= 200:
        raise ValueError("episodes must be between 1 and 200")
    if type(candidate_budget) is not int or not 1 <= candidate_budget <= 500:
        raise ValueError("candidate budget must be between 1 and 500")
    if type(read_budget) is not int or not 1 <= read_budget <= 64:
        raise ValueError("global read budget must be between 1 and 64")
    select_gaps((), minimum_failures, max_gaps)
    with TemporaryDirectory(prefix="genesis-discovery-") as directory:
        output = Path(directory)
        run_training(episodes, seed, candidate_budget, output)
        with (output / "events.jsonl").open(encoding="utf-8") as events:
            gaps = select_gaps((json.loads(line) for line in events), minimum_failures, max_gaps)
    engine = Discovery(registry, ledger)
    try:
        reports = []
        remaining = read_budget
        for gap in gaps:
            if not remaining:
                break
            result = engine.run(gap["key"], budget=remaining)
            remaining -= len(result["reads"])
            reports.append(result)
        return {"seed": seed, "episodes": episodes, "candidate_budget_per_task": candidate_budget,
                "read_budget": read_budget, "reads_used": read_budget - remaining,
                "gaps": gaps, "discovery": reports,
                "unattempted_gaps": [g["key"] for g in gaps[len(reports):]],
                "scope": "Development validation only. Source findings are evidence, not promoted skills."}
    finally:
        engine.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--candidate-budget", type=int, default=80)
    parser.add_argument("--read-budget", type=int, default=8)
    parser.add_argument("--minimum-failures", type=int, default=2)
    parser.add_argument("--max-gaps", type=int, default=2)
    args = parser.parse_args()
    print(json.dumps(learn_resources(**vars(args)), indent=2))


if __name__ == "__main__":
    main()
