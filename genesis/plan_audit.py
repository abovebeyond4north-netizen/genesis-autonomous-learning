"""Read-only, deterministic preflight for bounded Genesis training plans.

Candidate evaluation budgets are work-unit ceilings, not time or currency.
This module never runs a task, reads a ledger, or authorizes execution.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .autodev import _read_plan, _canonical


def audit_plan(path: Path, *, max_evaluations: int) -> dict:
    """Evaluate a complete plan from empty state, including retry ceilings."""
    if type(max_evaluations) is not int or not 1 <= max_evaluations <= 10**12:
        raise ValueError("Evaluation ceiling outside bounded range")
    tasks, digest = _read_plan(Path(path))
    by_id = {task["id"]: task for task in tasks}
    cache: dict[str, tuple[str, ...]] = {}

    def blockers(task_id: str) -> tuple[str, ...]:
        if task_id not in cache:
            task = by_id[task_id]
            roots = {task_id} if task["blocked_reason"] is not None else set()
            for dependency in task["depends_on"]:
                roots.update(blockers(dependency))
            cache[task_id] = tuple(sorted(roots))
        return cache[task_id]

    rows = []
    groups: dict[str, list[str]] = {}
    total = reachable = 0
    for task in sorted(tasks, key=lambda item: (-item["priority"], item["id"])):
        config = task["config"]
        nominal = config["episodes"] * config["budget"]
        ceiling = nominal * task["max_attempts"]
        roots = blockers(task["id"])
        total += ceiling
        if not roots:
            reachable += ceiling
            groups.setdefault(_canonical(config), []).append(task["id"])
        rows.append({
            "id": task["id"],
            "status": "blocked" if roots else ("waiting" if task["depends_on"] else "ready"),
            "blocked_roots": list(roots),
            "nominal_evaluations": nominal,
            "retry_ceiling_evaluations": ceiling,
        })
    duplicates = sorted(sorted(ids) for ids in groups.values() if len(ids) > 1)
    return {
        "schema": "genesis-plan-preflight-v1",
        "plan_sha256": digest,
        "assumes_empty_state": True,
        "max_evaluations": max_evaluations,
        "all_tasks_retry_ceiling": total,
        "reachable_retry_ceiling": reachable,
        "blocked_retry_ceiling": total - reachable,
        "within_ceiling": reachable <= max_evaluations,
        "ready_tasks": [row["id"] for row in rows if row["status"] == "ready"],
        "identical_reachable_config_groups": duplicates,
        "tasks": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--max-evaluations", type=int, required=True)
    args = parser.parse_args()
    result = audit_plan(args.plan, max_evaluations=args.max_evaluations)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["within_ceiling"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
