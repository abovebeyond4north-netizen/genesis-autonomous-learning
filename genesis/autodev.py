"""Bounded, restartable controller for pre-authorized Genesis experiments.

The controller consumes data, not code.  Its allowlist contains the existing
checkpointed training experiment and, only when the experimental module is
present, one cumulative cycle of its bounded local DSL campaign.  It cannot run
commands, contact a provider, change evaluation rules, or promote a result.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import sqlite3

from .checkpoint import MAX_EPISODES, run_checkpointed


PLAN_SCHEMA = "genesis-autodev-plan-v1"
MAX_PLAN_BYTES = 200_000
MAX_TASKS = 100
MAX_BATCH = 10
TASK_ID = re.compile(r"[a-z0-9][a-z0-9._-]{0,63}\Z")
TASK_FIELDS = {
    "id", "priority", "operation", "depends_on", "blocked_reason",
    "max_attempts", "config",
}
TRAINING_CONFIG_FIELDS = {"episodes", "seed", "budget", "use_macros"}
CAMPAIGN_CONFIG_FIELDS = {"campaign_id", "target_cycle"}
OPERATIONS = {"checkpoint_training", "bounded_dsl_campaign"}


def _canonical(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _digest(value) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def _read_plan(path: Path) -> tuple[list[dict], str]:
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError("Expected a real plan file")
    data = path.read_bytes()
    if len(data) > MAX_PLAN_BYTES:
        raise ValueError("Plan exceeds size limit")
    try:
        plan = json.loads(data)
    except (json.JSONDecodeError, UnicodeError, RecursionError) as exc:
        raise ValueError("Malformed plan") from exc
    if not isinstance(plan, dict) or set(plan) != {"schema", "tasks"}:
        raise ValueError("Invalid plan fields")
    if plan["schema"] != PLAN_SCHEMA or not isinstance(plan["tasks"], list):
        raise ValueError("Invalid plan schema")
    if not 1 <= len(plan["tasks"]) <= MAX_TASKS:
        raise ValueError("Plan task count outside bounded range")

    tasks: list[dict] = []
    seen: set[str] = set()
    for raw in plan["tasks"]:
        if not isinstance(raw, dict) or set(raw) != TASK_FIELDS:
            raise ValueError("Invalid task fields")
        task_id = raw["id"]
        if not isinstance(task_id, str) or not TASK_ID.fullmatch(task_id) or task_id in seen:
            raise ValueError("Invalid or duplicate task id")
        seen.add(task_id)
        priority = raw["priority"]
        attempts = raw["max_attempts"]
        if type(priority) is not int or not -1000 <= priority <= 1000:
            raise ValueError("Priority outside bounded range")
        if type(attempts) is not int or not 1 <= attempts <= 5:
            raise ValueError("Attempt count outside bounded range")
        operation = raw["operation"]
        if operation not in OPERATIONS:
            raise ValueError("Operation is not allowlisted")
        depends = raw["depends_on"]
        if (not isinstance(depends, list) or len(depends) != len(set(depends))
                or any(not isinstance(item, str) or not TASK_ID.fullmatch(item) for item in depends)
                or task_id in depends):
            raise ValueError("Invalid task dependencies")
        blocked = raw["blocked_reason"]
        if blocked is not None and (not isinstance(blocked, str) or not 1 <= len(blocked) <= 500):
            raise ValueError("Invalid blocked reason")
        config = raw["config"]
        if not isinstance(config, dict):
            raise ValueError("Invalid task configuration")
        if operation == "checkpoint_training":
            if set(config) != TRAINING_CONFIG_FIELDS:
                raise ValueError("Invalid training configuration")
            episodes, seed, budget, use_macros = (
                config["episodes"], config["seed"], config["budget"], config["use_macros"]
            )
            if type(episodes) is not int or not 1 <= episodes <= MAX_EPISODES:
                raise ValueError("Episode target outside bounded range")
            if type(seed) is not int or not -(2**63) <= seed < 2**63:
                raise ValueError("Seed outside bounded range")
            if type(budget) is not int or not 1 <= budget <= 10_000:
                raise ValueError("Budget outside bounded range")
            if type(use_macros) is not bool:
                raise ValueError("Expected boolean macro flag")
        else:
            if set(config) != CAMPAIGN_CONFIG_FIELDS:
                raise ValueError("Invalid campaign configuration")
            campaign_id, target_cycle = config["campaign_id"], config["target_cycle"]
            if not isinstance(campaign_id, str) or not TASK_ID.fullmatch(campaign_id):
                raise ValueError("Invalid campaign id")
            if type(target_cycle) is not int or not 1 <= target_cycle <= 12:
                raise ValueError("Campaign target outside bounded range")
        tasks.append(raw)

    for task in tasks:
        if any(dependency not in seen for dependency in task["depends_on"]):
            raise ValueError("Dependency is absent from plan")
    _reject_cycles(tasks)
    _validate_campaign_sequence(tasks)
    return tasks, _digest(plan)


def _reject_cycles(tasks: list[dict]) -> None:
    dependencies = {task["id"]: task["depends_on"] for task in tasks}
    visiting: set[str] = set()
    visited: set[str] = set()

    def visit(task_id: str) -> None:
        if task_id in visiting:
            raise ValueError("Dependency cycle")
        if task_id in visited:
            return
        visiting.add(task_id)
        for dependency in dependencies[task_id]:
            visit(dependency)
        visiting.remove(task_id)
        visited.add(task_id)

    for task_id in dependencies:
        visit(task_id)


def _validate_campaign_sequence(tasks: list[dict]) -> None:
    """Require one explicitly chained task for each cumulative campaign cycle."""
    campaign_tasks: dict[tuple[str, int], dict] = {}
    for task in tasks:
        if task["operation"] != "bounded_dsl_campaign":
            continue
        key = (task["config"]["campaign_id"], task["config"]["target_cycle"])
        if key in campaign_tasks:
            raise ValueError("Duplicate campaign target")
        campaign_tasks[key] = task
    for (campaign_id, target_cycle), task in campaign_tasks.items():
        if target_cycle == 1:
            continue
        prior = campaign_tasks.get((campaign_id, target_cycle - 1))
        if prior is None or prior["id"] not in task["depends_on"]:
            raise ValueError("Campaign targets must be explicitly chained")


def _connect(state: Path) -> sqlite3.Connection:
    state = Path(state)
    if state.is_symlink():
        raise ValueError("State database cannot be a symlink")
    state.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(state, timeout=0, isolation_level=None)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("PRAGMA journal_mode = WAL")
    connection.executescript(
        """
        CREATE TABLE IF NOT EXISTS tasks (
            id TEXT PRIMARY KEY,
            priority INTEGER NOT NULL,
            spec TEXT NOT NULL,
            spec_sha256 TEXT NOT NULL,
            status TEXT NOT NULL CHECK (status IN ('queued', 'completed', 'failed')),
            attempts INTEGER NOT NULL DEFAULT 0,
            result TEXT,
            result_sha256 TEXT,
            last_error TEXT
        );
        CREATE TABLE IF NOT EXISTS plan_revisions (
            sequence INTEGER PRIMARY KEY AUTOINCREMENT,
            sha256 TEXT NOT NULL UNIQUE
        );
        """
    )
    return connection


def _sync_plan(connection: sqlite3.Connection, tasks: list[dict], plan_sha: str) -> None:
    connection.execute("BEGIN IMMEDIATE")
    try:
        existing = {
            row["id"]: row for row in connection.execute(
                "SELECT id, spec, spec_sha256 FROM tasks"
            )
        }
        incoming = {task["id"]: task for task in tasks}
        if set(existing) - set(incoming):
            raise ValueError("Plan evolution must be append-only")
        for task in tasks:
            encoded = _canonical(task)
            sha = _digest(task)
            previous = existing.get(task["id"])
            if previous is not None:
                if previous["spec_sha256"] != sha or previous["spec"] != encoded:
                    raise ValueError("Existing task mutation rejected")
                continue
            connection.execute(
                "INSERT INTO tasks(id, priority, spec, spec_sha256, status) VALUES (?, ?, ?, ?, 'queued')",
                (task["id"], task["priority"], encoded, sha),
            )
        _validate_receipts(connection)
        connection.execute(
            "INSERT OR IGNORE INTO plan_revisions(sha256) VALUES (?)", (plan_sha,)
        )
        connection.commit()
    except BaseException:
        connection.rollback()
        raise


def _validate_receipts(connection: sqlite3.Connection) -> None:
    """Reject inconsistent persisted completion evidence before task selection."""
    for row in connection.execute("SELECT * FROM tasks"):
        task_id = row["id"]
        spec = json.loads(row["spec"])
        attempts, limit, status = row["attempts"], spec["max_attempts"], row["status"]
        if (type(attempts) is not int or not 0 <= attempts <= limit
                or row["priority"] != spec["priority"]
                or (status == "queued" and attempts >= limit)
                or (status == "failed" and attempts != limit)
                or (status == "completed" and attempts == 0)):
            raise ValueError(f"Invalid persisted task state: {task_id}")
        if status == "completed":
            try:
                result = json.loads(row["result"])
                if (not isinstance(result, dict) or _canonical(result) != row["result"]
                        or _digest(result) != row["result_sha256"]):
                    raise ValueError("Result evidence mismatch")
            except (ValueError, TypeError, RecursionError) as exc:
                raise ValueError(f"Invalid completed receipt: {task_id}") from exc
        elif row["result"] is not None or row["result_sha256"] is not None:
            raise ValueError(f"Unexpected completion evidence: {task_id}")


def _select(connection: sqlite3.Connection) -> sqlite3.Row | None:
    return connection.execute(
        """
        SELECT candidate.* FROM tasks AS candidate
        WHERE candidate.status = 'queued'
          AND json_extract(candidate.spec, '$.blocked_reason') IS NULL
          AND candidate.attempts < json_extract(candidate.spec, '$.max_attempts')
          AND NOT EXISTS (
              SELECT 1 FROM json_each(candidate.spec, '$.depends_on') AS dependency
              LEFT JOIN tasks AS prerequisite ON prerequisite.id = dependency.value
              WHERE prerequisite.status IS NULL OR prerequisite.status != 'completed'
          )
        ORDER BY candidate.priority DESC, candidate.id ASC
        LIMIT 1
        """
    ).fetchone()


def _safe_workdir(path: Path) -> Path:
    path = Path(path)
    if path.is_symlink():
        raise ValueError("Work directory cannot be a symlink")
    path.mkdir(parents=True, exist_ok=True)
    if not path.is_dir():
        raise ValueError("Expected a work directory")
    return path


def _execute(task: dict, workdir: Path) -> dict:
    config = task["config"]
    if task["operation"] == "checkpoint_training":
        checkpoint = workdir / f"{task['id']}.json"
        if checkpoint.is_symlink():
            raise ValueError("Task checkpoint cannot be a symlink")
        return run_checkpointed(
            checkpoint,
            config["episodes"],
            config["seed"],
            config["budget"],
            resume=checkpoint.exists(),
            use_macros=config["use_macros"],
        )

    # The campaign has its own transactional ledger.  Address it by a cumulative
    # target rather than "N more steps" so an outer-ledger crash cannot advance
    # it twice when this task is retried.
    from . import autonomous

    campaign_state = workdir / f"{config['campaign_id']}.campaign.sqlite"
    if campaign_state.is_symlink():
        raise ValueError("Campaign state cannot be a symlink")
    status = autonomous.run(campaign_state, 0)
    current = status["state"]["cycle"]
    target = config["target_cycle"]
    if current > target:
        raise ValueError("Campaign target is behind durable state")
    if current < target - 1:
        raise ValueError("Campaign target would skip a cycle")
    result = autonomous.run(campaign_state, 1) if current < target else status
    if result["state"]["cycle"] != target:
        raise ValueError("Campaign stopped before target cycle")
    return {
        "schema": "genesis-autodev-campaign-result-v1",
        "campaign_id": config["campaign_id"],
        "target_cycle": target,
        "campaign": result,
    }


def _counts(connection: sqlite3.Connection) -> dict[str, int]:
    counts = {"queued": 0, "completed": 0, "failed": 0}
    for row in connection.execute("SELECT status, COUNT(*) AS count FROM tasks GROUP BY status"):
        counts[row["status"]] = row["count"]
    return counts


def run_plan(plan: Path, state: Path, workdir: Path, *, max_tasks: int = 1) -> dict:
    """Execute up to ``max_tasks`` ready items from an immutable, append-only plan."""
    if type(max_tasks) is not int or not 1 <= max_tasks <= MAX_BATCH:
        raise ValueError("Batch size outside bounded range")
    tasks, plan_sha = _read_plan(Path(plan))
    workdir = _safe_workdir(Path(workdir))
    connection = _connect(Path(state))
    completed: list[dict] = []
    try:
        _sync_plan(connection, tasks, plan_sha)
        for _ in range(max_tasks):
            try:
                connection.execute("BEGIN IMMEDIATE")
            except sqlite3.OperationalError as exc:
                raise RuntimeError("Another controller writer is active") from exc
            _validate_receipts(connection)
            row = _select(connection)
            if row is None:
                connection.commit()
                break
            task = json.loads(row["spec"])
            attempt = row["attempts"] + 1
            connection.execute(
                "UPDATE tasks SET attempts = ?, last_error = NULL WHERE id = ?",
                (attempt, task["id"]),
            )
            try:
                result = _execute(task, workdir)
            except Exception as exc:
                terminal = attempt >= task["max_attempts"]
                connection.execute(
                    "UPDATE tasks SET status = ?, last_error = ? WHERE id = ?",
                    ("failed" if terminal else "queued", f"{type(exc).__name__}: {exc}"[:1000], task["id"]),
                )
                connection.commit()
                return {
                    "schema": "genesis-autodev-result-v1",
                    "plan_sha256": plan_sha,
                    "completed": completed,
                    "failed_task": task["id"],
                    "terminal": terminal,
                    "counts": _counts(connection),
                }
            encoded = _canonical(result)
            connection.execute(
                "UPDATE tasks SET status = 'completed', result = ?, result_sha256 = ?, last_error = NULL WHERE id = ?",
                (encoded, _digest(result), task["id"]),
            )
            connection.commit()
            completed.append({"id": task["id"], "result": result, "result_sha256": _digest(result)})
        return {
            "schema": "genesis-autodev-result-v1",
            "plan_sha256": plan_sha,
            "completed": completed,
            "failed_task": None,
            "terminal": False,
            "counts": _counts(connection),
        }
    finally:
        if connection.in_transaction:
            connection.rollback()
        connection.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--workdir", type=Path, required=True)
    parser.add_argument("--max-tasks", type=int, default=1)
    args = parser.parse_args()
    print(json.dumps(run_plan(args.plan, args.state, args.workdir, max_tasks=args.max_tasks), indent=2))


if __name__ == "__main__":
    main()

