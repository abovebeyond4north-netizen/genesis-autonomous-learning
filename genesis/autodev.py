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
import os
from pathlib import Path
import re
import sqlite3
import stat
import tempfile

from . import checkpoint as checkpoint_module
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
COMPLETION_SCHEMA = "genesis-autodev-completion-v2"
CAMPAIGN_COMPLETION_SCHEMA = "genesis-autodev-campaign-completion-v1"


def _canonical(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _digest(value) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate plan key: {key}")
        result[key] = value
    return result


def _read_plan(path: Path) -> tuple[list[dict], str]:
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError("Expected a real plan file")
    try:
        before = path.stat(follow_symlinks=False)
        with path.open("rb") as plan_file:
            opened = os.fstat(plan_file.fileno())
            if (not stat.S_ISREG(opened.st_mode)
                    or (opened.st_dev, opened.st_ino) != (before.st_dev, before.st_ino)):
                raise ValueError("Plan file changed before read")
            data = plan_file.read(MAX_PLAN_BYTES + 1)
            after = path.stat(follow_symlinks=False)
            if (not stat.S_ISREG(after.st_mode)
                    or (after.st_dev, after.st_ino) != (opened.st_dev, opened.st_ino)):
                raise ValueError("Plan file changed during read")
    except OSError as exc:
        raise ValueError("Expected a stable plan file") from exc
    if len(data) > MAX_PLAN_BYTES:
        raise ValueError("Plan exceeds size limit")
    try:
        plan = json.loads(data, object_pairs_hook=_unique_object)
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
        if (not isinstance(depends, list)
                or any(not isinstance(item, str) or not TASK_ID.fullmatch(item) for item in depends)
                or len(depends) != len(set(depends))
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


def _is_writer_contention(exc: sqlite3.OperationalError) -> bool:
    code = getattr(exc, "sqlite_errorcode", None)
    return code is not None and code & 0xFF in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED)


def _begin_writer(connection: sqlite3.Connection) -> None:
    try:
        connection.execute("BEGIN IMMEDIATE")
    except sqlite3.OperationalError as exc:
        if _is_writer_contention(exc):
            raise RuntimeError("Another controller writer is active") from exc
        raise


def _connect(state: Path) -> sqlite3.Connection:
    state = Path(state)
    if state.is_symlink():
        raise ValueError("State database cannot be a symlink")
    state.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(state, timeout=0, isolation_level=None)
    connection.row_factory = sqlite3.Row
    try:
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
    except sqlite3.OperationalError as exc:
        connection.close()
        if _is_writer_contention(exc):
            raise RuntimeError("Another controller writer is active") from exc
        raise
    return connection


def _sync_plan(connection: sqlite3.Connection, tasks: list[dict], plan_sha: str,
               workdir: Path) -> None:
    _begin_writer(connection)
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
        _validate_receipts(connection, workdir)
        connection.execute(
            "INSERT OR IGNORE INTO plan_revisions(sha256) VALUES (?)", (plan_sha,)
        )
        connection.commit()
    except BaseException:
        connection.rollback()
        raise


def _checkpoint_evidence(task: dict, workdir: Path, result: dict) -> dict[str, str]:
    """Bind a reconstructed result to one captured checkpoint and executor."""
    task_id = task["id"]
    path = workdir / f"{task_id}.json"
    try:
        if path.is_symlink() or not path.is_file():
            raise ValueError("Expected a real checkpoint file")
        with path.open("rb") as checkpoint_file:
            data = checkpoint_file.read(checkpoint_module.MAX_BYTES + 1)
        if len(data) > checkpoint_module.MAX_BYTES:
            raise ValueError("Checkpoint exceeds size limit")
        envelope = checkpoint_module._decode_envelope(data)
        payload = envelope["payload"]
        identity = checkpoint_module._identity()
        config = task["config"]
        if (not isinstance(payload, dict)
                or set(payload) != {"version", "identity", "config", "rng", "events"}
                or type(payload["version"]) is not int or payload["version"] != 1
                or payload["identity"] != identity
                or payload["config"] != {
                    "seed": config["seed"],
                    "budget": config["budget"],
                    "use_macros": config["use_macros"],
                }
                or not isinstance(payload["events"], list)
                or len(payload["events"]) != config["episodes"]):
            raise ValueError("Checkpoint evidence mismatch")
        checkpoint_sha256 = hashlib.sha256(data).hexdigest()
        # Replay only the captured bytes; the original file is never resumed
        # by verification. The completed event count was checked above.
        with tempfile.TemporaryDirectory(prefix="genesis-verify-") as directory:
            snapshot = Path(directory) / "checkpoint.json"
            snapshot.write_bytes(data)
            reconstructed = checkpoint_module.run_checkpointed(
                snapshot, config["episodes"], config["seed"], config["budget"],
                resume=True, use_macros=config["use_macros"],
            )
            if _canonical(result) != _canonical(reconstructed):
                raise ValueError("Completed result does not match checkpoint summary")
        # Fail closed if a competing writer replaced the file during replay.
        if path.is_symlink() or not path.is_file():
            raise ValueError("Checkpoint changed during verification")
        with path.open("rb") as checkpoint_file:
            if checkpoint_file.read(checkpoint_module.MAX_BYTES + 1) != data:
                raise ValueError("Checkpoint changed during verification")
    except (OSError, TypeError, KeyError, ValueError, UnicodeError, RecursionError) as exc:
        raise ValueError(f"Invalid completed checkpoint: {task_id}") from exc
    return {
        "checkpoint_sha256": checkpoint_sha256,
        "executor_sha256": _digest(identity),
    }


def _campaign_evidence(task: dict, result: dict, workdir: Path) -> dict[str, str]:
    """Bind a campaign result to its immutable target record and executor."""
    from . import autonomous

    config = task["config"]
    target = config["target_cycle"]
    path = workdir / f"{config['campaign_id']}.campaign.sqlite"
    if path.is_symlink() or not path.is_file():
        raise ValueError("Expected a real campaign state database")
    status = autonomous.run(path, 0)
    records = status["records"]
    if len(records) < target:
        raise ValueError("Campaign target is absent from durable state")
    prefix = records[:target]
    state = autonomous.initial()
    for record in prefix:
        state = autonomous.advance(state, record["receipt"])
    campaign = result.get("campaign") if isinstance(result, dict) else None
    if (set(result) != {"schema", "campaign_id", "target_cycle", "campaign"}
            or result["schema"] != "genesis-autodev-campaign-result-v1"
            or result["campaign_id"] != config["campaign_id"]
            or result["target_cycle"] != target
            or not isinstance(campaign, dict)
            or set(campaign) != {
                "state", "stop_reason", "steps_completed_this_call", "records", "scope"
            }
            or campaign["state"] != state
            or campaign["stop_reason"] != autonomous.stop_reason(state)
            or type(campaign["steps_completed_this_call"]) is not int
            or campaign["steps_completed_this_call"] not in (0, 1)
            or campaign["records"] != prefix
            or campaign["scope"] != status["scope"]):
        raise ValueError("Campaign completion binding mismatch")
    return {
        "campaign_record_sha256": prefix[-1]["sha256"],
        "executor_sha256": _digest(autonomous.identity()),
    }


def _completion_receipt(task: dict, result: dict, workdir: Path) -> dict:
    if task["operation"] == "bounded_dsl_campaign":
        return {
            "schema": CAMPAIGN_COMPLETION_SCHEMA,
            "result": result,
            **_campaign_evidence(task, result, workdir),
        }
    evidence = _checkpoint_evidence(task, workdir, result)
    return {
        "schema": COMPLETION_SCHEMA,
        "result": result,
        **evidence,
    }


def _validate_receipts(connection: sqlite3.Connection, workdir: Path) -> None:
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
                stored = json.loads(row["result"])
                if (not isinstance(stored, dict) or _canonical(stored) != row["result"]
                        or _digest(stored) != row["result_sha256"]):
                    raise ValueError("Result evidence mismatch")
                if spec["operation"] == "bounded_dsl_campaign":
                    if (stored.get("schema") != CAMPAIGN_COMPLETION_SCHEMA
                            or set(stored) != {
                                "schema", "result", "campaign_record_sha256", "executor_sha256"
                            } or not isinstance(stored["result"], dict)):
                        raise ValueError("Campaign completion binding mismatch")
                    evidence = _campaign_evidence(spec, stored["result"], workdir)
                    if (stored["campaign_record_sha256"] != evidence["campaign_record_sha256"]
                            or stored["executor_sha256"] != evidence["executor_sha256"]):
                        raise ValueError("Campaign completion binding mismatch")
                elif stored.get("schema") == COMPLETION_SCHEMA:
                    if (set(stored) != {
                            "schema", "result", "checkpoint_sha256", "executor_sha256"
                        } or not isinstance(stored["result"], dict)):
                        raise ValueError("Invalid completion schema")
                    evidence = _checkpoint_evidence(spec, workdir, stored["result"])
                    if (stored["checkpoint_sha256"] != evidence["checkpoint_sha256"]
                            or stored["executor_sha256"] != evidence["executor_sha256"]):
                        raise ValueError("Completion binding mismatch")
                else:
                    # Version-1 stored the raw result. Upgrade it only after the
                    # associated checkpoint validates against the current task
                    # and executor identity.
                    evidence = _checkpoint_evidence(spec, workdir, stored)
                    receipt = {"schema": COMPLETION_SCHEMA, "result": stored, **evidence}
                    connection.execute(
                        "UPDATE tasks SET result = ?, result_sha256 = ? WHERE id = ?",
                        (_canonical(receipt), _digest(receipt), task_id),
                    )
            except (ValueError, TypeError, KeyError, OSError, sqlite3.Error, RecursionError) as exc:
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

    # The campaign has its own transactional ledger. Address it by a cumulative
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


def _dispositions(connection: sqlite3.Connection) -> dict[str, list]:
    """Explain why each queued task is or is not currently selectable."""
    rows = list(connection.execute(
        "SELECT id, priority, spec, status FROM tasks ORDER BY priority DESC, id ASC"
    ))
    status = {row["id"]: row["status"] for row in rows}
    specs = {row["id"]: json.loads(row["spec"]) for row in rows}
    cause_cache: dict[str, tuple[set[str], set[str]]] = {}

    def terminal_causes(task_id: str) -> tuple[set[str], set[str]]:
        """Return failed and explicitly blocked roots reachable from a task."""
        cached = cause_cache.get(task_id)
        if cached is not None:
            return cached
        if status[task_id] == "failed":
            causes = ({task_id}, set())
        elif status[task_id] == "completed":
            causes = (set(), set())
        elif specs[task_id]["blocked_reason"] is not None:
            causes = (set(), {task_id})
        else:
            failed: set[str] = set()
            blocked: set[str] = set()
            for dependency in specs[task_id]["depends_on"]:
                dependency_failed, dependency_blocked = terminal_causes(dependency)
                failed.update(dependency_failed)
                blocked.update(dependency_blocked)
            causes = (failed, blocked)
        cause_cache[task_id] = causes
        return causes

    result: dict[str, list] = {
        "ready": [],
        "blocked": [],
        "blocked_dependencies": [],
        "waiting": [],
        "failed_dependencies": [],
    }
    for row in rows:
        if row["status"] != "queued":
            continue
        spec = specs[row["id"]]
        blocked_reason = spec["blocked_reason"]
        if blocked_reason is not None:
            result["blocked"].append({"id": row["id"], "reason": blocked_reason})
            continue
        failed_roots, blocked_roots = terminal_causes(row["id"])
        failed = sorted(failed_roots)
        if failed:
            result["failed_dependencies"].append({
                "id": row["id"], "dependencies": failed,
            })
            continue
        blocked = sorted(blocked_roots)
        if blocked:
            result["blocked_dependencies"].append({
                "id": row["id"], "dependencies": blocked,
            })
            continue
        waiting = sorted(
            dependency for dependency in spec["depends_on"]
            if status[dependency] != "completed"
        )
        if waiting:
            result["waiting"].append({
                "id": row["id"], "dependencies": waiting,
            })
            continue
        result["ready"].append(row["id"])
    return result


def _check_plan_snapshot(connection: sqlite3.Connection, expected: dict) -> None:
    current = {
        row["id"]: (row["spec"], row["spec_sha256"])
        for row in connection.execute("SELECT id, spec, spec_sha256 FROM tasks")
    }
    if current != expected:
        raise ValueError("Plan changed between transactions; reload the current plan")


def run_plan(plan: Path, state: Path, workdir: Path, *, max_tasks: int = 1) -> dict:
    """Execute up to ``max_tasks`` ready items from an immutable, append-only plan."""
    if type(max_tasks) is not int or not 1 <= max_tasks <= MAX_BATCH:
        raise ValueError("Batch size outside bounded range")
    tasks, plan_sha = _read_plan(Path(plan))
    expected = {task["id"]: (_canonical(task), _digest(task)) for task in tasks}
    workdir = _safe_workdir(Path(workdir))
    connection = _connect(Path(state))
    completed: list[dict] = []
    try:
        _sync_plan(connection, tasks, plan_sha, workdir)
        failed_task = None
        terminal = False
        for _ in range(max_tasks):
            _begin_writer(connection)
            _check_plan_snapshot(connection, expected)
            _validate_receipts(connection, workdir)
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
                receipt = _completion_receipt(task, result, workdir)
            except Exception as exc:
                terminal = attempt >= task["max_attempts"]
                connection.execute(
                    "UPDATE tasks SET status = ?, last_error = ? WHERE id = ?",
                    ("failed" if terminal else "queued", f"{type(exc).__name__}: {exc}"[:1000], task["id"]),
                )
                failed_task = task["id"]
                connection.commit()
                break
            encoded = _canonical(receipt)
            connection.execute(
                "UPDATE tasks SET status = 'completed', result = ?, result_sha256 = ?, last_error = NULL WHERE id = ?",
                (encoded, _digest(receipt), task["id"]),
            )
            connection.commit()
            completed.append({"id": task["id"], "result": result, "result_sha256": _digest(result)})
        # Reporting must not roll back attempts. Pin both reads to one validated snapshot.
        connection.execute("BEGIN")
        _check_plan_snapshot(connection, expected)
        report = {
            "schema": "genesis-autodev-result-v1",
            "plan_sha256": plan_sha,
            "completed": completed,
            "failed_task": failed_task,
            "terminal": terminal,
            "counts": _counts(connection),
            "dispositions": _dispositions(connection),
        }
        connection.commit()
        return report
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

