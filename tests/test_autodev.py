import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from genesis import autodev, checkpoint
from genesis.checkpoint import run_checkpointed


def task(task_id, priority, *, depends=(), blocked=None, attempts=2,
         episodes=8, seed=42, budget=40, macros=True):
    return {
        "id": task_id,
        "priority": priority,
        "operation": "checkpoint_training",
        "depends_on": list(depends),
        "blocked_reason": blocked,
        "max_attempts": attempts,
        "config": {
            "episodes": episodes,
            "seed": seed,
            "budget": budget,
            "use_macros": macros,
        },
    }


def campaign_task(task_id, priority, target_cycle, *, campaign="campaign-v1",
                  depends=(), blocked=None, attempts=2):
    return {
        "id": task_id,
        "priority": priority,
        "operation": "bounded_dsl_campaign",
        "depends_on": list(depends),
        "blocked_reason": blocked,
        "max_attempts": attempts,
        "config": {"campaign_id": campaign, "target_cycle": target_cycle},
    }


def write_plan(path, tasks):
    path.write_text(json.dumps({"schema": autodev.PLAN_SCHEMA, "tasks": tasks}))


class AutoDevelopmentControllerTests(unittest.TestCase):
    def test_selects_highest_ready_and_skips_blocked_or_unmet_dependencies(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            plan, state, work = root / "plan.json", root / "state.sqlite", root / "work"
            tasks = [
                task("blocked", 100, blocked="independent packet required"),
                task("child", 90, depends=("root",), seed=2),
                task("root", 50, seed=1),
                task("fallback", 10, seed=3),
            ]
            write_plan(plan, tasks)

            first = autodev.run_plan(plan, state, work)
            second = autodev.run_plan(plan, state, work)
            third = autodev.run_plan(plan, state, work)
            fourth = autodev.run_plan(plan, state, work)

            self.assertEqual(["root"], [item["id"] for item in first["completed"]])
            self.assertEqual(["child"], [item["id"] for item in second["completed"]])
            self.assertEqual(["fallback"], [item["id"] for item in third["completed"]])
            self.assertEqual([], fourth["completed"])
            self.assertEqual({"queued": 1, "completed": 3, "failed": 0}, fourth["counts"])

    def test_controller_result_and_checkpoint_match_direct_execution(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            plan, state, work = root / "plan.json", root / "state.sqlite", root / "work"
            write_plan(plan, [task("parity", 1, episodes=12, seed=9, budget=45, macros=False)])
            controlled = autodev.run_plan(plan, state, work)["completed"][0]["result"]
            direct_path = root / "direct.json"
            direct = run_checkpointed(direct_path, 12, 9, 45, use_macros=False)
            self.assertEqual(direct, controlled)
            self.assertEqual(direct_path.read_bytes(), (work / "parity.json").read_bytes())

    def test_interruption_rolls_back_ledger_and_resumes_existing_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            plan, state, work = root / "plan.json", root / "state.sqlite", root / "work"
            write_plan(plan, [task("resume", 1)])
            calls = []
            original = autodev.run_checkpointed

            def interrupted(checkpoint, episodes, seed, budget, *, resume, use_macros):
                calls.append(resume)
                original(checkpoint, 1, seed, budget, resume=resume, use_macros=use_macros)
                raise KeyboardInterrupt("injected crash")

            with patch.object(autodev, "run_checkpointed", side_effect=interrupted):
                with self.assertRaises(KeyboardInterrupt):
                    autodev.run_plan(plan, state, work)

            def resumed(checkpoint, episodes, seed, budget, *, resume, use_macros):
                calls.append(resume)
                self.assertTrue(Path(checkpoint).exists())
                return original(
                    checkpoint, episodes, seed, budget,
                    resume=resume, use_macros=use_macros,
                )

            with patch.object(autodev, "run_checkpointed", side_effect=resumed):
                receipt = autodev.run_plan(plan, state, work)
            self.assertEqual([False, True], calls)
            self.assertEqual(8, receipt["completed"][0]["result"]["episodes"])
            with sqlite3.connect(state) as connection:
                attempts, status = connection.execute(
                    "SELECT attempts, status FROM tasks WHERE id = 'resume'"
                ).fetchone()
            self.assertEqual((1, "completed"), (attempts, status))

    def test_append_only_plan_accepts_new_task_and_rejects_mutation_or_removal(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            plan, state, work = root / "plan.json", root / "state.sqlite", root / "work"
            original = task("original", 1)
            write_plan(plan, [original])
            autodev.run_plan(plan, state, work)

            added = task("added", 2, seed=7)
            write_plan(plan, [original, added])
            self.assertEqual("added", autodev.run_plan(plan, state, work)["completed"][0]["id"])

            changed = dict(original)
            changed["priority"] = 999
            write_plan(plan, [changed, added])
            with self.assertRaisesRegex(ValueError, "mutation"):
                autodev.run_plan(plan, state, work)

            write_plan(plan, [added])
            with self.assertRaisesRegex(ValueError, "append-only"):
                autodev.run_plan(plan, state, work)

    def test_invalid_operation_cycle_and_path_are_rejected_before_execution(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            plan, state, work = root / "plan.json", root / "state.sqlite", root / "work"
            invalid = task("bad", 1)
            invalid["operation"] = "shell"
            write_plan(plan, [invalid])
            with self.assertRaisesRegex(ValueError, "allowlisted"):
                autodev.run_plan(plan, state, work)

            left = task("left", 1, depends=("right",))
            right = task("right", 1, depends=("left",))
            write_plan(plan, [left, right])
            with self.assertRaisesRegex(ValueError, "cycle"):
                autodev.run_plan(plan, state, work)

            target = root / "target"
            target.mkdir()
            work.symlink_to(target, target_is_directory=True)
            write_plan(plan, [task("valid", 1)])
            with self.assertRaisesRegex(ValueError, "symlink"):
                autodev.run_plan(plan, state, work)

    def test_campaign_targets_require_unique_explicit_sequence(self):
        with tempfile.TemporaryDirectory() as directory:
            plan = Path(directory) / "plan.json"
            first = campaign_task("cycle-1", 10, 1)
            duplicate = campaign_task("cycle-1-copy", 9, 1)
            write_plan(plan, [first, duplicate])
            with self.assertRaisesRegex(ValueError, "Duplicate campaign target"):
                autodev._read_plan(plan)

            second = campaign_task("cycle-2", 9, 2)
            write_plan(plan, [first, second])
            with self.assertRaisesRegex(ValueError, "explicitly chained"):
                autodev._read_plan(plan)

            second["depends_on"] = ["cycle-1"]
            write_plan(plan, [first, second])
            tasks, _ = autodev._read_plan(plan)
            self.assertEqual(["cycle-1", "cycle-2"], [item["id"] for item in tasks])

    def test_campaign_adapter_matches_direct_target_and_advances_once(self):
        from genesis import autonomous

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            plan, state, work = root / "plan.json", root / "state.sqlite", root / "work"
            write_plan(plan, [campaign_task("cycle-1", 10, 1)])
            controlled = autodev.run_plan(plan, state, work)["completed"][0]["result"]
            direct = autonomous.run(root / "direct.sqlite", 1)

            self.assertEqual("genesis-autodev-campaign-result-v1", controlled["schema"])
            self.assertEqual(direct["state"], controlled["campaign"]["state"])
            self.assertEqual(
                [record["sha256"] for record in direct["records"]],
                [record["sha256"] for record in controlled["campaign"]["records"]],
            )
            self.assertEqual(1, controlled["target_cycle"])
            self.assertEqual([], autodev.run_plan(plan, state, work)["completed"])

    def test_outer_crash_after_campaign_commit_does_not_advance_twice(self):
        from genesis import autonomous

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            plan, state, work = root / "plan.json", root / "state.sqlite", root / "work"
            write_plan(plan, [campaign_task("cycle-1", 10, 1)])
            execute = autodev._execute

            def crash_after_inner_commit(selected, selected_workdir):
                execute(selected, selected_workdir)
                raise KeyboardInterrupt("injected after campaign commit")

            with patch.object(autodev, "_execute", side_effect=crash_after_inner_commit):
                with self.assertRaises(KeyboardInterrupt):
                    autodev.run_plan(plan, state, work)

            inner = work / "campaign-v1.campaign.sqlite"
            self.assertEqual(1, autonomous.run(inner, 0)["state"]["cycle"])
            recovered = autodev.run_plan(plan, state, work)
            self.assertEqual(1, recovered["completed"][0]["result"]["campaign"]["state"]["cycle"])
            self.assertEqual(1, autonomous.run(inner, 0)["state"]["cycle"])

            first = campaign_task("cycle-1", 10, 1)
            second = campaign_task("cycle-2", 9, 2, depends=("cycle-1",))
            write_plan(plan, [first, second])
            advanced = autodev.run_plan(plan, state, work)
            self.assertEqual("cycle-2", advanced["completed"][0]["id"])
            self.assertEqual(2, autonomous.run(inner, 0)["state"]["cycle"])
            self.assertEqual([], autodev.run_plan(plan, state, work)["completed"])

    def test_campaign_receipt_rejects_outer_or_inner_evidence_tampering(self):
        cases = ("outer-result", "inner-ledger")
        for case in cases:
            with self.subTest(case=case), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                plan, state, work = root / "plan.json", root / "state.sqlite", root / "work"
                write_plan(plan, [campaign_task("cycle-1", 10, 1)])
                autodev.run_plan(plan, state, work)
                if case == "outer-result":
                    with sqlite3.connect(state) as connection:
                        receipt = json.loads(connection.execute(
                            "SELECT result FROM tasks WHERE id='cycle-1'"
                        ).fetchone()[0])
                        receipt["result"]["campaign"]["state"]["cycle"] = 99
                        connection.execute(
                            "UPDATE tasks SET result=?, result_sha256=? WHERE id='cycle-1'",
                            (autodev._canonical(receipt), autodev._digest(receipt)),
                        )
                else:
                    with sqlite3.connect(work / "campaign-v1.campaign.sqlite") as connection:
                        connection.execute("UPDATE receipts SET sha='0' WHERE cycle=0")
                with patch.object(
                    autodev, "_execute", side_effect=AssertionError("must not execute")
                ) as execute:
                    with self.assertRaisesRegex(ValueError, "Invalid completed receipt"):
                        autodev.run_plan(plan, state, work)
                    execute.assert_not_called()

    def test_campaign_adapter_rejects_behind_skipped_and_stopped_targets(self):
        from genesis import autonomous

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            ahead = root / "ahead"
            ahead.mkdir()
            autonomous.run(ahead / "campaign-v1.campaign.sqlite", 2)
            with self.assertRaisesRegex(ValueError, "behind durable state"):
                autodev._execute(campaign_task("old-target", 1, 1), ahead)

            skipped = root / "skipped"
            skipped.mkdir()
            with self.assertRaisesRegex(ValueError, "skip a cycle"):
                autodev._execute(campaign_task("skipped-target", 1, 2), skipped)

            stopped = root / "stopped"
            stopped.mkdir()
            finished = autonomous.run(stopped / "campaign-v1.campaign.sqlite", 12)
            self.assertIsNotNone(finished["stop_reason"])
            with self.assertRaisesRegex(ValueError, "stopped before target cycle"):
                autodev._execute(
                    campaign_task("after-stop", 1, finished["state"]["cycle"] + 1), stopped
                )

    def test_duplicate_plan_keys_fail_before_state_or_work_creation(self):
        valid = json.dumps({
            "schema": autodev.PLAN_SCHEMA,
            "tasks": [task("duplicate-control", 1)],
        })
        cases = {
            "root-conflict": valid.replace(
                f'"schema": "{autodev.PLAN_SCHEMA}"',
                f'"schema": "wrong", "schema": "{autodev.PLAN_SCHEMA}"',
                1,
            ),
            "task-identical": valid.replace(
                '"priority": 1', '"priority": 1, "priority": 1', 1
            ),
            "config-conflict": valid.replace(
                '"budget": 40', '"budget": 1, "budget": 40', 1
            ),
        }
        for name, raw in cases.items():
            with self.subTest(name=name), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                plan, state, work = root / "plan.json", root / "state.sqlite", root / "work"
                plan.write_text(raw)
                with self.assertRaisesRegex(ValueError, "Duplicate plan key"):
                    autodev.run_plan(plan, state, work)
                self.assertFalse(state.exists())
                self.assertFalse(work.exists())

    def test_plan_read_is_bounded_before_size_validation(self):
        class TrackingFile:
            def __init__(self, wrapped):
                self.wrapped = wrapped
                self.read_size = None

            def __enter__(self):
                self.wrapped.__enter__()
                return self

            def __exit__(self, *args):
                return self.wrapped.__exit__(*args)

            def fileno(self):
                return self.wrapped.fileno()

            def read(self, size):
                self.read_size = size
                return self.wrapped.read(size)

        with tempfile.TemporaryDirectory() as directory:
            plan = Path(directory) / "plan.json"
            plan.write_bytes(b"x" * (autodev.MAX_PLAN_BYTES + 1))
            original_open = Path.open
            tracked = None

            def tracking_open(path, *args, **kwargs):
                nonlocal tracked
                tracked = TrackingFile(original_open(path, *args, **kwargs))
                return tracked

            with patch.object(Path, "open", tracking_open):
                with self.assertRaisesRegex(ValueError, "Plan exceeds size limit"):
                    autodev._read_plan(plan)

            self.assertEqual(autodev.MAX_PLAN_BYTES + 1, tracked.read_size)

    def test_plan_replacement_after_precheck_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            plan = root / "plan.json"
            alternate = root / "alternate.json"
            write_plan(plan, [task("authorized", 1)])
            write_plan(alternate, [task("substituted", 1)])
            original_open = Path.open
            replaced = False

            def replacing_open(path, *args, **kwargs):
                nonlocal replaced
                if Path(path) == plan and not replaced:
                    replaced = True
                    plan.unlink()
                    alternate.replace(plan)
                return original_open(path, *args, **kwargs)

            with patch.object(Path, "open", replacing_open):
                with self.assertRaisesRegex(ValueError, "Plan file changed before read"):
                    autodev._read_plan(plan)

    def test_plan_replacement_during_read_is_rejected(self):
        class ReplacingFile:
            def __init__(self, wrapped, plan, alternate):
                self.wrapped = wrapped
                self.plan = plan
                self.alternate = alternate

            def __enter__(self):
                self.wrapped.__enter__()
                return self

            def __exit__(self, *args):
                return self.wrapped.__exit__(*args)

            def fileno(self):
                return self.wrapped.fileno()

            def read(self, size):
                data = self.wrapped.read(size)
                self.plan.unlink()
                self.alternate.replace(self.plan)
                return data

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            plan = root / "plan.json"
            alternate = root / "alternate.json"
            write_plan(plan, [task("authorized", 1)])
            write_plan(alternate, [task("substituted", 1)])
            original_open = Path.open

            def replacing_open(path, *args, **kwargs):
                opened = original_open(path, *args, **kwargs)
                if Path(path) == plan:
                    return ReplacingFile(opened, plan, alternate)
                return opened

            with patch.object(Path, "open", replacing_open):
                with self.assertRaisesRegex(ValueError, "Plan file changed during read"):
                    autodev._read_plan(plan)

    def test_plan_drift_before_each_selection_stops_without_extra_attempts(self):
        for prior, change in ((0, "append"), (1, "append"), (0, "replace")):
            with self.subTest(prior=prior, change=change), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                plan, state, work = root / "plan", root / "db", root / "work"
                base = task("base", 1, episodes=1)
                write_plan(plan, [base])
                extended = root / "extended"
                write_plan(extended, [base, task("extra", 2, episodes=1)])
                begin = autodev._begin_writer
                calls = 0

                def interleave(db):
                    nonlocal calls
                    calls += 1
                    # First transaction syncs the plan; subsequent ones select work.
                    if calls == prior + 2:
                        self.assertFalse(db.in_transaction)
                        if change == "append":
                            autodev._sync_plan(db, *autodev._read_plan(extended), work)
                        else:
                            changed = task("base", 1, episodes=1, seed=9)
                            db.execute("UPDATE tasks SET spec=?, spec_sha256=?",
                                       (autodev._canonical(changed), autodev._digest(changed)))
                    begin(db)

                with patch.object(autodev, "_begin_writer", interleave), patch.object(
                    autodev, "_execute", wraps=autodev._execute
                ) as execute:
                    with self.assertRaisesRegex(ValueError, "Plan changed"):
                        autodev.run_plan(plan, state, work, max_tasks=2)
                    self.assertEqual(prior, execute.call_count)
                with sqlite3.connect(state) as db:
                    attempts = dict(db.execute("SELECT id, attempts FROM tasks"))
                self.assertEqual(prior, attempts["base"])
                if change == "append":
                    self.assertEqual(0, attempts["extra"])
                    result = autodev.run_plan(extended, state, work)
                    self.assertEqual("extra", result["completed"][0]["id"])

    def test_writer_contention_fails_with_stable_error_and_recovers(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            plan, state, work = root / "plan.json", root / "state.sqlite", root / "work"
            write_plan(plan, [task("once", 1)])
            holder = autodev._connect(state)
            holder.execute("BEGIN IMMEDIATE")
            try:
                with self.assertRaisesRegex(RuntimeError, "Another controller writer is active"):
                    autodev.run_plan(plan, state, work)
            finally:
                holder.rollback()
                holder.close()

            receipt = autodev.run_plan(plan, state, work)
            self.assertEqual(["once"], [item["id"] for item in receipt["completed"]])
            self.assertEqual([], autodev.run_plan(plan, state, work)["completed"])

    def test_completed_receipt_binds_checkpoint_and_executor_identity(self):
        for case in ("missing-checkpoint", "executor-drift"):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                plan, state, work = root / "plan.json", root / "state.sqlite", root / "work"
                write_plan(plan, [task("evidence", 1, episodes=2, seed=7, budget=20, macros=False)])
                first = autodev.run_plan(plan, state, work)
                self.assertEqual(["evidence"], [item["id"] for item in first["completed"]])

                if case == "missing-checkpoint":
                    (work / "evidence.json").unlink()
                    context = patch.object(autodev, "_execute", side_effect=AssertionError("must not execute"))
                else:
                    changed = checkpoint._identity()
                    changed = {**changed, "implementation": "drifted-runtime"}
                    context = patch.object(checkpoint, "_identity", return_value=changed)
                with context:
                    with self.assertRaisesRegex(ValueError, "Invalid completed receipt"):
                        autodev.run_plan(plan, state, work)

    def test_valid_legacy_completion_migrates_after_checkpoint_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            plan, state, work = root / "plan.json", root / "state.sqlite", root / "work"
            write_plan(plan, [task("legacy", 1, episodes=2)])
            result = autodev.run_plan(plan, state, work)["completed"][0]["result"]
            encoded = autodev._canonical(result)
            with sqlite3.connect(state) as connection:
                connection.execute(
                    "UPDATE tasks SET result = ?, result_sha256 = ? WHERE id = 'legacy'",
                    (encoded, autodev._digest(result)),
                )

            self.assertEqual([], autodev.run_plan(plan, state, work)["completed"])
            with sqlite3.connect(state) as connection:
                migrated = json.loads(connection.execute(
                    "SELECT result FROM tasks WHERE id = 'legacy'"
                ).fetchone()[0])
            self.assertEqual(autodev.COMPLETION_SCHEMA, migrated["schema"])
            self.assertEqual(result, migrated["result"])
            self.assertEqual(64, len(migrated["checkpoint_sha256"]))
            self.assertEqual(64, len(migrated["executor_sha256"]))

    def test_legacy_completion_rejects_duplicate_checkpoint_keys(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            plan, state, work = root / "plan.json", root / "state.sqlite", root / "work"
            write_plan(plan, [task("legacy", 1, episodes=2, seed=7, budget=20, macros=False)])
            result = autodev.run_plan(plan, state, work)["completed"][0]["result"]
            encoded = autodev._canonical(result)
            with sqlite3.connect(state) as connection:
                connection.execute(
                    "UPDATE tasks SET result = ?, result_sha256 = ? WHERE id = 'legacy'",
                    (encoded, autodev._digest(result)),
                )

            checkpoint_path = work / "legacy.json"
            raw = checkpoint_path.read_text()
            checkpoint_path.write_text(
                raw.replace('"seed":7', '"seed":999,"seed":7', 1)
            )
            with patch.object(autodev, "_execute", side_effect=AssertionError("must not execute")) as execute:
                with self.assertRaisesRegex(ValueError, "Invalid completed receipt"):
                    autodev.run_plan(plan, state, work)
                execute.assert_not_called()

    def test_report_fault_preserves_outcome_across_restart(self):
        for fault in ("_counts", "_dispositions"):
            for status in ("failed", "completed"):
                with self.subTest(fault=fault, status=status), tempfile.TemporaryDirectory() as d:
                    root = Path(d)
                    plan, state, work = root / "plan", root / "db", root / "work"
                    write_plan(plan, [task("one", 1, attempts=1, episodes=1)])
                    error = ValueError("stub") if status == "failed" else None
                    with patch.object(autodev, "_execute", wraps=autodev._execute,
                                      side_effect=error) as execute:
                        with patch.object(autodev, fault, side_effect=sqlite3.OperationalError("fault")):
                            with self.assertRaisesRegex(sqlite3.OperationalError, "fault"):
                                autodev.run_plan(plan, state, work)
                        with sqlite3.connect(state) as db:
                            saved = db.execute("SELECT attempts, status FROM tasks").fetchone()
                        resumed = autodev.run_plan(plan, state, work)
                        self.assertEqual((1, status), saved)
                        self.assertEqual(1, execute.call_count)
                        self.assertEqual([], resumed["completed"])
                        self.assertIsNone(resumed["failed_task"])
                        self.assertEqual(1, resumed["counts"][status])

    def test_report_rejects_new_plan_without_losing_completion(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            plan, state, work = root / "plan", root / "db", root / "work"
            original = task("one", 1, episodes=1)
            write_plan(plan, [original])
            extended = root / "extended"
            write_plan(extended, [original, task("two", 2, episodes=1)])
            check = autodev._check_plan_snapshot
            checks = 0

            def before_read(db, expected):
                nonlocal checks
                checks += 1
                if checks == 2:
                    # Deferred BEGIN has not read anything yet.
                    other = autodev._connect(state)
                    try:
                        autodev._sync_plan(other, *autodev._read_plan(extended), work)
                    finally:
                        other.close()
                check(db, expected)

            with patch.object(autodev, "_check_plan_snapshot", before_read):
                with self.assertRaisesRegex(ValueError, "Plan changed"):
                    autodev.run_plan(plan, state, work)
            with sqlite3.connect(state) as db:
                rows = db.execute("SELECT id, attempts, status FROM tasks ORDER BY id").fetchall()
            self.assertEqual([("one", 1, "completed"), ("two", 0, "queued")], rows)

    def test_failures_are_bounded_and_terminal(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            plan, state, work = root / "plan.json", root / "state.sqlite", root / "work"
            write_plan(plan, [task("fail", 1, attempts=1)])
            with patch.object(autodev, "_execute", side_effect=ValueError("negative control")):
                receipt = autodev.run_plan(plan, state, work)
            self.assertEqual("fail", receipt["failed_task"])
            self.assertTrue(receipt["terminal"])
            self.assertEqual({"queued": 0, "completed": 0, "failed": 1}, receipt["counts"])
            self.assertEqual([], autodev.run_plan(plan, state, work)["completed"])

    def test_result_explains_ready_blocked_waiting_and_failed_dependencies(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            plan, state, work = root / "plan.json", root / "state.sqlite", root / "work"
            write_plan(plan, [
                task("blocked", 50, blocked="separately administered packet required"),
                task("waiting", 40, depends=("blocked",), seed=4),
                task("child", 30, depends=("root",), seed=3),
                task("root", 20, attempts=1, seed=1),
                task("fallback", 10, seed=2),
            ])

            with patch.object(autodev, "_execute", side_effect=ValueError("negative control")):
                failed = autodev.run_plan(plan, state, work)
            self.assertEqual("root", failed["failed_task"])
            self.assertEqual({
                "ready": ["fallback"],
                "blocked": [{
                    "id": "blocked",
                    "reason": "separately administered packet required",
                }],
                "blocked_dependencies": [{
                    "id": "waiting", "dependencies": ["blocked"],
                }],
                "waiting": [],
                "failed_dependencies": [{"id": "child", "dependencies": ["root"]}],
            }, failed["dispositions"])

            completed = autodev.run_plan(plan, state, work)
            self.assertEqual(["fallback"], [item["id"] for item in completed["completed"]])
            self.assertEqual([], completed["dispositions"]["ready"])
            final = autodev.run_plan(plan, state, work)
            self.assertEqual([], final["completed"])
            self.assertEqual(completed["dispositions"], final["dispositions"])

    def test_dispositions_propagate_terminal_dependency_causes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            plan, state, work = root / "plan.json", root / "state.sqlite", root / "work"
            write_plan(plan, [
                task("failed-grandchild", 70, depends=("failed-child",), seed=7),
                task("failed-child", 60, depends=("failed-root",), seed=6),
                task("failed-root", 50, attempts=1, seed=5),
                task("blocked-child", 40, depends=("blocked-root",), seed=4),
                task("blocked-root", 30, blocked="separate packet required", seed=3),
                task("waiting-child", 20, depends=("ready-root",), seed=2),
                task("ready-root", 10, seed=1),
            ])

            with patch.object(autodev, "_execute", side_effect=ValueError("negative control")):
                receipt = autodev.run_plan(plan, state, work)
            self.assertEqual("failed-root", receipt["failed_task"])
            self.assertEqual({
                "ready": ["ready-root"],
                "blocked": [{"id": "blocked-root", "reason": "separate packet required"}],
                "blocked_dependencies": [{
                    "id": "blocked-child", "dependencies": ["blocked-root"],
                }],
                "waiting": [{"id": "waiting-child", "dependencies": ["ready-root"]}],
                "failed_dependencies": [
                    {"id": "failed-grandchild", "dependencies": ["failed-root"]},
                    {"id": "failed-child", "dependencies": ["failed-root"]},
                ],
            }, receipt["dispositions"])

    def test_cli_emits_machine_readable_dispositions(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            plan, state, work = root / "plan.json", root / "state.sqlite", root / "work"
            write_plan(plan, [
                task("blocked", 20, blocked="external approval required"),
                task("ready", 10),
            ])
            output = subprocess.check_output([
                sys.executable, "-m", "genesis.autodev",
                "--plan", str(plan),
                "--state", str(state),
                "--workdir", str(work),
                "--max-tasks", "1",
            ], text=True, timeout=30)
            receipt = json.loads(output)
            self.assertEqual("genesis-autodev-result-v1", receipt["schema"])
            self.assertEqual(["ready"], [item["id"] for item in receipt["completed"]])
            self.assertEqual([], receipt["dispositions"]["ready"])
            self.assertEqual([{
                "id": "blocked", "reason": "external approval required",
            }], receipt["dispositions"]["blocked"])


    def test_persisted_receipt_integrity_before_dependency_release(self):
        cases = (
            ("missing", "result = NULL, result_sha256 = NULL"),
            ("mismatch", "result = '{}'"),
            ("malformed", "result = '{'"),
            ("no-attempt", "attempts = 0"),
            ("priority", "priority = 999"),
        )
        for name, mutation in cases:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                plan, state, work = root / "plan.json", root / "state.sqlite", root / "work"
                write_plan(plan, [task("root", 10), task("child", 20, depends=("root",))])
                first = autodev.run_plan(plan, state, work)
                self.assertEqual("root", first["completed"][0]["id"])
                with sqlite3.connect(state) as connection:
                    original = connection.execute(
                        "SELECT result, result_sha256, attempts, priority FROM tasks WHERE id='root'"
                    ).fetchone()
                    connection.execute(f"UPDATE tasks SET {mutation} WHERE id='root'")
                with patch.object(autodev, "_execute", side_effect=AssertionError("must not execute")) as execute:
                    with self.assertRaisesRegex(ValueError, "Invalid (completed receipt|persisted task state)"):
                        autodev.run_plan(plan, state, work)
                    execute.assert_not_called()
                self.assertFalse((work / "child.json").exists())
                with sqlite3.connect(state) as connection:
                    self.assertEqual(("queued", 0), connection.execute(
                        "SELECT status, attempts FROM tasks WHERE id='child'"
                    ).fetchone())
                    connection.execute(
                        "UPDATE tasks SET result=?, result_sha256=?, attempts=?, priority=? WHERE id='root'", original
                    )
                self.assertEqual("child", autodev.run_plan(plan, state, work)["completed"][0]["id"])
                self.assertEqual([], autodev.run_plan(plan, state, work)["completed"])

    def test_rehashed_wrong_result_rejected_before_dependency_release(self):
        for legacy in (False, True):
            with self.subTest(legacy=legacy), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                plan, state, work = root / "plan.json", root / "state.sqlite", root / "work"
                write_plan(plan, [task("root", 10, episodes=2), task("child", 20, depends=("root",))])
                first = autodev.run_plan(plan, state, work)
                self.assertEqual("root", first["completed"][0]["id"])
                original_bytes = (work / "root.json").read_bytes()
                with sqlite3.connect(state) as connection:
                    original = connection.execute(
                        "SELECT result, result_sha256 FROM tasks WHERE id='root'"
                    ).fetchone()
                    receipt = json.loads(original[0])
                    if legacy:
                        receipt = receipt["result"]
                    result = receipt if legacy else receipt["result"]
                    result["skills"] += 1
                    connection.execute(
                        "UPDATE tasks SET result=?, result_sha256=? WHERE id='root'",
                        (autodev._canonical(receipt), autodev._digest(receipt)),
                    )
                with patch.object(autodev, "_execute", side_effect=AssertionError("must not execute")) as execute:
                    with self.assertRaisesRegex(ValueError, "Invalid completed receipt"):
                        autodev.run_plan(plan, state, work)
                    execute.assert_not_called()
                self.assertEqual(original_bytes, (work / "root.json").read_bytes())
                self.assertFalse((work / "child.json").exists())
                with sqlite3.connect(state) as connection:
                    connection.execute("UPDATE tasks SET result=?, result_sha256=? WHERE id='root'", original)
                self.assertEqual("child", autodev.run_plan(plan, state, work)["completed"][0]["id"])

    def test_wrong_executor_result_cannot_complete_task(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            plan, state, work = root / "plan.json", root / "state.sqlite", root / "work"
            write_plan(plan, [task("wrong", 1, episodes=2, attempts=1)])
            original = autodev._execute

            def wrong_result(spec, workdir):
                result = original(spec, workdir)
                return {**result, "skills": result["skills"] + 1}

            with patch.object(autodev, "_execute", side_effect=wrong_result):
                receipt = autodev.run_plan(plan, state, work)
            self.assertEqual("wrong", receipt["failed_task"])
            self.assertEqual(0, receipt["counts"]["completed"])
            self.assertTrue(receipt["terminal"])

    def test_unhashable_dependencies_rejected_before_state_creation(self):
        for invalid in ([[]], [{}]):
            with self.subTest(invalid=invalid), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                plan, state, work = root / "plan.json", root / "state.sqlite", root / "work"
                item = task("bad", 1)
                item["depends_on"] = invalid
                write_plan(plan, [item])
                with self.assertRaisesRegex(ValueError, "Invalid task dependencies"):
                    autodev.run_plan(plan, state, work)
                self.assertFalse(state.exists())
                self.assertFalse(work.exists())

    def test_snapshot_replay_detects_checkpoint_replacement_without_training(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            plan, state, work = root / "plan.json", root / "state.sqlite", root / "work"
            spec = task("snapshot", 1, episodes=2)
            write_plan(plan, [spec])
            result = autodev.run_plan(plan, state, work)["completed"][0]["result"]
            path = work / "snapshot.json"
            original_bytes = path.read_bytes()
            original_replay = checkpoint.run_checkpointed
            replayed = []

            def replaced(snapshot, *args, **kwargs):
                self.assertNotEqual(path, snapshot)
                self.assertEqual(original_bytes, snapshot.read_bytes())
                replayed.append(snapshot)
                path.write_bytes(b"replacement")
                return original_replay(snapshot, *args, **kwargs)

            with patch.object(checkpoint, "run_checkpointed", side_effect=replaced):
                with patch.object(checkpoint, "synthesize", side_effect=AssertionError("unexpected training")):
                    with self.assertRaisesRegex(ValueError, "Invalid completed checkpoint"):
                        autodev._checkpoint_evidence(spec, work, result)
            self.assertEqual(1, len(replayed))
            self.assertFalse(replayed[0].exists())
            self.assertEqual(b"replacement", path.read_bytes())
            path.write_bytes(original_bytes)
            self.assertEqual([], autodev.run_plan(plan, state, work)["completed"])


if __name__ == "__main__":
    unittest.main()

