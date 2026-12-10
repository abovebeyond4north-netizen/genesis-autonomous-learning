import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from genesis import autodev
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

            def interrupted(checkpoint, episodes, seed, budget, *, resume, use_macros):
                Path(checkpoint).parent.mkdir(parents=True, exist_ok=True)
                Path(checkpoint).write_text("partial")
                calls.append(resume)
                raise KeyboardInterrupt("injected crash")

            with patch.object(autodev, "run_checkpointed", side_effect=interrupted):
                with self.assertRaises(KeyboardInterrupt):
                    autodev.run_plan(plan, state, work)

            def resumed(checkpoint, episodes, seed, budget, *, resume, use_macros):
                calls.append(resume)
                self.assertTrue(Path(checkpoint).exists())
                return {"resumed": resume, "episodes": episodes}

            with patch.object(autodev, "run_checkpointed", side_effect=resumed):
                receipt = autodev.run_plan(plan, state, work)
            self.assertEqual([False, True], calls)
            self.assertTrue(receipt["completed"][0]["result"]["resumed"])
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
            root = Path(directory)
            plan = root / "plan.json"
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
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            plan, state, work = root / "plan.json", root / "state.sqlite", root / "work"
            write_plan(plan, [campaign_task("cycle-1", 10, 1)])
            controlled = autodev.run_plan(plan, state, work)["completed"][0]["result"]

            from genesis import autonomous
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

            from genesis import autonomous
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
            self.assertEqual("nonimprovement_cap", finished["stop_reason"])
            with self.assertRaisesRegex(ValueError, "stopped before target cycle"):
                autodev._execute(campaign_task("after-stop", 1, 6), stopped)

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


if __name__ == "__main__":
    unittest.main()

