# Bounded autonomous development controller

Status: draft-only research infrastructure. This is not a daemon, deployment,
promotion gate, independent evaluation, or evidence that Genesis can modify its
own code.

## Concrete failure addressed

Genesis can resume one deterministic training run, but it cannot durably choose
the next ready item when another candidate is blocked. A periodic coordinator
therefore has to repeat selection and deduplication work outside the project.

Prediction: given the same pre-authorized data plan, the controller selects the
highest-priority ready item, never selects a blocked item or an item with unmet
dependencies, completes each item once, and resumes an interrupted checkpoint
without changing the direct training result.

## Frozen version-1 boundary

The plan is JSON data. The only allowlisted operation is
`checkpoint_training`, which calls the existing bounded `run_checkpointed`
function. The controller does not execute plan-supplied code or shell commands,
use the network, access a protected evaluator, alter costs or permissions,
change promotion rules, merge code, or create more schedules.

The SQLite ledger provides a single-writer transaction, immutable task specs,
append-only plan evolution, dependency and blocked-state tracking, bounded retry
counts, result digests, and exactly-once completed records. The training
checkpoint remains the source of truth for episode-level interruption recovery.
Completed ledger receipts bind the public result to the checkpoint bytes and the
current checkpoint executor identity. A valid legacy result is upgraded only
after its checkpoint schema, checksum, configuration, completed episode count,
and identity validate; missing, changed, or incompatible evidence fails closed.
New and persisted receipts (including legacy records) must additionally match a
summary reconstructed from the completed checkpoint via the existing resume
path. This validates event structure and reconstructed learning state without
additional training episodes. The replay uses a private temporary copy of the
exact bytes already hashed and validates that the original bytes are unchanged
afterward; it never resumes the live checkpoint. The single-writer contract
still applies. It does not establish independent benchmark truth
or defend against coordinated malicious rewriting of both checkpoint and ledger.
Contention during ledger setup, plan synchronization, or task selection fails
with the same stable controller error; releasing the writer permits an ordinary
retry without duplicated task execution.
If a process ends between checkpoint writes and ledger commit, the next run
re-enters the same task with explicit checkpoint resume. Existing task mutation
or removal fails closed.

Before selecting work, the controller checks that every completed task has
all its prerequisites marked completed. For example, restoring A to queued
while leaving B completed in A → B → C stops the entire batch before C can
run. A valid receipt for B alone cannot establish a consistent history.
This is different from resuming B when A is completed and C has not run.

On an unmet-prerequisite error, stop the writer and preserve the inconsistent
ledger and checkpoints for diagnosis. Restore the plan, SQLite state and
checkpoint directory together from a known consistent backup before retrying.
Do not mark tasks complete manually or discard receipts to force a restart.
The controller does not repair inconsistent history automatically.

Every result also reports deterministic queued-task dispositions. `ready`
contains selectable task IDs; `blocked` carries explicit plan reasons;
`blocked_dependencies` names immutable blocked roots; `waiting` names genuinely
incomplete prerequisites; and `failed_dependencies` names terminal failure
roots, including roots reached through queued descendants. Failure takes
precedence if both terminal cause types are reachable. This prevents a periodic
caller from treating transitively unavailable work as retryable and repeatedly
invoking a plan whose remaining tasks cannot run.

## Acceptance and negative controls

- highest-priority ready selection; blocked and unmet-dependency items skipped;
- direct-run result and checkpoint byte parity;
- interruption recovery without an extra ledger attempt;
- completed-task deduplication and append-only new-task intake;
- completed checkpoint and executor-identity binding, including validated
  one-time legacy receipt migration;
- rejection of task mutation, removal, dependency cycles, non-allowlisted
  operations, symlink work paths, and out-of-range budgets;
- terminal stop at the task's bounded attempt ceiling.
- machine-readable separation of ready, explicitly blocked, temporarily waiting,
  blocked-dependency, and terminally failed-dependency tasks, including
  transitive terminal causes.

Run a single bounded item:

```bash
python -m genesis.autodev \
  --plan research/autodev_plan_example.json \
  --state .genesis/autodev.sqlite \
  --workdir .genesis/checkpoints \
  --max-tasks 1
```

### Optional recovery reporting

Pass `--report-progress` (Python: `report_progress=True`) to add a
`progress` object to each entry in `completed` for this invocation only.
For example, resuming one saved episode toward a target of two gives
`{"checkpoint_present": true, "prior_episodes": 1, "new_episodes": 1}`.
A saved empty checkpoint differs from a fresh start by the presence flag.
A fully recovered checkpoint contributes zero new episodes.

Counts describe committed events, not physical search starts, interrupted
work or total compute. Under the single-writer contract, reporting adds one
bounded read for existing checkpoints and checks that the saved events remain
a prefix of the verified final history. No progress field is persisted in
receipts. Omit the flag for the original output; no migration is required.

Rollback is deletion of the controller branch or, after integration, reverting
its merge commit. Learner defaults and the existing checkpoint implementation
are unchanged.

