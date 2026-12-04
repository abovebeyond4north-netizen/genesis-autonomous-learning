# Nonstationary motif shift — frozen protocol v1

Frozen before implementation or results. This is a development-only test of
the documented nonstationarity gap, not a production-policy change.

- Seeds 500–509. Two phases, 20 training tasks per phase, one 30-task fresh
  panel per phase, and a fixed 30-task phase-one retention panel. Candidate
  budget 300 per task. All arms receive identical task identities and arm
  order rotates by seed and phase.
- Phase one is biased toward motifs `inc,rotl` and `double,inc`; phase two
  shifts to disjoint motifs `dec,invert` and `xor1,dec`.
  The primitive set, byte domain, evaluator split and search budget remain
  fixed, isolating a task-distribution shift rather than an API change.
- Arms: `persistent` retains verified phase-one macros; `reset_at_shift`
  clears its library before phase two; `no_macro` never offers or stores
  macros. Validation may add a program only during training. Fresh and
  retention evaluation are read-only and final scores never affect learning.
- Record task/outcome/skill digests, pre/post skill counts, pass rates,
  failures, candidate evaluations, expanded nodes and setup-inclusive time.
  Retain phase-one fresh success as a positive baseline and `no_macro` as the
  causal memory ablation.
- Correctness gate: all ten seeds complete, task digests match across arms,
  evaluation does not mutate memory, budgets hold, output is write-once, and
  deterministic non-timing results reproduce locally.
- Phase-two classification versus `reset_at_shift`: benefit if persistent
  fresh accuracy is at least 5 percentage points higher without more than
  10% extra candidate work; harm if at least 5 points lower; otherwise null.
  Report old-family retention and comparisons with `no_macro` regardless of
  direction. These are descriptive thresholds, not statistical proof.
- Stop after this single frozen ten-seed study. Do not tune on seeds 500–509,
  promote a policy, or query protected/independent data. A non-null result
  requires a separately frozen confirmation on new motifs and seeds.

Reproduce with `python -m genesis.nonstationary --output results/nonstationary-v1.json`.
Standard library only, no network/provider calls. Same-operator synthetic DSL;
no claim of open-world learning, autonomous invention or general intelligence.
