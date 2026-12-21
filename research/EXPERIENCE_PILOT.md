# Frozen development-only experience pilot v1

This experiment exercises the gap proposal, workload preflight, task controller,
checkpoint analysis, retention and experience selector end to end in a private
temporary directory. No external services or automatic scheduling are added.

Frozen before outcomes: 12 episodes per run; control budget 8; candidates
16, 32 and 64; development seed 7; acquisition seeds 11 and 12; evaluation seeds
21, 22 and 23. The cold selector has no history; the warm selector uses all six
acquisition pairs, never evaluation outcomes. Both face the same ceiling of
864 candidate evaluations per evaluation seed. Actual spending need not match.

The report separately charges shared development, warm acquisition and each
arm's actual completed-run evaluation cost. It counts abstentions explicitly
and compares validation passes only on seeds where both arms produced results.
Do not interpret an abstention as a win, a loss, or zero task accuracy.
A tie, negative or inconclusive result is acceptable; the regression tests
verify experimental bookkeeping, not superiority.

Run `python -m genesis.experience_pilot` for a reproducible JSON report.
The existing test suite also prints a digest-bound receipt in CI logs.
No new workflow or runtime dependency is introduced.

Limitations: adaptive curricula may generate different tasks even with the same
seed; this is development-only, not a fixed-task held-out benchmark. The small
sample does not support a statistical superiority claim. History has a real
acquisition cost. The same operator developed and runs the study; independent
evaluation and any promotion decision remain separate. The frozen protocol
must not be tuned after observing results and then presented as original.
