# Budget pilot outcome analysis

The optional analyzer accepts the exact two-task budget pilot plan and completed
checkpoints produced by the controller. It checks the checkpoint envelope,
executor identity, configuration, episode count and the development projection.
No training is performed. Final accuracy and candidate programs are not used
for comparison. Full checkpoint hashes are retained as provenance identifiers.
This checks structural consistency, not the truth of recorded events.

The report compares validation pass counts and actual candidate evaluations
recorded for completed episodes. A result is described as observed dominance
only when one run is at least as good in both dimensions and strictly better
in one; otherwise it is a trade-off or tie. Different depth distributions
are flagged. Matching depth counts or seeds do not imply identical tasks.
No causal claim, independent holdout gain, or automatic promotion is made.

```sh
python -m genesis.budget_outcome --plan approved-plan.json --workdir .genesis/checkpoints
```

Optionally supply `--retain existing-receipt-directory` to save the
content-addressed report. Retention is explicit, local, idempotent, and never
overwrites existing content. A conflicting existing file fails closed. The
directory is assumed operator-controlled; this is not tamper-proof storage or
a persistent autonomous learner. The report digest binds the reported content,
not the truth of the underlying claims. No retained result is automatically
fed back into training or future proposal selection.
