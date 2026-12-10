# Resource learning: opt-in validation-to-discovery pilot

The CLI runs an isolated Genesis development session and ranks gaps from repeated
validation failures at each synthesis depth. Final-evaluation scores do not
enter gap selection. The discovery lane uses only a local, operator-provided
registry, follows only registered links, and writes its observed source evidence
and experience to an SQLite ledger. An episode/candidate cap and a global
source-read cap bound the run; unattempted gaps are reported.

Every registry entry must pin the canonical JSON SHA-256 of its local source.
A changed source is unreadable until the operator explicitly updates that pin;
updating it changes the catalog identity, so the source cannot inherit ordering
experience earned by an older revision.

Source observations are never executed, used to alter the trainer, or promoted
to skills. Configured origins and different pinned JSON revisions are *not*
proof of real-world provenance independence. A `corroborated` status means
two locally distinct pinned records with different configured origins agree
**and** every authorized reachable source was read successfully. When two
visited records agree but the frontier is not exhausted or a source cannot
be authenticated/read, the result is `provisional_evidence` with `value: null`.
The `visited_agreement`, `pin_failed_sources`, `unreadable_sources`,
`duplicate_content_groups`, and `coverage_complete` receipt fields preserve
the reason; explicit observed disagreement is `conflicting_evidence`.
Exact-content copies under different origin labels count only once. Older
policy-version receipts cannot influence new ordering experience, so a migrated
ledger may require fresh local acquisition. The six-family study's frozen
historical receipt is not rerun or retroactively reinterpreted as proof of
complete-source resolution. A failed development validation identifies a
search target, not its root cause. Public-corpus claims and skill promotion
remain prohibited without separate evidence and independent review.

From the repository root, using the demo folder distributed beside the patch:

```sh
python -m genesis.resource_learning --registry /path/to/demo/registry.json \
  --ledger /path/to/fresh.sqlite --seed 3 --episodes 20 --candidate-budget 1 --read-budget 3
```

Run once with read budget 3, once with 4, then once with 3 using the same fresh
ledger. The synthetic demo orders an irrelevant source ahead of two useful
sources; experience puts the useful sources first on the third run. This is a
within-graph test, not transfer to a new source family. Freeze that test and
an independent ground-truth scorer before considering an authorized public
corpus pilot or allowing verified resource evidence to change training.
