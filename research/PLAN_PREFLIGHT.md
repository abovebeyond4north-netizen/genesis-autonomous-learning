# Read-only training plan preflight v1

A controller plan can contain individually valid tasks yet exceed an operator's
aggregate candidate-evaluation ceiling. This opt-in audit reuses the current
plan parser, traverses immutable blocked dependencies, and reports worst-case
candidate evaluation work units (episodes × budget × allowed attempts). The
reachable ceiling includes all non-permanently-blocked tasks, even waiting
ones; this is a conservative empty-state estimate, not remaining ledger work.
It excludes crash-recovery restarts, other computation, elapsed time, costs and
unrelated processes. It is not a runtime resource enforcement mechanism.

Identical reachable training configurations are flagged for review, not
automatically removed: repeated experiments can be intentional controls.
No training, network access, ledger mutation, task generation, new scheduling,
or authorization occurs. Exit code 2 indicates the reachable estimate exceeds
the explicitly supplied ceiling; 0 means only that the estimate fits.

```sh
python -m genesis.plan_audit --plan research/autodev_plan_example.json --max-evaluations 10000
python -m unittest discover -s tests -p 'test_plan_audit.py' -v
```

For the example plan the two reachable tasks each have a retry ceiling of 4800,
and the blocked task has a ceiling of 2400. The total is 12000; the reachable
ceiling is 9600. A 10000 ceiling permits the estimate, while 9599 does not.
All future integrations must preserve explicit execution authorization and
independently verify any claimed learning gain.
