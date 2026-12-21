# Experience-based budget pilot selection

This opt-in advisory selector consumes an explicit bounded list of retained
budget-outcome receipts plus their original plan and checkpoint directory.
It recomputes the analysis with the current executor identity and rejects any
receipt mismatch before ranking. No arbitrary directory scan or training occurs.
Only the same control budget, episode count, macro setting and candidate
budget contribute to rankings. Histories for different settings are ignored.
Identical development outcomes for a seed count once; inconsistent outcomes
for the same seed cause abstention for that candidate. A proposed seed that
has already been observed for the candidate is not treated as fresh evidence.

Ranking policy: prioritize two or more favorable observed seeds with only
ties otherwise; next explore unobserved candidates; next consider mixed or
insufficient observations. Deprioritize candidates with two or more control
dominance observations and only ties otherwise. Reject conflicting histories
and over-ceiling pairs. Lower workload breaks ties. This is a heuristic,
not a statistical confidence test; no evidence of transfer is established.
The existing gap planner must independently find qualifying development
failures before the selected budget becomes an advisory proposal.

```sh
python -m genesis.experience_selection --events results/development/events.jsonl \
  --observed-budget 10 --candidate-budgets 20 30 --episodes 3 --seed 8 \
  --max-evaluations 120 --history previous-plan.json previous-work previous-receipt.json
```

History is caller selected, not a complete or independently authenticated
record. Reanalysis detects mismatched receipts but cannot detect coordinated
rewriting of checkpoints and receipts. Full checkpoint hashes identify
sources; ranking ignores report-only final outcomes. Distinct seeds may
have different adaptive task sequences. The selector does not authorize or
execute any task, update learner behavior, or promote skills.
