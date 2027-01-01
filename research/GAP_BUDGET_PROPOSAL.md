# Development-gap budget proposal

The optional read-only planner consumes a caller-supplied development training
`events.jsonl` file and counts failed validation episodes that reached the
declared per-episode candidate limit. It selects no final/holdout outcomes;
the projection digest covers only episode, depth, validation success and
evaluation count. The file is bounded and sequentially validated, but its
provenance and stated original budget are not authenticated.

If at least the requested number of failures at a depth exhausted the budget,
the planner proposes two independent checkpoint-training tasks with the same
explicit seed, episode count and macro flag, and different candidate budgets.
Both have one permitted attempt. The whole pair must fit the supplied
candidate-evaluation ceiling or neither is proposed. No qualifying gap also
causes abstention.

Because the adaptive curriculum can diverge as training progresses, this is
a budget sensitivity pilot, not a depth-targeted intervention, causal
attribution, fixed-task paired evaluation, or evidence of a learning gain.
The proposed plan is for review; it is never written or executed automatically.
A human or separately authorized coordinator must approve it; results require
independent evaluation before promotion.

```sh
python -m genesis.gap_budget_proposal --events results/development/events.jsonl \
  --observed-budget 20 --higher-budget 40 --episodes 5 --seed 71 \
  --max-evaluations 300
```

The example parameters are illustrative, not measured improvement.
