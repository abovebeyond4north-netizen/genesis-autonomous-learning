# Adaptive retrieval controller — protocol v1

Frozen before implementation and execution. Motivation: cached relevance
passed the direct-ranking efficiency gate but failed the 10% candidate-saving
gate against unrestricted retrieval.

## Controller and controls
- New seeds 400–419, four sessions of 25 training tasks, two 50-task
  evaluation panels (fresh and fixed retention) each session, budget 300.
- Three arms: unrestricted, fixed cached relevance (12 offered macros),
  adaptive. All retain at most 128 programs, use identical task draws,
  and validate/promote only on training. Adaptive and fixed cached arms
  construct the same type of behavioral table at promotion.
- Adaptive selects between unrestricted and cached relevance. If at most
  12 skills are stored, use unrestricted (identical offers). Otherwise
  context is task depth (1–4) and library size (13–24 or 25+).
- Training only: collect at least three validation observations per action
  in each context by alternating under-sampled actions (ties unrestricted).
  Subsequently use relevance only when its Beta(1,1)-smoothed validation
  pass estimate is no more than 0.05 below unrestricted and its mean
  candidate count is at least 10% lower. Otherwise abstain to unrestricted.
  Every eighth eligible observation in a context explores the less-sampled
  action; ties alternate by completed exploration count. This fixed heuristic
  is not a calibrated confidence bound. No parallel searches or budget reset.
- Evaluation only: use the same conservative decision rule with no
  exploration and no updates, including no promotion. For contexts lacking
  three samples of each action, abstain to unrestricted. Final scores
  never affect policy selection. No changes to existing production defaults.
- Rotate arms per seed/session; report task identities, outcome digests,
  validation counts, selected strategies, context observations, cache bytes,
  ranking work, candidate counts, expanded nodes, and setup-inclusive timing.
- Correctness: all seeds and tests complete; matching task digests;
  immutable evaluation knowledge/controller state; one bounded search per
  task; deterministic non-timing receipts agree across Python versions.
- Descriptive comparison: against each fixed control separately, final fresh
  and retention accuracy no more than 1 pp worse, at least 10% fewer total
  candidate evaluations, and no elapsed-time increase in two of three
  environments. No tuning on these seeds; report all failures. This is not
  formal noninferiority or hard wall-time matching. A positive outcome
  would motivate a separate confirmation, not automatic default promotion.

Reproduce: `python -m genesis.adaptive_retrieval --output results/adaptive-retrieval-v1.json`.
Standard library only. Same-operator synthetic DSL evaluation; no claim of
general intelligence or unfamiliar-domain transfer.
