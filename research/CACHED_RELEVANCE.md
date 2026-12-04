# Cached relevance retrieval — frozen protocol v1

Frozen before implementation or results. Follow-up to consolidation-v1.

- New seeds 300–319, four sessions, 25 matched training tasks and two
  50-task evaluation panels per session, candidate budget 300. Three arms:
  unrestricted, original direct relevance, cached relevance. 30,000
  task executions per replication. Use identical longitudinal task streams.
- Cached relevance retains the same ordered library and produces exactly
  the original relevance ranking, using precomputed 256-byte behavior
  tables. Tables are constructed at promotion only, bounded to 128 entries.
  Do not cache unseen evaluator inputs or scores. Evaluation may read
  tables but cannot mutate the memory. No new semantic deduplication.
- For each task, compare ranking/results via panel outcome digests, skill
  digests, candidate and expansion counts. Cached/direct outcomes must
  match exactly, including training. Test exhaustive table equivalence,
  duplicate/capacity behavior, and ordered retrieval under ties.
- Record setup-inclusive elapsed time, training/panel results, candidate
  counts, expanded nodes, direct ranking program applications, cached
  construction program applications, table lookups and payload bytes.
  Rotate arm order as in consolidation-v1. Do not equate candidate counts
  or table reads with CPU cost. Wall time is descriptive, not a hard budget.
- Correctness gate: all 20 seeds, matching task digests, exact cached/direct
  behavior, no evaluation mutation, bounded cache, full suite passing.
- Descriptive optimization criteria, compared with direct relevance:
  at least 80% fewer policy program applications and at least 5% lower
  total elapsed time in at least two of three Python versions.
  Compare separately with unrestricted: final fresh/retention accuracy
  within -1 pp, at least 10% fewer candidate evaluations, and no elapsed
  time increase in at least two environments. These are exploratory gates,
  not formal noninferiority. No production policy promotion from this study.
- Report all results regardless of direction. No parameter tuning on these
  seeds. No claim of independent verification, arbitrary-domain semantic
  equivalence, or general intelligence. Use standard library only.

Reproduce: `python -m genesis.cached_relevance --output results/cached-relevance-v1.json`
with a new path. This is an experimental optimization, not a change to
the existing learner or checkpoint format. Adaptive selection/fallback
is deferred until these results establish whether the optimization is useful.
