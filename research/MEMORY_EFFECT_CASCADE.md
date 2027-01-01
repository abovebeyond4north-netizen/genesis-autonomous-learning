# Genesis memory-effect cascade (frozen protocol)

Status: frozen before implementation on 2026-12-04.

## Question
Did retained macro memory cause the phase-two retention advantage observed by the merged nonstationarity study, or was it an access/work artifact?

## Fixed design
- Development-only synthetic affine DSL; same-operator internal evaluation, not independent verification.
- Fresh seeds 600–609. No tuning or replacement after results are observed.
- Two fixed motif phases, 20 training tasks per phase, 30 phase-current evaluation tasks, and 30 phase-one retention tasks per seed.
- Candidate budget: 300 per task. One complete study is the stop rule.
- Arms: persistent memory, the identical persistent library with macro access masked only during evaluation, reset at the phase shift, and no-macro training/evaluation.
- Persistent/full and persistent/masked evaluations use identical tasks and an immutable snapshot of the same trained library. Evaluation must not mutate memory.
- Record task, source, skill, and outcome digests; preservation counts; offered macros; macro utilization; pass rates; candidate evaluations; expansions; and setup-inclusive elapsed time.

## Competing explanations and falsifiers
1. **Causal memory benefit.** Preserved macros are offered and used; full access beats the paired masked evaluation by at least 5 percentage points on retention or fresh tasks without more than 10% candidate overhead. Falsified by zero utilization or no bounded gain.
2. **Preserved but inactive memory.** Skills survive, but access/utilization is absent and full access matches masking. Falsified by observed utilization plus a paired bounded gain.
3. **Access overhead or harm.** Full access matches accuracy with more than 10% candidate overhead, or loses at least 5 percentage points. Falsified by a bounded benefit without excess work.
4. **Seed/task artifact (null).** Paired effects are inconsistent across fresh seeds. Falsified only by a stable paired effect; descriptive thresholds are not external proof.

## Integrity and acceptance
Acceptance requires deterministic reruns, disjoint task seeds, matched paired tasks, immutable evaluation state, all existing tests plus focused tests passing, and a machine-readable receipt. A null or harmful result is accepted evidence. No protected holdout, paid service, deployment, promotion, or claim of open-world learning is permitted.
