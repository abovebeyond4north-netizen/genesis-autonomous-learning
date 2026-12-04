# Selective skill consolidation — protocol v1

Frozen before execution. Motivated by longitudinal-v1: persistent memory reduced
search but did not reliably improve accuracy versus resetting each session.

## Design
- New seeds 200–219; four sessions, 25 training tasks, 50 fresh evaluation
  tasks per session and a fixed 50-task retention panel. Use the longitudinal
  task generator with those seeds, fixed schedules and 300 candidate cap.
- Four arms, same tasks and one-use judges:
  1. unrestricted: existing SkillLibrary semantics, cap 128;
  2. semantic: retain at most one representative per exact 256-input
     truth table, replace with shorter representative when available;
  3. recent: retain at most 12 recently validated distinct programs;
  4. relevance: retain the unrestricted library, offer at most 12 macros to
     search per task, rank using agreement with visible examples, then shorter
     distance to maximum task depth, then lexical program order.
- Promotion uses training validation only; evaluation is frozen and cannot
  alter libraries. No tuning on final results. In the recent arm successful
  re-observation refreshes recency; one-primitive programs are not stored.
- Measure training and panel passes, failures, candidate evaluations, expanded
  nodes, stored and offered skills, policy-specific scoring work (program
  applications for semantic signatures or relevance ranking), and elapsed
  time including policy work. Candidate counts alone are not total compute.
- Rotate arm execution order. Compare each intervention against unrestricted
  on final fresh and retention accuracy, mean per-seed paired differences,
  sample SD and wins/ties/losses, cumulative work and final stored size.
- A descriptive candidate for further evaluation must lose no more than
  1 percentage point mean accuracy on either final panel and reduce total
  candidate evaluations by at least 10%. This is NOT statistical noninferiority,
  a wall-time guarantee, or promotion of a new default policy.
- Correctness gates: all seeds complete, same task digests, bounded libraries
  and candidate counts, nonmutating evaluation, reproducible deterministic
  results across versions. Retain negative outcomes. No policy automatically
  replaces the existing learner. All policies and thresholds fixed here.
- Finite DSL truth-table equivalence is exact within the 8-bit input domain;
  shorter representatives may change search behavior. Relevance scoring is
  a heuristic and may exclude useful compositional prefixes. Recent forgetting
  may lose useful skills. No claims of unrelated-domain transfer or AGI.

Run: `python -m genesis.consolidation --output results/consolidation-v1.json`
on a fresh path. Standard library only. Same-operator CI is not independent
external verification. No additional infrastructure or paid provider calls.
