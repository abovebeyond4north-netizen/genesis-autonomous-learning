# Acquisition early stopping: strict repayment policy

The exact cost-aware follow-up at commit 2d00d5e048615525fcd1c405ecaf80b3dad480f4
reported acquisition deltas -96 and +88, acquisition cost 1078, and identical
baseline/selected performance of 19/48 validation passes. The full receipt is
preserved in research/receipts/cost_aware_pilot_v1.json. Two CI logs matched
the receipt digest; full workflow completion is checked separately.

Under the original frozen rule, all acquisition seed deltas must be positive
and the minimum delta times the fixed future-run horizon must strictly exceed
total acquisition cost. Adding observations cannot increase the minimum or
reduce cumulative acquisition cost. Therefore a nonpositive observed delta,
or a repayment forecast already at or below spent cost, cannot become eligible
by acquiring more observations. Stop that acquisition branch without changing
the underlying research objective or declaring all alternatives impossible.
Also stop if the next full pair cannot fit the remaining acquisition ceiling.

A retrospective replay stops after seed 41 (cost 510), rather than acquiring
seed 42 (cost 568), which would have avoided 568 candidate evaluations
(52.7% of the original acquisition cost). This is a counterfactual from the
preserved receipt, not new measured prospective savings. No new campaign is
launched and neither frozen protocol is edited. The rule does not determine
whether to acquire the first pair, or generalize to a different utility,
horizon, or policy. No independent evaluation or automatic execution.

Four new tests cover early stopping, bounded continuation soundness, frozen
receipt replay and input validation. Existing CI still runs prior regression
experiments, so this change does not claim zero computational overhead.
