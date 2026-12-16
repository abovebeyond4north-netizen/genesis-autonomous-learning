# Cost-aware meta-learning follow-up v1

The frozen prior receipt is preserved in research/receipts/experience_pilot_v1.json
from exact head 75725f1796b6b2b516f86deb114fce3f9eb58a90; its push and PR
workflows passed. Both arms obtained 14/36 validation passes; experience cost
2003 extra evaluations. Do not modify or reinterpret that protocol.

This follow-up fixes the baseline at 16 and challenger at 32, both compared
against search budget 8 for 12 adaptive episodes. Acquisition seeds 41/42
and fresh evaluation seeds 51–54 are disjoint from the prior protocol.
Worst-case acquisition candidate evaluations: 1536; each evaluation arm
has ceiling 480 per seed. The utility parameter is explicit; CI freezes an
illustrative value of 100 candidate evaluation units per validation success.
This value is a research choice, not the user's stated preference.

Select the challenger only if both acquisition seed utility deltas are
positive and the smallest delta times four future runs strictly exceeds
the acquisition cost. Otherwise retain the baseline. Measure net utility
after charging all acquisition work, including unsuccessful investigations.
No re-selection from evaluation outcomes. An unfavorable outcome is valid.

`python -m genesis.cost_aware_pilot --value-per-pass 100`

This measures one small development-only comparison. The repayment forecast
is not a confidence bound and adaptive task sequences may differ. There
is no independent evaluation, learner modification, automatic activation,
or monetary return claim. Candidate evaluations exclude other computational
overhead. The new protocol is frozen before results are observed.
