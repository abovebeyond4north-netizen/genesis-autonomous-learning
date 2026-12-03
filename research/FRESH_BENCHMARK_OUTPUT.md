# Fresh-start benchmark verification — 2026-12-03

## Defect and fix

The existing paired benchmark loads skills from `output/adaptive_train/skills.json` when a previous run used the same destination. A rerun therefore does not start from zero. Reject benchmark-owned output paths before training (including dangling symlinks); reserve the new training directory exclusively. Multi-seed runs check all planned seed directories before starting. External stdout capture is allowed, preserving compatibility with scheduled validation. This is not a filesystem security boundary; concurrent external modifications are unsupported.

A local behavioral reconstruction (not a byte-identical checkout; network DNS prevented cloning) reproduced the published seed-42 result: 94/100 vs 86/100, 6006 vs 10972 candidate evaluations, 22 skills. Reusing the directory yielded 88/100 vs 86/100, 6276 vs 10972 evaluations, 30 skills. A refined guard rejected reuse, preserved the saved skills, supported pre-created stdout capture, and reproduced the fresh result.

## Exploratory replication

Protocol selected before this local execution: seeds 100–119, 100 training episodes and 100 frozen paired evaluation tasks per seed, equal 300 candidate budget, fresh directories, unchanged task family. No selection or tuning on the results.

| Seed | Adaptive passes | Baseline passes | Adaptive evaluations | Baseline evaluations |
|---:|---:|---:|---:|---:|
|100|97|81|4501|12204|
|101|88|72|6428|14101|
|102|97|79|4194|10718|
|103|94|78|4823|12228|
|104|96|77|3642|12153|
|105|85|76|7707|12424|
|106|94|73|5187|14287|
|107|98|79|3377|10702|
|108|97|78|4383|12148|
|109|97|77|3443|10773|
|110|96|81|4476|10466|
|111|95|73|4262|12610|
|112|97|79|4007|10786|
|113|97|88|4492|9008|
|114|93|88|4404|9312|
|115|94|75|5078|12798|
|116|97|78|3717|11640|
|117|93|82|4841|10767|
|118|92|75|5456|12578|
|119|87|80|6187|10848|

Totals: 1884/2000 vs 1569/2000, 94605 vs 232551 candidate evaluations. Mean per-seed accuracy delta +15.75 percentage points, sample SD 4.90 pp, mean per-seed evaluation reduction 59.16%; 20 positive, 0 ties, 0 negative. Candidate evaluations do not measure setup-inclusive wall time or compute cost.

## Required repository replay

```sh
python -m unittest discover -s tests -v
python -m genesis multiseed --seed 100 --runs 20 --episodes 100 --tasks 100 --budget 300 --output results/fresh-replication-100-119
```

Check all 20 per-seed counts against the table. Any discrepancy must be retained and investigated, not silently discarded. Use an unused output path. The local reconstruction is preliminary, not exact-checkout or independent replication, and the shared synthetic DSL does not establish open-world transfer. The scheduled receipt PR #5 remains a separate acceptance gate.
