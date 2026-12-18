# Separate penalties for encoder features in a ridge classifier

A stronger ridge penalty on encoder weights recovered some of the loss
from adding the embeddings to the patch color and texture baseline.
At the largest declared multiplier, trained additions averaged
30.73–30.80%, compared with 31.40% for the low-level control alone.
The matching random addition averaged 30.73%.

## Original fitting-fold accuracy

The comparison reuses the same 500 CIFAR-10 fitting images and five
classifier folds as December 16. Each encoder row averages three
matched seeds. The penalty on the 84 low-level columns stays at 0.1.
The multiplier applies to the 128 standardized embedding columns.
[Declared protocol](MULTIBLOCK-GROUP-RIDGE-2026-12-18-PROTOCOL.md)

| Addition | 1× | 4× | 16× | 64× |
| --- | ---: | ---: | ---: | ---: |
| Prediction-only encoder | 29.60% | 29.47% | 30.53% | 30.73% |
| Position-margin encoder | 29.67% | 29.73% | 30.60% | 30.80% |
| Matched random encoder | 28.87% | 29.47% | 30.20% | 30.73% |

At 64×, the position-margin arm ties the low-level control on seed 29
with 20 recoveries and 20 regressions. Seeds 31 and 37 lose two and
seven net correct predictions. On the three within-quadrant shuffles,
the trained additions score 30.53–30.73% with the original heads.
The low-level input stays invariant, so its score stays at 31.40%.

The equal-penalty run reproduces the December 16 original scores and
paired comparisons on every view. This experiment describes the
sensitivity of one ridge readout on fitting images. The comparison
leaves held-out performance and other classifier recipes open.

## Reproduce the comparison

Keep the December 15 encoder feature cache and December 16
patch-distribution and classifier bundles. Both commands read the same
frozen features and fit 180 ridge heads, five per encoder and penalty.
The second command verifies the resulting report against the first.
The fitted heads are temporary. Use the recorded CPU setup with
Python 3.12.14 and PyTorch 2.8.0. The command sets one CPU thread.

```sh
PYTHONPATH=src .venv/bin/python -m experiments.run_multiblock_group_ridge_20261218
PYTHONPATH=src .venv/bin/python -m experiments.run_multiblock_group_ridge_20261218 --verify
```

The report lives in `runs/multiblock-group-ridge-20261218/results.json`.
The verification run also succeeded with unavailable dataset and
checkpoint paths. The [December 16 comparison](MULTIBLOCK-PATCH-DISTRIBUTIONS-2026-12-16.md)
describes how to prepare the retained caches.
