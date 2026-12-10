# Regional RGB kernel comparison

On the original image view, radial basis function (RBF) ridge using
only regional color scored 24.80%. Adding residuals from the
prediction-only or position-margin encoder raised the average to
26.60% or 26.80%. The matched random encoder residuals also raised
the average to 26.33%. Linear regional RGB reached 27.20%.

Each trained arm won two of its three original-view comparisons with
matched random residuals. Its average edge dropped to 0.27 and 0.47
percentage points, respectively. Under the December 7 quadratic RGB
setup those edges were 2.53 and 2.67 points. The comparison changes
both the embedding projection and the class head, so it measures
sensitivity to the readout rather than the cause of the difference.
[December 7 results](MULTIBLOCK-RESIDUAL-2026-12-07.md)

## Accuracy on the fitting folds

Accuracy is a percentage. Combined readouts average three seeds, using
the same 500 CIFAR-10 images for every seed. The linear and RBF color
controls use the same five scoring folds.
[Declared protocol](MULTIBLOCK-KERNEL-2026-12-09-PROTOCOL.md)

| Readout | Original | Quadrant mean | Whole-image mean |
| --- | ---: | ---: | ---: |
| Linear regional RGB | 27.20 | 23.60 | 18.40 |
| RBF regional RGB | 24.80 | 21.80 | 20.40 |
| RBF RGB plus prediction-only residual | 26.60 | 22.80 | 20.47 |
| RBF RGB plus position-margin residual | 26.80 | 22.53 | 20.27 |
| RBF RGB plus random residual | 26.33 | 22.73 | 19.53 |

Both trained arms also edge out matching random residuals on
whole-image mean inputs, where mean RGB supplies all the information.
The whole-image mean results show that a trained advantage over random
can come from color alone. The residuals can retain color that the
projection misses, and the sum kernel changes classifier capacity.
These scores use encoder-fitting images. Validation and test rows
remain reserved.

## Reproduce the scores

Use the verified cache from the
[December 6 readout run](MULTIBLOCK-READOUT-2026-12-06.md). Run the
following command from the repository root:

```sh
PYTHONPATH=src .venv/bin/python -m experiments.run_multiblock_kernel_20261209
```

The command verifies the frozen features, labels, folds, and earlier
linear RGB correct counts. It refits the projection and class heads
from the cache and writes `runs/multiblock-kernel-20261209/audit.json`.
Run it again to compare the result with the saved report. Replay also
succeeded with dataset and checkpoint file access blocked and encoder
inference disabled.
