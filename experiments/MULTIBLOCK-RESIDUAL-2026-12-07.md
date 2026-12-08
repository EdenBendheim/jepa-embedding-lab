# Regional RGB residual readout

On original CIFAR-10 images, adding the prediction-only encoder's
residuals to quadratic RGB scored 24.73%. The position-margin encoder
scored 24.87% and the matching random encoders scored 22.20%. Quadratic
RGB alone reached 26.20%, and linear regional RGB reached 27.20%.

All three prediction-only seeds and all three position-margin seeds
beat their matched random controls on the original view. An advantage
over random also appeared when each quadrant retained only its mean
color. The combined scores were within 0.20 percentage points of each
other when each image retained only its mean RGB. Color alone was sufficient
for the advantage observed on the quadrant-mean view.

## Accuracy on the fitting folds

Each cell below is a percentage. Encoder results average three seeds
on the same 500 images. The RGB controls use the same folds once per
view. See the [declared projection and scoring protocol](MULTIBLOCK-RESIDUAL-2026-12-07-PROTOCOL.md).

| Readout | Original | Quadrant mean | Whole-image mean |
| --- | ---: | ---: | ---: |
| Linear regional RGB | 27.20 | 23.60 | 18.40 |
| Quadratic regional RGB | 26.20 | 22.80 | 21.40 |
| Prediction-only residual | 14.67 | 15.20 | 11.93 |
| Position-margin residual | 14.93 | 15.47 | 11.93 |
| Random residual | 13.87 | 14.40 | 13.73 |
| Quadratic RGB plus prediction-only residual | 24.73 | 21.20 | 18.73 |
| Quadratic RGB plus position-margin residual | 24.87 | 21.20 | 18.53 |
| Quadratic RGB plus random residual | 22.20 | 19.80 | 18.67 |

On original inputs, the combined position-margin head gets two more
predictions correct across the three repeated evaluations than the
prediction-only head. The combined scores are equal on quadrant means.
Adding residuals lowers average accuracy versus quadratic RGB alone
for every arm on every view.

The projection removes the part of each embedding predicted by the
specified quadratic RGB ridge model. Its residuals can retain other
color relationships. The extra features also change the class head's
dimensions and regularization. The encoders trained on these images,
and all three seeds use the same scoring rows. Independent
representation quality still needs a held-out evaluation.

## Reproduce the scores

Use the verified local cache from the
[December 6 run](MULTIBLOCK-READOUT-2026-12-06.md). From the repo root, run:

```sh
PYTHONPATH=src .venv/bin/python -m experiments.run_multiblock_residual_20261207
```

The command fits the projection and class heads from the feature cache.
It verifies the earlier RGB counts and writes the aggregate to
`runs/multiblock-residual-20261207/audit.json`. A second invocation
checks that the result matches the existing report. Both invocations
use the pinned tensors without reading dataset files, loading
checkpoints, or running encoder inference. The verified tensor values,
labels, and fold assignment matter. The serialization of the cache
file may differ.
