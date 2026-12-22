# Encoder corrections to a frozen low-level classifier

The low-level classifier scored **31.40%** on the original fitting
folds. An encoder correction fitted to its score residuals reached
**30.67–30.73%** with the stronger penalty. The matching random
correction reached **30.87%**. All comparisons used the same 500
CIFAR-10 fitting images and five classifier folds.

## Separate the two classifier effects

First, replay the December 16 joint classifiers and set their encoder
coefficients to zero for scoring. Keep the joint head's normalization,
low-level coefficients, and intercept. The trained additions score
29.60% and 29.67% as saved. Masking their encoder coefficients gives
26.27% and 26.13%. This intervention shows that the joint head uses
the encoder block and that its low-level component scores lower than
the low-level classifier fitted on its own.

Second, keep that 31.40% low-level classifier fixed. On each fitting
fold, fit a separate encoder-only ridge head to the residual between
its scores and the one-hot labels. Apply the correction alongside the
frozen baseline to the corresponding held fold.
[Declared comparison](MULTIBLOCK-SCORE-CORRECTION-2026-12-21-PROTOCOL.md)

| Encoder correction | Penalty 0.1 | Penalty 6.4 |
| --- | ---: | ---: |
| Prediction-only | 30.27% | 30.73% |
| Position-margin | 30.13% | 30.67% |
| Matched random | 30.07% | 30.87% |

The trained corrections score 30.67–30.73% across the three shuffled
views with the stronger penalty. The matched random corrections score
30.87–31.00% there. Each result averages three seeds on the same
images. The low-level input and predictions stay identical across
views. These comparisons leave open independent validation and the
performance of other correction methods.

## Reproduce from the local caches

Keep the December 15 encoder cache, the December 16 feature and
classifier bundle, and its earlier inputs. Use Python 3.12.14 and
PyTorch 2.8.0 for the recorded results.

```sh
PYTHONPATH=src .venv/bin/python -m experiments.run_multiblock_head_ablation_20261221
PYTHONPATH=src .venv/bin/python -m experiments.run_multiblock_score_correction_20261221
PYTHONPATH=src .venv/bin/python -m experiments.run_multiblock_score_correction_20261221 --verify
```

The ablation replays 45 saved joint heads. The correction refits 90
heads and verifies the resulting fold state fingerprints, comparisons,
and source recipe. The recorded verification ran with unavailable
dataset and encoder checkpoint paths. The report is local under
`runs/multiblock-score-correction-20261221/`. The official test split
remains reserved.
