# Frozen encoder readouts after a patch shuffle

On the original fitting folds, adding either trained encoder to regional
RGB and within-patch edges raised mean accuracy from 30.00% to about 31.2%.
Regional RGB plus pooled edges reached 32.40%. After moving the patches
within their quadrants, the trained additions kept roughly the same
accuracy with the original head, while accuracy from pooled edges fell.

## Accuracy on the fitting folds

Each encoder row averages three matched training or initialization seeds.
The shuffled columns give the range across three patch permutations of
the same 500 images. Each head scores the same five held folds. Original
heads learn their scaling and coefficients on original views. Shuffled
refits learn both from the corresponding shuffled fitting rows.
[Declared protocol](MULTIBLOCK-PATCH-TRANSFER-2026-12-15-PROTOCOL.md)

| Readout | Original | Shuffled, original head | Shuffled, refitted head |
| --- | ---: | ---: | ---: |
| RGB plus within-patch edges | 30.00% | 30.00% | 30.00% |
| RGB plus pooled edges | 32.40% | 25.60–27.60% | 30.00–30.80% |
| Within-patch baseline plus prediction-only encoder | 31.20% | 30.93–31.13% | 31.07–31.27% |
| Within-patch baseline plus position-margin encoder | 31.27% | 31.13–31.40% | 31.07–31.40% |
| Within-patch baseline plus matched random encoder | 30.33% | 30.00–30.20% | 29.93–30.27% |

On original views, the prediction-only additions beat the matched random
additions by 13 and four net correct predictions for seeds 29 and 31,
then lose four on seed 37. The margin additions gain 12 and three before
losing one. Each comparison scores the same 500 examples. These gains
vary by initialization, and the average difference between the two
training objectives is less than one tenth of a percentage point.

The shuffled views retain the pixels inside each patch and the quadrant
each patch belongs to. Stability under this perturbation leaves open
which fine-grained cues the trained embeddings use. The shuffled pooled
edge head also faces edges created by the permutation. These results
describe fitting-image folds, and independent validation of the new
readout remains open.

## Reproduce the comparison

Retain the verified November 25 checkpoints and the December 11 and 13
cache bundles. Use Python 3.12.14 and PyTorch 2.8.0 for the recorded
run. The commands set one CPU thread.

```sh
PYTHONPATH=src .venv/bin/python -m experiments.multiblock_patch_transfer_panel
PYTHONPATH=src .venv/bin/python -m experiments.run_multiblock_patch_transfer_20261215
PYTHONPATH=src .venv/bin/python -m experiments.run_multiblock_patch_transfer_20261215 --replay
```

The first command reuses the original and first shuffled encoder
features from December 11 and extracts encoder features for the two
remaining shuffles. It checks their pooled-edge features against the
December 13 cache. The scoring command reuses 40 verified control heads
and fits 180 augmentation heads under
`runs/multiblock-patch-transfer-20261215`. The replay checks all 220
saved heads and the resulting paired counts. A guarded local run
verified replay with dataset access, checkpoint loading, encoder
inference and ridge fitting disabled. Keep the feature tensors, heads
and full local audit in `runs/`.
