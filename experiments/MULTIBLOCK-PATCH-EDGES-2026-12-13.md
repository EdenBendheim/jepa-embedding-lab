# Patch interior and boundary edge comparison

RGB plus within-patch edges scored 30.00% on the original fitting
folds. Its predictions stayed identical across all three shuffles,
a gain of 2.80 percentage points over RGB alone. RGB plus
boundary-crossing edges scored 31.00% on the original images.
Keeping that classifier fixed dropped its accuracy to 12.40–13.80%
when the same patches were rearranged.

## Accuracy on the fitting folds

The table uses the same 500 images and five folds in each column.
The last two columns give the minimum and maximum across three
shuffles of those images. In the middle column, the original head
scores the shuffled features. In the last column, each head fits
on its own shuffled view. [Declared protocol](MULTIBLOCK-PATCH-EDGES-2026-12-13-PROTOCOL.md)

| Features | Original | Shuffled, original head | Shuffled, refitted head |
| --- | ---: | ---: | ---: |
| Regional RGB | 27.20% | 27.20% | 27.20% |
| RGB plus pooled edges | 32.40% | 25.60–27.60% | 30.00–30.80% |
| RGB plus within-patch edges | 30.00% | 30.00% | 30.00% |
| RGB plus boundary-crossing edges | 31.00% | 12.40–13.80% | 25.80–26.80% |
| RGB plus both edge groups | 30.00% | 15.20–16.40% | 27.20–31.20% |

Within-patch edges recover 59 RGB errors and regress on 45 original
images. Adding boundary-crossing edges to that readout changes which
examples are correct, with 35 recoveries and 35 regressions.
The pooled edge readout leads the original comparisons. Pooling
combines different adjacency groups in the same columns. Keeping the
groups separate adds columns and changes classifier capacity.

The shuffle preserves the pixels and edges inside each patch. It
moves neighbors across patch boundaries and can introduce artificial
edges. The RGB-plus-boundary refits recover much of the transfer loss.
These results measure the declared ridge classifiers on fitting
images. The three permutations measure sensitivity to shuffling on
the same rows. The December 12 validation result stays frozen.

## Reproduce the results

Use the [December 11 feature cache and audit](MULTIBLOCK-EDGES-2026-12-11.md)
and the December 6 reference cache. From the repository root, run both commands:

```sh
PYTHONPATH=src .venv/bin/python -m experiments.run_multiblock_patch_edges_20261213
PYTHONPATH=src .venv/bin/python -m experiments.replay_multiblock_patch_edges_20261213
```

The first command checks the CIFAR batch manifest, indexes 500 fitting
images in order, and extracts the edge controls without encoder calls.
The prior RGB and RGB-plus-pooled-edge results reproduce at seed 3002.
The replay uses the original caches, audit, and 100 fitted heads
under `runs/multiblock-patch-edges-20261213`. It verifies the saved
head states and paired counts without indexing images, loading
checkpoints, or refitting. Use the original PyTorch version and
one CPU thread, as set by the commands. Keep all artifacts local.
