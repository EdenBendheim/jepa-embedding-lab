# Regional edge baseline for frozen CIFAR-10 readouts

RGB plus edge statistics reached 32.40% on the original fitting
images. RGB alone reached 27.20%, and edges alone reached 29.20%.
Adding either trained encoder's features to RGB plus edges averaged
32.13% across three seeds. Adding matched random features averaged
31.00%. The two trained combinations beat matched random at each
seed, while the simpler RGB-plus-edges head scored highest on average.

## Accuracy on the fitting folds

The same 500 images and five classifier folds are used throughout.
The original head scores both the original and shuffled views.
A separately fitted head scores the same shuffled rows in the last
column. Encoder results average three seeds.
[Declared protocol](MULTIBLOCK-EDGES-2026-12-11-PROTOCOL.md)

| Features | Original | Shuffled, original head | Shuffled, refitted head |
| --- | ---: | ---: | ---: |
| Regional RGB | 27.20% | 27.20% | 27.20% |
| Regional edges | 29.20% | 21.60% | 25.20% |
| RGB plus edges | 32.40% | 25.60% | 30.00% |
| Prediction only | 25.40% | 25.13% | 25.47% |
| Position margin | 25.60% | 25.53% | 25.60% |
| Matching random encoder | 25.20% | 25.33% | 25.47% |
| RGB plus edges and prediction only | 32.13% | 26.20% | 29.33% |
| RGB plus edges and position margin | 32.13% | 26.20% | 29.00% |
| RGB plus edges and random encoder | 31.00% | 26.33% | 28.00% |

Moving intact 4×4 patches inside each quadrant preserves its RGB
statistics and patch interiors. The shuffle changes adjacency and
can create artificial edges. The original RGB head gives identical
predictions on both views. RGB plus edges loses 6.80 points under the
original head and recovers 4.40 after refitting. Similar frozen
embedding accuracies across views leave open whether individual
predictions stayed the same.

The classifier folds exclude their scoring rows. The images come
from the encoder-fitting panel. Adding edge statistics improved
the RGB ridge score on these folds. Unseen-image accuracy remains open.
The comparison changes input width when concatenating features.

## Build and replay the local report

Use the [verified December 6 feature cache](MULTIBLOCK-READOUT-2026-12-06.md)
and the same local dataset and November 25 checkpoints for the first
command. Run from the repository root:

```sh
PYTHONPATH=src .venv/bin/python -m experiments.run_multiblock_edges_20261211
PYTHONPATH=src .venv/bin/python -m experiments.replay_multiblock_edges_20261211
```

The first command reads the 500 fitting images, checks their RGB
statistics against the earlier cache, and encodes only their shuffled
views. It checks all ten original RGB and encoder correct counts against
the November 25 results.
The report and new artifacts are under `runs/multiblock-edges-20261211`.

The replay command uses the two feature caches and all 210 fitted
ridge heads. It recomputes paired counts from the saved heads and
requires the same head fingerprints and report. It passed with
dataset reads, checkpoint reads, encoder inference, and fitting
disabled. Replay requires the original PyTorch version. Both commands
set one CPU thread. Keep the local artifacts to replay the report.
