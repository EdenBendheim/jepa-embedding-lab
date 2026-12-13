# Reserved validation of color and edge readouts

RGB plus edges scored 42.50%, compared with 36.50% for regional RGB
and 34.50% for edges alone. In the paired primary comparison,
RGB plus edges corrected 30 of RGB's errors and missed 18 examples
that RGB got right. That is 12 more correct predictions across
200 images, a gain of 6.00 percentage points.

## Accuracy on the reserved rows

All 21 ridge classifiers fit on the same 500 original fitting rows
at alpha 0.1. They were locked before the validation reservation.
The 200 scoring rows contain 20 examples from each class. Encoder
entries average three seeds evaluated on the same rows.
[Declared protocol](MULTIBLOCK-EDGE-CONFIRMATION-2026-12-12-PROTOCOL.md)

| Readout | Accuracy |
| --- | ---: |
| Regional RGB | 36.50% |
| Regional edges | 34.50% |
| RGB plus edges | 42.50% |
| Prediction-only encoder | 31.67% |
| Position-margin encoder | 31.33% |
| Matching random encoder | 33.00% |
| RGB plus edges and prediction-only encoder | 40.83% |
| RGB plus edges and position-margin encoder | 41.17% |
| RGB plus edges and random encoder | 41.17% |

Every trained addition fell below RGB plus edges at its own seed.
Each trained addition also beat the random addition at only one of
the three matched seeds. These are secondary comparisons. The three
seed scores share a single validation sample.

## Reproduce the run

Use the [December 11 feature cache](MULTIBLOCK-EDGES-2026-12-11.md),
its December 6 reference, the original checkpoints, and the pinned
November 18 exposure bundle for the first two commands. Run from
the repository root:

```sh
PYTHONPATH=src .venv/bin/python -m experiments.prepare_multiblock_edge_confirmation_20261212
PYTHONPATH=src .venv/bin/python -m experiments.evaluate_multiblock_edge_confirmation_20261212
PYTHONPATH=src .venv/bin/python -m experiments.replay_multiblock_edge_confirmation_20261212
```

Preparation checks local batch metadata and checksums, fits or
verifies the heads, and registers the exact reservation. The guarded
scoring run indexed exactly those 200 rows in order. It used frozen
encoders and the locked heads. The official test batch was checked
as part of manifest verification. It supplied no decoded or scored
examples.

Replay verified the 21 heads, cached validation features, reservation
receipt, and original paired counts without opening dataset files
or model checkpoints. It ran without fitting or encoder inference.
Retain the local files in `runs/multiblock-edge-confirmation-20261212`
and both fitting caches. Use the same PyTorch version and CPU thread
count as the original run.

The updated local exposure bundle records 3,746 selected validation
rows and leaves 1,254 available relative to the declared history.
Keep the preceding source files for verification. The result covers
one balanced sample. Keep these scores frozen and the official test
split reserved.
