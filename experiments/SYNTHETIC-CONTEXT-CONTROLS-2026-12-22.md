# Does training make the predictor use visible context?

After 12 steps, mean Smooth L1 against the same frozen teacher fell
from **0.5265 to 0.3495** on generated images. Swapping only the visible
patches raised trained loss by **0.0311**. The position-only baseline
reached **0.3177** and the affine reconstruction reached **0.0014**.

## Same teacher, different context

Each row averages the same 32 generated scoring images over three
training seeds. For a swap, the model sees another image's content at
the anchor's visible coordinates. The target coordinates, reference
teacher embeddings, and model weights stay fixed. Swapped scores
average three predefined donor rotations per image.
[Declared protocol](SYNTHETIC-CONTEXT-CONTROLS-2026-12-22-PROTOCOL.md)

| Prediction | Mean Smooth L1 |
| --- | ---: |
| Initial predictor with matching context | 0.5265 |
| Initial predictor with swapped context | 0.5282 |
| Trained predictor with matching context | 0.3495 |
| Trained predictor with swapped context | 0.3806 |
| Position-only vectors fitted on 64 calibration images | 0.3177 |
| Visible-only affine reconstruction encoded by the teacher | 0.0014 |

The correct context beat swapped context for 25, 27, and 21 of the 32
images at seeds 29, 31, and 37 after training. The mean loss improved
in each seed. The position-only baseline also beat each trained seed
on mean loss. It gets the target coordinates and uses separate
calibration images. The affine baseline was stronger still. It uses
the synthetic generator's spatial structure and the teacher weights,
so its score describes how well that special-purpose approach solves
this toy task.

The experiment shows that context matters to the trained predictor
under this intervention. The comparisons use one shared synthetic
panel, one training budget, and three model seeds. Stronger context
dependence and real-image representation quality remain separate
questions.

## Reproduce the comparison

From the repository root with the training extra installed, run:

```sh
PYTHONPATH=src .venv/bin/python -m experiments.run_synthetic_context_controls_20261222
PYTHONPATH=src .venv/bin/python -m experiments.run_synthetic_context_controls_20261222 --verify
```

The verification reruns the comparison and requires identical results,
including paired counts and source fingerprints. The local report lives
at `runs/synthetic-context-controls-20261222/report.json`. Each run
trains three temporary checkpoints on CPU. The recorded runtime used
Python 3.12.14 and PyTorch 2.8.0 with one thread.
