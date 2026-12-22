"""Compare initial and trained predictions against one frozen teacher."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch.nn.functional import smooth_l1_loss

from jepa_lab.masking import block_mask
from jepa_lab.model import JEPA, ModelConfig
from jepa_lab.train import synthetic_batch, train_smoke


def demonstrate_learning(seed=29, *, steps=12):
    if type(seed) is not int or not 0 <= seed < 2**63 - 2_000_008:
        raise ValueError('Use a seed that allows the separate evaluation seeds')
    if type(steps) is not int or not 1 <= steps <= 32:
        raise ValueError('Use 1–32 synthetic training steps')
    config = ModelConfig(rows=4, cols=4, embedding_dim=16, encoder_depth=1)
    data_seed, mask_seed = seed + 1_000_000, seed + 2_000_000
    patches = synthetic_batch(config, 8, torch.Generator().manual_seed(data_seed))
    masks = [block_mask(config.rows, config.cols, seed=mask_seed + row) for row in range(len(patches))]
    context = torch.tensor([mask.context for mask in masks])
    targets = torch.tensor([mask.target for mask in masks])
    with TemporaryDirectory() as working, torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = JEPA(config).eval()
        with torch.inference_mode():
            initial_prediction, frozen_teacher = model(patches, context, targets)
        checkpoint = Path(working) / 'trained.pt'
        train_smoke(steps=steps, config=config, seed=seed, checkpoint=checkpoint)
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)
        model.load_state_dict(state['model'])
        with torch.inference_mode():
            prediction, final_teacher = model(patches, context, targets)
            errors = dict(
                initial_vs_frozen_teacher=float(smooth_l1_loss(initial_prediction, frozen_teacher)),
                trained_vs_frozen_teacher=float(smooth_l1_loss(prediction, frozen_teacher)),
                trained_vs_final_teacher=float(smooth_l1_loss(prediction, final_teacher)),
                teacher_drift=float(smooth_l1_loss(final_teacher, frozen_teacher)),
            )
    return dict(seed=seed, training_steps=steps, evaluation_rows=len(patches), evaluation_data_seed=data_seed,
                evaluation_mask_seed=mask_seed, errors=errors,
                scope='Generated spatial patterns in a bounded CPU run')


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--seed', type=int, default=29)
    cli.add_argument('--steps', type=int, default=12)
    args = cli.parse_args()
    torch.set_num_threads(1)
    try:
        report = demonstrate_learning(args.seed, steps=args.steps)
    except (ValueError, OSError, RuntimeError) as error:
        cli.error(str(error))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
