"""Fit the compact JEPA on independent generated stripe pairs."""

import torch

from experiments.paired_layout_data import HIDDEN, VISIBLE, stripe_pairs
from experiments.run_synthetic_context_controls_20261222 import CONFIG
from jepa_lab.model import JEPA


STEPS = 96
PAIRS_PER_BATCH = 4
TRAIN_SEED_OFFSET = 50_000
LEARNING_RATE = 0.001
EMA_MOMENTUM = 0.99
GRADIENT_NORM = 1.0


def train_paired_layout(seed, *, steps=STEPS):
    """Train from reproducible initialization and return the trained CPU model."""
    if type(seed) is not int or not 0 <= seed <= 2**63 - 1 - TRAIN_SEED_OFFSET:
        raise ValueError('Use a nonnegative model seed with room for the data seed offset')
    if type(steps) is not int or not 1 <= steps <= STEPS:
        raise ValueError(f'Use 1–{STEPS} training steps')

    data = torch.Generator().manual_seed(seed + TRAIN_SEED_OFFSET)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = JEPA(CONFIG).train()
        parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
        optimizer = torch.optim.AdamW(parameters, lr=LEARNING_RATE)
        for _ in range(steps):
            images = stripe_pairs(PAIRS_PER_BATCH, data).flatten(0, 1)
            optimizer.zero_grad(set_to_none=True)
            loss = model.loss(images, VISIBLE, HIDDEN)
            if not torch.isfinite(loss):
                raise RuntimeError('Synthetic layout training produced non-finite loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, GRADIENT_NORM, error_if_nonfinite=True)
            optimizer.step()
            model.update_target(EMA_MOMENTUM)
    return model.eval()
