"""Capture milestones from one bounded synthetic checkpoint trajectory."""

from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from jepa_lab.train import train_smoke


def capture_trajectory(config, *, seed, milestones):
    """Resume each segment from the preceding milestone and return its CPU state."""
    if (not milestones or any(type(step) is not int or not 1 <= step <= 96 for step in milestones)
            or any(left >= right for left, right in zip(milestones, milestones[1:]))):
        raise ValueError('Use strictly increasing milestones between 1 and 96')
    if type(seed) is not int or not 0 <= seed <= 2**63 - 512:
        raise ValueError('Use a nonnegative seed at most 2**63 - 512')

    states = []
    with TemporaryDirectory() as directory, torch.random.fork_rng(devices=[]):
        previous, resume = 0, None
        for step in milestones:
            path = Path(directory) / f'step-{step}.pt'
            train_smoke(config=config, seed=seed, steps=step - previous, checkpoint=path, resume=resume)
            states.append(torch.load(path, weights_only=True, map_location='cpu'))
            previous, resume = step, path
    return states
