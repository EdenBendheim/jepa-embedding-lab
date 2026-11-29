"""Deterministic color-near, random, and color-far donors on one fitting panel."""

import random

import torch


@torch.inference_mode()
def select_donors(mean_rgb, *, count, seed):
    """Return panel row offsets and Euclidean distances in mean RGB in [0, 1]."""
    if (not isinstance(mean_rgb, torch.Tensor) or mean_rgb.ndim != 2
            or mean_rgb.shape[1] != 3 or not 2 <= len(mean_rgb) <= 1000
            or mean_rgb.device.type != 'cpu' or not mean_rgb.is_floating_point()
            or not torch.isfinite(mean_rgb).all() or (mean_rgb < 0).any() or (mean_rgb > 1).any()):
        raise ValueError('Use 2–1000 finite mean RGB triples in [0, 1]')
    rows = len(mean_rgb)
    if type(count) is not int or not 1 <= count <= min(16, (rows-1)//2) or type(seed) is not int:
        raise ValueError('Use an integer seed and enough rows for disjoint near and far donors')

    rgb = mean_rgb.double()
    distances = (rgb[:, None, :] - rgb[None, :, :]).square().sum(dim=-1).sqrt()
    ordering = distances.masked_fill(torch.eye(rows, dtype=torch.bool), float('inf')).argsort(dim=1, stable=True)
    rng = random.Random(seed)
    sampled = [[offset + (offset >= row) for offset in rng.sample(range(rows-1), count)]
               for row in range(rows)]
    groups = dict(near=ordering[:, :count], random=torch.tensor(sampled),
                  far=ordering[:, rows-1-count:rows-1])
    return groups, {name: distances.gather(1, indices) for name, indices in groups.items()}
