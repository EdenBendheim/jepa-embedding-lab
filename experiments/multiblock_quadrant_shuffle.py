"""Shuffle intact 4×4 patches only within their original 16×16 quadrant."""

import hashlib

import torch

from jepa_lab.analysis.color_statistics import _validate_rgb
from jepa_lab.analysis.spatial_control import _validate_indices


def shuffle_within_quadrants(images, indices, *, seed):
    _validate_rgb(images)
    _validate_indices(indices, len(images))
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError('Use a nonnegative 63-bit shuffle seed')
    rows = len(images)
    grid = images.reshape(rows, 3, 2, 4, 4, 2, 4, 4)
    tiles = grid.permute(0, 2, 5, 3, 6, 1, 4, 7).reshape(rows, 4, 16, 3, 4, 4)
    orders = []
    for index in indices:
        key = hashlib.sha256(f'cifar10-quadrant-order-v1:{seed}:{index}'.encode()).digest()
        generator = torch.Generator().manual_seed(int.from_bytes(key[:8], 'big') % (2**63))
        orders.append(torch.stack([torch.randperm(16, generator=generator) for _ in range(4)]))
    moved = tiles[torch.arange(rows)[:, None, None], torch.arange(4)[None, :, None], torch.stack(orders)]
    grid = moved.reshape(rows, 2, 2, 4, 4, 3, 4, 4)
    return grid.permute(0, 5, 1, 3, 6, 2, 4, 7).reshape(rows, 3, 32, 32)
