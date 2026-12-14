"""Separate directional edge moments inside patches and across patch boundaries."""

import math

import torch

from jepa_lab.analysis.color_statistics import _validate_rgb


@torch.inference_mode()
def quadrant_patch_edges(images):
    """Return 24 within-patch and 24 boundary-crossing edge statistics."""
    _validate_rgb(images)
    rgb = images.double() / 255
    gray = .299 * rgb[:, 0] + .587 * rgb[:, 1] + .114 * rgb[:, 2]
    quadrants = gray.reshape(len(images), 2, 16, 2, 16).transpose(2, 3).reshape(-1, 4, 16, 16)
    across_patch = torch.arange(15) % 4 == 3
    horizontal = quadrants[..., 1:] - quadrants[..., :-1]
    vertical = quadrants[..., 1:, :] - quadrants[..., :-1, :]
    diagonals = torch.stack((
        quadrants[..., 1:, 1:] - quadrants[..., :-1, :-1],
        quadrants[..., 1:, :-1] - quadrants[..., :-1, 1:],
    ), dim=2) / math.sqrt(2)
    crosses = (
        across_patch[None, :].expand(16, 15),
        across_patch[:, None].expand(15, 16),
        (across_patch[:, None] | across_patch[None, :]).expand(2, 15, 15),
    )

    def moments(boundary):
        parts = []
        for edges, mask in zip((horizontal, vertical, diagonals), crosses, strict=True):
            values = edges[..., mask if boundary else ~mask]
            parts.extend((values.abs().mean(2), values.square().mean(2).sqrt()))
        return torch.stack(parts, dim=2).flatten(1).float()

    return moments(False), moments(True)
