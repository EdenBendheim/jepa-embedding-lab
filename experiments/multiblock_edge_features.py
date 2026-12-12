"""Summarize grayscale neighbor differences within each RGB image quadrant."""

import math

import torch

from jepa_lab.analysis.color_statistics import _validate_rgb


@torch.inference_mode()
def quadrant_edge_statistics(images):
    """Return mean absolute and root mean squared differences for three directions."""
    _validate_rgb(images)
    rgb = images.double() / 255
    gray = .299 * rgb[:, 0] + .587 * rgb[:, 1] + .114 * rgb[:, 2]
    regions = gray.reshape(len(images), 2, 16, 2, 16).transpose(2, 3).reshape(-1, 4, 16, 16)
    horizontal = (regions[..., 1:] - regions[..., :-1]).flatten(2)
    vertical = (regions[..., 1:, :] - regions[..., :-1, :]).flatten(2)
    diagonal = torch.cat((
        (regions[..., 1:, 1:] - regions[..., :-1, :-1]).flatten(2),
        (regions[..., 1:, :-1] - regions[..., :-1, 1:]).flatten(2),
    ), dim=2) / math.sqrt(2)
    moments = [statistic for edges in (horizontal, vertical, diagonal)
               for statistic in (edges.abs().mean(2), edges.square().mean(2).sqrt())]
    return torch.stack(moments, dim=2).flatten(1).float()
