"""Describe how color and edge strength vary among patches in each quadrant."""

import math

import torch

from jepa_lab.analysis.color_statistics import _validate_rgb


PATCH_COLOR = 'patch_color_distribution'
PATCH_TEXTURE = 'patch_texture_distribution'
WIDTHS = {PATCH_COLOR: 24, PATCH_TEXTURE: 12}


@torch.inference_mode()
def quadrant_patch_statistics(images):
    """Return regional distributions over intact 4 by 4 RGB patches."""
    _validate_rgb(images)
    grid = images.reshape(len(images), 3, 2, 4, 4, 2, 4, 4)
    patches = grid.permute(0, 2, 5, 3, 6, 1, 4, 7).reshape(len(images), 4, 16, 3, 4, 4)
    pixels = patches.double().div(255)
    within_rgb, means = torch.std_mean(pixels, dim=(-2, -1), correction=0)

    # Sort each patch statistic before reduction. This keeps the pooled
    # floating-point values identical when intact patches change order.
    between_rgb = means.sort(dim=2).values.std(dim=2, correction=0)
    typical_within_rgb = within_rgb.sort(dim=2).values.mean(dim=2)
    color = torch.cat((between_rgb, typical_within_rgb), dim=-1)

    gray = .299 * pixels[..., 0, :, :] + .587 * pixels[..., 1, :, :] + .114 * pixels[..., 2, :, :]
    horizontal = (gray[..., 1:] - gray[..., :-1]).abs().mean(dim=(-2, -1))
    vertical = (gray[..., 1:, :] - gray[..., :-1, :]).abs().mean(dim=(-2, -1))
    diagonal_main = (gray[..., 1:, 1:] - gray[..., :-1, :-1]).abs().mean(dim=(-2, -1))
    diagonal_other = (gray[..., 1:, :-1] - gray[..., :-1, 1:]).abs().mean(dim=(-2, -1))
    diagonal = (diagonal_main + diagonal_other) / (2 * math.sqrt(2))
    strengths = torch.stack((horizontal, vertical, diagonal), dim=-1)
    texture = strengths.sort(dim=2).values.std(dim=2, correction=0)

    return {PATCH_COLOR: color.flatten(1).float(), PATCH_TEXTURE: texture.flatten(1).float()}
