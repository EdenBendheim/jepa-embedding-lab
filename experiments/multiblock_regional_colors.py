"""Whole-image and ordered quadrant descriptors for matched donor selection."""

import torch

from jepa_lab.analysis.color_statistics import quadrant_rgb_statistics, rgb_statistics


MATCHES = ('global_mean', 'quadrant_mean', 'quadrant_moments')


def color_descriptors(images):
    """Keep the TL, TR, BL, BR order and explicit mean/std channel order."""
    quadrants = quadrant_rgb_statistics(images).reshape(len(images), 4, 6)
    return dict(global_mean=rgb_statistics(images)[:, :3],
                quadrant_mean=quadrants[:, :, :3].reshape(len(images), 12),
                quadrant_moments=quadrants.flatten(1))


@torch.inference_mode()
def rgb_rms_distances(values, offsets):
    """Return per-channel RMS distances for the given anchor/donor offsets."""
    rgb = values.double()
    return (rgb[:, None] - rgb[offsets]).square().mean(dim=-1).sqrt()
