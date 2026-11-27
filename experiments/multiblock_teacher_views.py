"""Content controls and reversible positional relabeling for the teacher audit."""

import torch

from jepa_lab.cifar10 import patchify_rgb


@torch.inference_mode()
def content_views(images):
    """Preserve full content, only per-image mean RGB, or no image variation."""
    if (not isinstance(images, torch.Tensor) or images.device.type != 'cpu'
            or images.dtype != torch.uint8 or images.ndim != 4
            or not 1 <= len(images) <= 32 or images.shape[1:] != (3, 32, 32)):
        raise ValueError('Use a batch of 1–32 CPU uint8 CIFAR-10 images')
    original = patchify_rgb(images)
    channels = original.reshape(len(images), 64, 3, 16)
    mean_rgb = channels.mean(dim=(1, 3), keepdim=True).expand_as(channels).reshape_as(original)
    return dict(original=original, mean_rgb=mean_rgb, neutral=torch.zeros_like(original))


def half_grid_relabel(patches):
    """Move each patch four columns on the 8×8 grid and return its new index.

    This involution preserves all values and handles the wrap explicitly.
    Gather at mapping[old_index] to follow each original patch identity.
    """
    if patches.ndim != 3 or patches.shape[1] != 64:
        raise ValueError('Expected patches on an 8×8 grid')
    index = torch.arange(64, device=patches.device)
    mapping = (index // 8) * 8 + (index + 4) % 8
    return patches[:, mapping], mapping
