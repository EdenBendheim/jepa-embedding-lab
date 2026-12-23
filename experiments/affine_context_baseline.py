"""Reconstruct generated spatial patterns with a visible-only affine fit."""

import torch

from jepa_lab.model import index_tensor


@torch.inference_mode()
def reconstruct_affine(patches, context, config):
    """Fit the row/column trend to mean intensities of visible patches."""
    if (not isinstance(patches, torch.Tensor) or patches.device.type != 'cpu'
            or not patches.is_floating_point() or patches.ndim != 3 or len(patches) < 1
            or patches.shape[1:] != (config.rows * config.cols, config.patch_dim)):
        raise ValueError('Use CPU floating patches matching the grid and patch dimensions')
    rows = torch.linspace(-1, 1, config.rows, dtype=torch.float64).repeat_interleave(config.cols)
    columns = torch.linspace(-1, 1, config.cols, dtype=torch.float64).repeat(config.rows)
    design = torch.stack((torch.ones_like(rows), rows, columns), dim=1)
    indices = index_tensor(context, batch=len(patches), total=len(design), device=patches.device)
    observed = patches[torch.arange(len(patches))[:, None], indices].double().mean(2)
    if not torch.isfinite(observed).all():
        raise ValueError('Use finite visible intensities')
    coefficients = torch.linalg.pinv(design[indices]) @ observed.unsqueeze(-1)
    reconstructed = design @ coefficients
    return reconstructed.expand_as(patches).to(patches.dtype)
