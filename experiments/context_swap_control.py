"""Intervene on visible patch content while keeping image masks fixed."""

import torch
from torch.nn.functional import smooth_l1_loss

from jepa_lab.model import index_tensor


def swap_visible_context(patches, context, *, shift):
    """Take each row's visible patches from another image at the same positions."""
    if not isinstance(patches, torch.Tensor) or patches.ndim != 3 or len(patches) < 2:
        raise ValueError('Use at least two images shaped [images, patches, values]')
    if type(shift) is not int or not 1 <= shift < len(patches):
        raise ValueError('The donor rotation must change every image')
    visible = index_tensor(context, batch=len(patches), total=patches.shape[1], device=patches.device)
    rows = torch.arange(len(patches), device=patches.device)[:, None]
    donors = (rows + shift) % len(patches)
    swapped = patches.clone()
    swapped[rows, visible] = patches[donors, visible]
    return swapped


def loss_by_image(prediction, target):
    """Reduce Smooth L1 over target patches and channels, keeping paired images."""
    if prediction.shape != target.shape or prediction.ndim != 3 or min(prediction.shape) < 1:
        raise ValueError('Use aligned predictions and targets shaped [images, patches, channels]')
    loss = smooth_l1_loss(prediction, target, reduction='none').double().mean(dim=(1, 2))
    if not torch.isfinite(loss).all():
        raise ValueError('Prediction comparison produced a non-finite loss')
    return loss


def paired_loss_summary(baseline, candidate):
    """Compare one aligned loss per image, with lower loss counted as a win."""
    if baseline.ndim != 1 or baseline.shape != candidate.shape or len(baseline) == 0:
        raise ValueError('Use one paired loss per image')
    gain = baseline - candidate
    if not torch.isfinite(gain).all():
        raise ValueError('Use finite paired losses')
    return dict(rows=len(gain), baseline_mean=float(baseline.mean()), candidate_mean=float(candidate.mean()),
                mean_reduction=float(gain.mean()), wins=int((gain > 0).sum()),
                losses=int((gain < 0).sum()), ties=int((gain == 0).sum()))
