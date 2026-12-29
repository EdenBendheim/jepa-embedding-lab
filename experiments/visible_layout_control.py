"""Move visible patch values between coordinates in the same image."""

import torch

from jepa_lab.model import gather, index_tensor


def rotate_visible_layout(patches, context, *, shift):
    """Keep every visible patch vector and change only its assigned coordinate."""
    if not isinstance(patches, torch.Tensor) or patches.ndim != 3 or min(patches.shape) < 1:
        raise ValueError('Use nonempty patches shaped [images, positions, values]')
    visible = index_tensor(context, batch=len(patches), total=patches.shape[1], device=patches.device)
    if type(shift) is not int or not 1 <= shift < visible.shape[1]:
        raise ValueError('The rotation must move every visible patch')
    rotated = patches.clone()
    rows = torch.arange(len(patches), device=patches.device)[:, None]
    rotated[rows, visible] = gather(patches, visible).roll(shift, dims=1)
    return rotated
