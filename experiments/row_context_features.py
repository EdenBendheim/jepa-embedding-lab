"""Read global and row-specific intensity from the visible half of a 4×4 grid."""

import torch

from jepa_lab.model import index_tensor


def row_context_features(images, context, target):
    """Return visible brightness and the centered visible mean at each target row."""
    if (images.ndim != 3 or images.shape[1:] != (16, 4) or len(images) < 1
            or not images.is_floating_point()):
        raise ValueError('Use floating synthetic images shaped [images, 16, 4]')
    options = dict(batch=1, total=16, device=images.device)
    visible = index_tensor(context, **options)[0]
    hidden = index_tensor(target, **options)[0]
    if torch.isin(hidden, visible).any():
        raise ValueError('Visible and target positions must be disjoint')

    row_members = (hidden[:, None] // 4 == visible[None, :] // 4)
    counts = row_members.sum(dim=1)
    if (counts == 0).any():
        raise ValueError('Every target row needs visible context')
    values = images[:, visible, :].double()
    if not torch.isfinite(values).all():
        raise ValueError('Visible patch values must be finite')
    brightness = values.flatten(1).sort(dim=1).values.mean(dim=1)
    row_means = values.mean(dim=2) @ (row_members / counts[:, None]).double().T
    return brightness, row_means - brightness[:, None]
