"""Per-image errors with fixed target coordinates and different donor sets."""

import torch
from torch.nn.functional import smooth_l1_loss


DONOR_GROUPS = ('near', 'random', 'far')
ERROR_COLUMNS = ('own', *DONOR_GROUPS)


@torch.inference_mode()
def donor_errors(predictions, targets, donors):
    """Return one Smooth L1 error per row and donor group, including own image."""
    if (predictions.shape != targets.shape or predictions.ndim != 4
            or not 2 <= len(predictions) <= 1000 or not torch.isfinite(predictions).all()
            or not torch.isfinite(targets).all()):
        raise ValueError('Use aligned finite [images, blocks, slots, width] tensors')
    if set(donors) != set(DONOR_GROUPS):
        raise ValueError('Specify near, random and far donor offsets')
    rows = len(predictions)
    self_rows = torch.arange(rows).unsqueeze(1)
    for group in donors.values():
        if (group.ndim != 2 or len(group) != rows or not 1 <= group.shape[1] <= 16
                or group.dtype != torch.long or (group < 0).any() or (group >= rows).any()
                or (group == self_rows).any()
                or (group.sort(dim=1).values.diff(dim=1) == 0).any()):
            raise ValueError('Donor offsets must be in range, distinct, and exclude the anchor')
    if len({group.shape[1] for group in donors.values()}) != 1:
        raise ValueError('Donor groups must have equal sizes')

    predictions, targets = predictions.double(), targets.double()
    own = smooth_l1_loss(predictions, targets, reduction='none').mean(dim=(1, 2, 3))
    columns = [own]
    for name in DONOR_GROUPS:
        pieces = []
        for start in range(0, rows, 32):
            selected = targets[donors[name][start:start+32]]
            anchor = predictions[start:start+32, None].expand_as(selected)
            pieces.append(smooth_l1_loss(anchor, selected, reduction='none').mean(dim=(1, 2, 3, 4)))
        columns.append(torch.cat(pieces))
    return torch.stack(columns, dim=1)


def summarize_errors(errors):
    """Summarize paired rows after averaging each row over the shared masks."""
    gaps = errors[:, 1:] - errors[:, :1]
    return {
        'mean_error': dict(zip(ERROR_COLUMNS, errors.mean(dim=0).tolist(), strict=True)),
        'mean_gap': dict(zip(DONOR_GROUPS, gaps.mean(dim=0).tolist(), strict=True)),
        'fraction_positive': dict(zip(DONOR_GROUPS, (gaps > 0).double().mean(dim=0).tolist(), strict=True)),
    }
