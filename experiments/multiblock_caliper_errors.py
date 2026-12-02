"""Score fixed-coordinate target swaps for each donor pair."""

import torch
from torch.nn.functional import smooth_l1_loss

from experiments.multiblock_caliper_matching import REGIONAL_GROUPS


@torch.inference_mode()
def paired_errors(predictions, targets, anchors, donors):
    """Return own, near-pair, and far-pair errors on supported rows."""
    rows = len(predictions)
    if (predictions.shape != targets.shape or predictions.ndim != 4
            or not 3 <= rows <= 1000 or not all(predictions.shape[1:])
            or not torch.isfinite(predictions).all() or not torch.isfinite(targets).all()):
        raise ValueError('Use aligned finite [images, blocks, slots, width] tensors')
    if (anchors.dtype != torch.long or anchors.ndim != 1 or not len(anchors)
            or (anchors < 0).any() or (anchors >= rows).any() or (anchors.diff() <= 0).any()):
        raise ValueError('Use sorted, unique, supported anchor offsets')
    if set(donors) != set(REGIONAL_GROUPS):
        raise ValueError('Specify both regional donor groups')
    near, far = (donors[group] for group in REGIONAL_GROUPS)
    if (near.shape != far.shape or near.ndim != 2 or len(near) != len(anchors)
            or not 1 <= near.shape[1] <= 16 or near.dtype != torch.long or far.dtype != torch.long):
        raise ValueError('Use equal-sized regional donor groups on the supported rows')
    offsets = torch.cat((near, far), dim=1)
    if ((offsets < 0).any() or (offsets >= rows).any() or (offsets == anchors[:, None]).any()
            or (offsets.sort(dim=1).values.diff(dim=1) == 0).any()):
        raise ValueError('Donors must be distinct, in range, and different from the anchor')

    predictions, targets = predictions.double(), targets.double()
    own = smooth_l1_loss(predictions[anchors], targets[anchors], reduction='none').mean(dim=(1, 2, 3))
    pieces = []
    for start in range(0, len(anchors), 32):
        selected = targets[offsets[start:start + 32]]
        predicted = predictions[anchors[start:start + 32], None].expand_as(selected)
        pieces.append(smooth_l1_loss(predicted, selected, reduction='none').mean(dim=(2, 3, 4)))
    return torch.cat((own[:, None], torch.cat(pieces)), dim=1)
