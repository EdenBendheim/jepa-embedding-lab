"""An auxiliary margin for distinguishing target blocks within one image."""

import torch
from torch.nn import functional as F


POSITION_MARGIN = 0.1
POSITION_WEIGHT = 0.25


def block_position_terms(predictions, targets):
    """Compare each prediction to its own teacher token and the next block's.

    Compare the same offset within equal-sized blocks. The negative is from
    the same image and the last block wraps to the first. Teacher gradients
    stay stopped. The auxiliary loss can reward position cues alone.
    """
    if (predictions.ndim != 4 or predictions.shape != targets.shape
            or predictions.shape[1] < 2):
        raise ValueError('Position contrast requires matching predictions and at least two target blocks')
    targets = targets.detach()
    aligned = F.smooth_l1_loss(predictions, targets, reduction='none').mean(dim=-1)
    mismatched = F.smooth_l1_loss(predictions, targets.roll(-1, dims=1), reduction='none').mean(dim=-1)
    prediction_loss = F.smooth_l1_loss(predictions, targets)
    margin_loss = F.relu(POSITION_MARGIN + aligned - mismatched).mean()
    return dict(loss=prediction_loss + POSITION_WEIGHT * margin_loss,
                prediction_loss=prediction_loss, position_margin_loss=margin_loss,
                position_distance_gap=(mismatched - aligned).mean())
