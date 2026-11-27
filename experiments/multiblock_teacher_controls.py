"""Cross same/other images with matching/next target blocks under a shared mask."""

import torch
from torch.nn.functional import smooth_l1_loss


@torch.inference_mode()
def teacher_errors(predictions, targets, *, relabeled=None):
    """Average every off-diagonal image pair within this fixed-mask batch.

    An alternate block changes the position and usually patch content. These
    errors measure the response to target reassignment, not a causal decomposition.
    """
    views = (predictions, targets) if relabeled is None else (predictions, targets, relabeled)
    for tensor in views:
        if (not isinstance(tensor, torch.Tensor) or tensor.ndim != 4
                or tensor.device.type != 'cpu' or tensor.dtype != torch.float32
                or not 2 <= tensor.shape[0] <= 32 or not 2 <= tensor.shape[1] <= 4
                or not 1 <= tensor.shape[2] <= 16 or not 1 <= tensor.shape[3] <= 64
                or not torch.isfinite(tensor).all()):
            raise ValueError('Use bounded finite CPU float32 [images, blocks, tokens, width]')
    if any(tensor.shape != predictions.shape for tensor in views):
        raise ValueError('Prediction and teacher shapes must match')
    count = len(predictions)
    pred = predictions.double().unsqueeze(1).expand(-1, count, -1, -1, -1)
    other = ~torch.eye(count, dtype=torch.bool)
    errors = {}
    comparisons = dict(same_block=targets, next_block=targets.roll(-1, dims=1))
    if relabeled is not None:
        comparisons['relabeled'] = relabeled
    for name, view in comparisons.items():
        teacher = view.double().unsqueeze(0).expand(count, -1, -1, -1, -1)
        distance = smooth_l1_loss(pred, teacher, reduction='none').mean(dim=(2, 3, 4))
        errors[f'same_image_{name}'] = float(distance.diag().mean())
        errors[f'other_image_{name}'] = float(distance[other].mean())
    return errors


def teacher_contrasts(errors):
    """Compute matching advantages and their interaction in Smooth L1 units."""
    aligned = errors['same_image_same_block']
    image = errors['other_image_same_block'] - aligned
    block = errors['same_image_next_block'] - aligned
    result = dict(image_gap=image, block_gap=block,
                  interaction=errors['other_image_next_block'] - aligned - image - block)
    if 'same_image_relabeled' in errors:
        label = errors['same_image_relabeled'] - aligned
        result.update(relabel_gap=label,
                      relabel_interaction=errors['other_image_relabeled'] - aligned - image - label)
    return result
