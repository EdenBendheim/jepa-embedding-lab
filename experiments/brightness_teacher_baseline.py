"""Fit a frozen teacher readout using visible brightness and target coordinates."""

import torch

from jepa_lab.model import gather, index_tensor


def visible_brightness(patches, context):
    """Compute each image's scalar mean using only visible patch values."""
    if (patches.ndim != 3 or min(patches.shape) < 1 or not patches.is_floating_point()):
        raise ValueError('Use nonempty floating patches shaped [images, positions, values]')
    indices = index_tensor(context, batch=len(patches), total=patches.shape[1], device=patches.device)
    brightness = gather(patches, indices).double().mean(dim=(1, 2))
    if not torch.isfinite(brightness).all():
        raise ValueError('Visible brightness must be finite')
    return brightness


def fit_brightness_only(brightness, indices, teacher_targets, *, positions):
    """Fit an intercept and ridge-regularized slope per target position and channel."""
    if (brightness.ndim != 1 or teacher_targets.ndim != 3 or len(brightness) != len(teacher_targets)
            or not len(brightness) or type(positions) is not int or positions < 1):
        raise ValueError('Use one calibration brightness and masked teacher targets per image')
    indices = index_tensor(indices, batch=len(brightness), total=positions, device=teacher_targets.device)
    if (indices.shape != teacher_targets.shape[:2] or not torch.isfinite(brightness).all()
            or not torch.isfinite(teacher_targets).all()):
        raise ValueError('Use finite calibration values and aligned masked positions')
    x = brightness.double()[:, None].expand_as(indices)
    coefficients = []
    for position in range(positions):
        selected = indices == position
        samples = x[selected]
        if len(samples) < 2:
            raise ValueError('Every position needs at least two calibration targets')
        targets = teacher_targets[selected].double()
        mean = samples.mean()
        centered = samples - mean
        slope = centered @ targets / (centered.square().sum() + 0.01)
        coefficients.append(torch.stack((targets.mean(dim=0) - mean * slope, slope)))
    return torch.stack(coefficients)


def predict_brightness_only(coefficients, brightness, indices):
    """Apply the fitted per-position readout without access to scoring targets."""
    indices = index_tensor(indices, batch=len(brightness), total=len(coefficients), device=coefficients.device)
    intercept, slope = coefficients[indices].unbind(dim=2)
    return intercept + brightness[:, None, None] * slope
