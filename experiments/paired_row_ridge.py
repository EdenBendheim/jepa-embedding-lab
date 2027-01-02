"""Calibrate per-position row slopes from within-pair residual differences."""

import torch

from jepa_lab.model import index_tensor


ROW_PENALTY = 0.01


def fit_paired_row_ridge(rows, residuals, indices, *, positions):
    """Fit slopes on paired differences, retaining the frozen base intercept."""
    if (rows.ndim != 3 or residuals.ndim != 4 or rows.shape != residuals.shape[:3]
            or rows.shape[1] != 2 or min(residuals.shape) < 1 or type(positions) is not int or positions < 1):
        raise ValueError('Use aligned [pairs, 2, targets] rows and residual vectors')
    indices = index_tensor(indices, batch=len(rows), total=positions, device=rows.device)
    if indices.shape != (len(rows), rows.shape[2]):
        raise ValueError('Use the same target indices for both members of each pair')
    x = (rows[:, 0].double() - rows[:, 1].double()) * 0.5
    y = (residuals[:, 0].double() - residuals[:, 1].double()) * 0.5
    if not torch.isfinite(x).all() or not torch.isfinite(y).all():
        raise ValueError('Paired differences must be finite')
    coefficients = []
    for position in range(positions):
        selected = indices == position
        if not selected.any():
            raise ValueError('Every position needs calibration residuals')
        signal = x[selected]
        coefficients.append((signal @ y[selected]) / (signal.square().sum() + ROW_PENALTY))
    return torch.stack(coefficients)


def apply_row_ridge(coefficients, rows, indices, baseline):
    """Apply the slopes to individual images using visible features."""
    target = index_tensor(indices, batch=len(rows), total=len(coefficients), device=rows.device)
    if target.shape != rows.shape or baseline.shape != rows.shape + (coefficients.shape[-1],):
        raise ValueError('Use aligned per-image row features and baseline targets')
    return baseline + rows.unsqueeze(-1) * coefficients[target]
