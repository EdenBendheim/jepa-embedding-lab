"""Fit visible-only readouts to frozen predictions on complementary masks."""

from dataclasses import dataclass

import torch

from experiments.brightness_teacher_baseline import fit_brightness_only, predict_brightness_only
from experiments.paired_layout_data import HIDDEN, VISIBLE
from experiments.paired_row_ridge import fit_paired_row_ridge
from experiments.row_context_features import row_context_features


CALIBRATION_MASKS = ((VISIBLE, HIDDEN), (HIDDEN, VISIBLE))
CHECKERBOARD = tuple(position for position in range(16) if sum(divmod(position, 4)) % 2 == 0)
CHECKERBOARD_TARGET = tuple(position for position in range(16) if position not in CHECKERBOARD)


@dataclass(frozen=True)
class FrozenView:
    indices: torch.Tensor
    brightness: torch.Tensor
    row_features: torch.Tensor
    teacher: torch.Tensor
    prediction: torch.Tensor


@dataclass(frozen=True)
class FittedReadouts:
    brightness: torch.Tensor
    brightness_row: torch.Tensor
    jepa_row: torch.Tensor


@torch.inference_mode()
def frozen_view(model, images, full_teacher, context, target):
    brightness, rows = row_context_features(images, context, target)
    prediction = model(images, context, target)[0]
    indices = torch.tensor(target, device=images.device).expand(len(images), -1)
    return FrozenView(indices, brightness, rows, full_teacher[:, target, :], prediction)


def fit_row_readouts(views):
    """Fit global brightness and two residual readouts using calibration views only."""
    indices = torch.cat([view.indices for view in views])
    brightness = torch.cat([view.brightness for view in views])
    rows = torch.cat([view.row_features for view in views]).unflatten(0, (-1, 2))
    teacher = torch.cat([view.teacher for view in views])
    prediction = torch.cat([view.prediction for view in views])
    brightness_fit = fit_brightness_only(brightness, indices, teacher, positions=16)
    brightness_base = predict_brightness_only(brightness_fit, brightness, indices)

    def fit_residual(base):
        residuals = (teacher - base).unflatten(0, (-1, 2))
        return fit_paired_row_ridge(rows, residuals, indices[::2], positions=16)

    return FittedReadouts(brightness_fit, fit_residual(brightness_base), fit_residual(prediction))
