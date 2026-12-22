"""Fit an additive correction while keeping the low-level classifier fixed."""

import torch
from torch.nn.functional import one_hot

from jepa_lab.probes import validate_probe_data
from jepa_lab.ridge import RidgeConfig, RidgeProbe


@torch.inference_mode()
def fit_score_correction(features, labels, baseline_scores, config):
    """Predict one-hot labels minus the baseline scores on the fitting fold."""
    validate_probe_data(features, labels, fitting=True)
    if not isinstance(config, RidgeConfig):
        raise ValueError('Use a validated RidgeConfig')
    if (not isinstance(baseline_scores, torch.Tensor)
            or baseline_scores.shape != (len(labels), 10)
            or baseline_scores.device.type != 'cpu' or baseline_scores.dtype != torch.float32
            or not torch.isfinite(baseline_scores).all()):
        raise ValueError('Baseline scores must be finite CPU float32 values aligned to labels')
    values = features.double()
    mean = values.mean(0).float()
    std = values.std(0, correction=0).float()
    constant = std < 1e-6
    scale = torch.where(constant, torch.ones_like(std), std)
    normalized = ((features - mean) / scale).double()
    if not all(torch.isfinite(part).all() for part in (mean, scale, normalized)):
        raise ValueError('Correction normalization produced non-finite values')
    center = normalized.mean(0)
    x = normalized - center
    residual = one_hot(labels, 10).double() - baseline_scores.double()
    offset = residual.mean(0)
    centered = residual - offset
    penalty = config.alpha * len(labels)
    if x.shape[1] <= x.shape[0]:
        gram = x.T @ x + penalty * torch.eye(x.shape[1], dtype=x.dtype)
        coefficients = torch.linalg.solve(gram, x.T @ centered)
    else:
        gram = x @ x.T + penalty * torch.eye(x.shape[0], dtype=x.dtype)
        coefficients = x.T @ torch.linalg.solve(gram, centered)
    weight = coefficients.T.float()
    bias = (offset - center @ coefficients).float()
    if not torch.isfinite(weight).all() or not torch.isfinite(bias).all():
        raise ValueError('Correction fit produced non-finite coefficients')
    return RidgeProbe(mean, scale, constant, weight, bias, config)
