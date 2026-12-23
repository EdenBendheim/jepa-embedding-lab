"""Fit a position-only prediction from full frozen teacher embeddings."""

import torch


@torch.inference_mode()
def fit_position_only(embeddings):
    """Minimize mean Smooth L1 with one constant per position and channel."""
    if (not isinstance(embeddings, torch.Tensor) or embeddings.device.type != 'cpu'
            or embeddings.ndim != 3 or min(embeddings.shape) < 1
            or not embeddings.is_floating_point() or not torch.isfinite(embeddings).all()):
        raise ValueError('Use finite CPU embeddings shaped [images, positions, channels]')
    values = embeddings.double()
    low, high = values.amin(0), values.amax(0)
    for _ in range(32):
        candidate = low * .5 + high * .5
        derivative = (candidate - values).clamp(-1, 1).mean(0)
        low = torch.where(derivative < 0, candidate, low)
        high = torch.where(derivative < 0, high, candidate)
    return (low * .5 + high * .5).to(embeddings.dtype)
