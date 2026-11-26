"""Global and regional RGB statistics for frozen representation diagnostics."""

import torch

FEATURE_NAMES = ('red_mean', 'green_mean', 'blue_mean',
                 'red_population_std', 'green_population_std', 'blue_population_std')


def _validate_rgb(images):
    if (not isinstance(images, torch.Tensor) or images.device.type != 'cpu'
            or images.dtype != torch.uint8 or images.ndim != 4
            or not 1 <= len(images) <= 1000 or images.shape[1:] != (3, 32, 32)):
        raise ValueError('Use 1-1000 CPU uint8 RGB images of size 32 by 32')


@torch.inference_mode()
def rgb_statistics(images: torch.Tensor) -> torch.Tensor:
    _validate_rgb(images)
    values = images.double().div(255).flatten(2)
    return torch.cat((values.mean(dim=2), values.std(dim=2, unbiased=False)), dim=1).float()

@torch.inference_mode()
def quadrant_rgb_statistics(images: torch.Tensor) -> torch.Tensor:
    """Concatenate six RGB moments for each of four row-major 16x16 regions."""
    _validate_rgb(images)
    cells = images.reshape(len(images), 3, 2, 16, 2, 16).permute(0, 2, 4, 1, 3, 5)
    pixels = cells.reshape(len(images), 4, 3, 256).double().div(255)
    moments = torch.cat((pixels.mean(-1), pixels.std(-1, unbiased=False)), dim=-1)
    return moments.flatten(1).float()
