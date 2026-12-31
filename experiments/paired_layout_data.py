"""Generate paired 4×4 stripe layouts with identical visible patch multisets."""

import torch


VISIBLE = (0, 1, 4, 5, 8, 9, 12, 13)
HIDDEN = (2, 3, 6, 7, 10, 11, 14, 15)


def stripe_pairs(pairs, generator):
    """Return [pair, layout, patch, value]. The right half repeats the left."""
    if type(pairs) is not int or pairs < 1:
        raise ValueError('Generate at least one layout pair')
    templates = torch.tensor(((1, 1, -1, -1), (1, -1, 1, -1), (1, -1, -1, 1)))
    row_signs = templates[torch.randint(len(templates), (pairs,), generator=generator)]
    brightness = torch.rand(pairs, 1, 1, generator=generator) * 2 - 1
    contrast = 0.5 + torch.rand(pairs, 1, 1, generator=generator)
    offsets = torch.rand(pairs, 1, 4, generator=generator) * 0.2 - 0.1
    signed = row_signs[:, :, None] * contrast
    bands = torch.stack((brightness + offsets + signed, brightness + offsets - signed), dim=1)
    return bands.repeat_interleave(4, dim=2)
