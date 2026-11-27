"""One balanced panel of four training-shaped CIFAR-10 masks."""

import random

from jepa_lab.variants.multiblock_masks import MultiBlockMask


def balanced_masks(seed):
    """Assign each of the 16 target tiles to exactly one of four masks."""
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError('Use a nonnegative 63-bit mask seed')
    tiles = [tuple((row+dy)*8 + col+dx for dy in range(2) for dx in range(2))
             for row in range(0, 8, 2) for col in range(0, 8, 2)]
    rng = random.Random(seed)
    rng.shuffle(tiles)
    masks = []
    for start in range(0, 16, 4):
        blocks = tuple(sorted(tiles[start:start+4]))
        targets = {slot for block in blocks for slot in block}
        visible = [slot for slot in range(64) if slot not in targets]
        context = tuple(sorted(rng.sample(visible, 36)))
        unused = tuple(sorted(set(visible).difference(context)))
        masks.append(MultiBlockMask(8, 8, context, blocks, unused))
    return tuple(masks)
