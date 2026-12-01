import unittest

import torch

from experiments.multiblock_quadrant_shuffle import shuffle_within_quadrants
from experiments.multiblock_regional_colors import color_descriptors
from jepa_lab.cifar10 import patchify_rgb


class QuadrantShuffleTests(unittest.TestCase):
    def test_preserves_patch_multisets_within_each_quadrant_and_batch_independence(self):
        rng = torch.get_rng_state()
        images = torch.randint(0, 256, (2, 3, 32, 32), dtype=torch.uint8,
                               generator=torch.Generator().manual_seed(88))
        shuffled = shuffle_within_quadrants(images, (82, 27), seed=3002)
        self.assertFalse(torch.equal(shuffled, images))
        self.assertTrue(torch.equal(shuffled[1:2], shuffle_within_quadrants(images[1:2], (27,), seed=3002)))
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        for original, changed in zip(color_descriptors(images).values(), color_descriptors(shuffled).values()):
            torch.testing.assert_close(original, changed)
        original = patchify_rgb(images).reshape(2, 8, 8, 48)
        changed = patchify_rgb(shuffled).reshape(2, 8, 8, 48)
        for image in range(2):
            for row in (0, 4):
                for col in (0, 4):
                    before = original[image, row:row+4, col:col+4].reshape(16, 48)
                    after = changed[image, row:row+4, col:col+4].reshape(16, 48)
                    self.assertEqual(sorted(map(tuple, before.tolist())), sorted(map(tuple, after.tolist())))
