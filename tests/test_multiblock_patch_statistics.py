import math
import unittest

import torch

from experiments.multiblock_patch_statistics import PATCH_COLOR, PATCH_TEXTURE, WIDTHS, quadrant_patch_statistics
from experiments.multiblock_quadrant_shuffle import shuffle_within_quadrants


class PatchStatisticsTests(unittest.TestCase):
    def test_constant_color_per_patch_only_changes_between_patch_color(self):
        columns = (torch.arange(32) // 4 % 2 * 255).to(torch.uint8)
        image = columns.reshape(1, 1, 1, 32).expand(1, 3, 32, 32)
        values = quadrant_patch_statistics(image)
        torch.testing.assert_close(
            values[PATCH_COLOR].reshape(4, 6), torch.tensor([.5, .5, .5, 0, 0, 0]).repeat(4, 1))
        self.assertEqual(0, torch.count_nonzero(values[PATCH_TEXTURE]))

    def test_alternating_textured_patches_change_horizontal_dispersion(self):
        columns = (torch.arange(32) // 4 % 2 * (torch.arange(32) % 2) * 255).to(torch.uint8)
        image = columns.reshape(1, 1, 1, 32).expand(1, 3, 32, 32)
        values = quadrant_patch_statistics(image)
        torch.testing.assert_close(
            values[PATCH_TEXTURE].reshape(4, 3), torch.tensor([.5, 0, .5 / math.sqrt(2)]).repeat(4, 1))

    def test_exact_invariance_on_intact_patch_permutations(self):
        images = torch.randint(0, 256, (3, 3, 32, 32), dtype=torch.uint8,
                               generator=torch.Generator().manual_seed(29))
        original = quadrant_patch_statistics(images)
        for seed in (3002, 3003, 3004):
            moved = shuffle_within_quadrants(images, [17, 521, 31], seed=seed)
            self.assertFalse(torch.equal(images, moved))
            changed = quadrant_patch_statistics(moved)
            for source, width in WIDTHS.items():
                self.assertEqual((3, width), original[source].shape)
                self.assertEqual(torch.float32, original[source].dtype)
                self.assertTrue(torch.equal(original[source], changed[source]), source)
