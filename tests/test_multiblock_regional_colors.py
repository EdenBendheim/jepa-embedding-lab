import unittest

import torch

from experiments.multiblock_regional_colors import color_descriptors, rgb_rms_distances


class RegionalColorTests(unittest.TestCase):
    def test_quadrants_distinguish_layout_with_the_same_global_mean(self):
        images = torch.zeros(2, 3, 32, 32, dtype=torch.uint8)
        images[0, 0, :16, :16] = 255
        images[1, 0, :16, 16:] = 255
        features = color_descriptors(images)
        self.assertTrue(torch.equal(features['global_mean'][0], features['global_mean'][1]))
        self.assertEqual(features['quadrant_mean'][0].tolist(), [1.] + [0.] * 11)
        self.assertEqual(features['quadrant_mean'][1].tolist(), [0.] * 3 + [1.] + [0.] * 8)
        self.assertTrue(torch.all(features['quadrant_moments'].reshape(2, 4, 6)[:, :, 3:] == 0))
        self.assertTrue(torch.all(rgb_rms_distances(features['global_mean'], torch.tensor([[1], [0]])) == 0))
