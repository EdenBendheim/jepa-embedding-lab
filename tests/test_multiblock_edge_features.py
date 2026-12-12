import math
import unittest

import torch

from experiments.multiblock_edge_features import quadrant_edge_statistics


class QuadrantEdgeTests(unittest.TestCase):
    def test_solid_quadrants_ignore_color_boundaries(self):
        image = torch.zeros((1, 3, 32, 32), dtype=torch.uint8)
        image[:, 0, :16, :16] = 255
        image[:, 1, 16:, :16] = 255
        image[:, 2, :16, 16:] = 255
        self.assertTrue(torch.equal(quadrant_edge_statistics(image), torch.zeros(1, 24)))

    def test_known_ramps_measure_directions_in_row_major_order(self):
        image = torch.zeros((1, 3, 32, 32), dtype=torch.uint8)
        ramp = torch.arange(16, dtype=torch.uint8) * 16
        image[..., :16, 16:] = ramp
        image[..., 16:, :16] = ramp[:, None]
        step = 16 / 255
        diagonal = step / math.sqrt(2)
        expected = torch.tensor([
            [0, 0, 0, 0, 0, 0], [step, step, 0, 0, diagonal, diagonal],
            [0, 0, step, step, diagonal, diagonal], [0, 0, 0, 0, 0, 0],
        ])
        torch.testing.assert_close(quadrant_edge_statistics(image).reshape(4, 6), expected)
