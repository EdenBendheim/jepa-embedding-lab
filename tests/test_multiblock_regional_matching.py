import unittest

import torch

from experiments.multiblock_color_donors import select_donors
from experiments.multiblock_regional_matching import match_donors


class RegionalMatchingTests(unittest.TestCase):
    def test_matches_global_reference_and_resolves_regional_ties_in_row_order(self):
        values = torch.linspace(0, 1, 69).unsqueeze(1)
        global_rgb = values.repeat(1, 3)
        regional = torch.zeros(69, 12)
        regional[0, 0] = 1.
        regional[67:, 0] = 1.
        descriptors = dict(global_mean=global_rgb, quadrant_mean=regional,
                           quadrant_moments=regional.repeat(1, 2))
        matched = match_donors(descriptors, count=2)
        historical, _ = select_donors(global_rgb, count=2, seed=2801)
        self.assertTrue(torch.equal(matched['global_mean'], historical['near']))
        self.assertEqual(matched['quadrant_mean'][0].tolist(), [67, 68])
        self.assertEqual(matched['quadrant_mean'][68].tolist(), [0, 67])
        self.assertTrue(all((offsets != torch.arange(69)[:, None]).all() for offsets in matched.values()))
