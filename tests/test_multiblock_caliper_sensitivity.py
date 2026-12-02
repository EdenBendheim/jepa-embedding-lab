import unittest

import torch

from experiments.multiblock_caliper_balance import donor_balance
from experiments.multiblock_caliper_panel import VIEWS
from experiments.multiblock_caliper_sensitivity import summarize_sensitivities


class CaliperSensitivityTest(unittest.TestCase):
    def test_anchors_keep_equal_weight_after_pair_filtering(self):
        rgb = torch.tensor([[x] * 3 for x in [.50, .51, .51, .49, .48]], dtype=torch.float64)
        donors = {'regional_near': torch.tensor([[1, 3], [0, 3]]),
                  'regional_far': torch.tensor([[2, 4], [2, 4]])}
        balance = donor_balance(dict(global_mean=rgb, quadrant_moments=torch.zeros(5, 24)),
                                torch.tensor([0, 1]), donors, torch.tensor([0, 1, 1, 0, 0]))
        # The class filter retains both pairs on row 0 and only the second on row 1.
        matrix = torch.tensor([[0., 0., 0., 0., 4.], [0., 0., 0., 100., 8.]])
        means = {'29/random': {view: matrix for view in VIEWS}}
        result = summarize_sensitivities(means, balance, tight_radius=.0025)
        same_class = result['same_donor_class']
        self.assertEqual((same_class['anchors'], same_class['pairs']), (2, 3))
        self.assertEqual(same_class['arm_far_minus_near']['random']['original'], 5)
        tight = result['tight_global_radius']
        self.assertEqual((tight['anchors'], tight['pairs']), (1, 1))
        self.assertEqual(tight['arm_far_minus_near']['random']['original'], 0)

    def test_empty_subset_reports_counts_only(self):
        rgb = torch.tensor([[x] * 3 for x in [.5, .52, .53]], dtype=torch.float64)
        donors = {'regional_near': torch.tensor([[1]]), 'regional_far': torch.tensor([[2]])}
        balance = donor_balance(dict(global_mean=rgb, quadrant_moments=torch.zeros(3, 24)),
                                torch.tensor([0]), donors, torch.tensor([0, 1, 2]))
        result = summarize_sensitivities({}, balance, tight_radius=.0025)
        self.assertEqual(result, {
            'tight_global_radius': dict(anchors=0, pairs=0),
            'same_donor_class': dict(anchors=0, pairs=0),
        })
