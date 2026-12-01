import unittest

import torch

from experiments.multiblock_regional_summary import summarize_regional_errors


class RegionalSummaryTests(unittest.TestCase):
    def test_layout_effect_is_paired_with_the_same_row_own_loss(self):
        original = torch.tensor([[[1., 2., 3., 4.], [2., 5., 5., 5.]]], dtype=torch.float64)
        shuffled = torch.tensor([[[3., 4., 5., 5.], [1., 3., 3., 5.]]], dtype=torch.float64)
        report = summarize_regional_errors({'29/model/original': original, '29/model/quadrant_shuffled': shuffled})
        seed = report['seed_scores']['29/model']
        self.assertEqual(seed['original']['moments_minus_global'], {'mean': 1., 'fraction_positive': .5})
        self.assertEqual(seed['shuffle_minus_original']['quadrant_moments'],
                         {'mean': 0., 'fraction_positive': .5})
        self.assertEqual(report['arm_gap_means']['model']['original']['global_mean'], 2.)
