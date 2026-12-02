import unittest

import torch

from experiments.multiblock_caliper_panel import VIEWS
from experiments.multiblock_caliper_summary import summarize_errors, view_means


class CaliperSummaryTest(unittest.TestCase):
    def test_effects_pair_views_and_exclude_unsupported_anchors(self):
        original = torch.tensor([[[2., 1., 3., 2., 6.], [0., 0., 0., 0., 0.], [3., 5., 2., 3., 0.]]])
        flat = original.clone()
        flat[:, :, 3:] = flat[:, :, 1:3]
        errors = {f'29/random/{view}': flat if view == 'mean_rgb' else original for view in VIEWS}
        support = torch.tensor([True, False, True])
        report = summarize_errors(view_means(errors, support))
        self.assertEqual(report['arm_far_minus_near']['random']['original'], 0)
        self.assertEqual(report['seed_scores']['29/random']['original']['far_minus_near']['fraction_positive'], .5)
        self.assertEqual(report['seed_scores']['29/random']['mean_rgb']['far_minus_near']['fraction_positive'], 0)
        self.assertEqual(report['seed_scores']['29/random']['relative_to_original']['mean_rgb'],
                         dict(mean=0, fraction_positive=.5))
        original[:, 1, 0] = 1
        with self.assertRaisesRegex(ValueError, 'Unsupported rows'):
            view_means(errors, support)
