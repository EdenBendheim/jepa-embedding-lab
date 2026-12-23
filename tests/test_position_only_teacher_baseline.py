import unittest

import torch
from torch.nn.functional import smooth_l1_loss

from experiments.position_only_teacher_baseline import fit_position_only


class PositionOnlyBaselineTests(unittest.TestCase):
    def test_robust_center_is_fit_independently_per_position_and_channel(self):
        rows = torch.tensor([[[0., -2.], [5., 4.]],
                             [[0., -2.], [5., 4.]],
                             [[10., -2.], [5., -6.]]])
        fitted = fit_position_only(rows)
        torch.testing.assert_close(fitted, torch.tensor([[.5, -2.], [5., 3.5]]))
        self.assertLess(smooth_l1_loss(fitted.expand_as(rows), rows),
                        smooth_l1_loss(rows.mean(0).expand_as(rows), rows))

    def test_constant_channels_and_nonfinite_input(self):
        rows = torch.full((5, 3, 2), 17.)
        self.assertTrue(torch.equal(rows[0], fit_position_only(rows)))
        rows[1, 0, 1] = torch.nan
        with self.assertRaisesRegex(ValueError, 'finite'):
            fit_position_only(rows)
