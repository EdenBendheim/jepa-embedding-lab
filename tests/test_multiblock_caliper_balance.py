import unittest

import torch

from experiments.multiblock_caliper_balance import donor_balance, summarize_balance


class CaliperBalanceTest(unittest.TestCase):
    def test_reports_support_and_global_channel_imbalance(self):
        global_rgb = torch.tensor([[.5] * 3, [.49] * 3, [.51] * 3], dtype=torch.float64)
        moments = torch.tensor([[.5] * 24, [.49] * 24, [.7] * 24], dtype=torch.float64)
        donors = {'regional_near': torch.tensor([[1]]), 'regional_far': torch.tensor([[2]])}
        balance = donor_balance(dict(global_mean=global_rgb, quadrant_moments=moments),
                                torch.tensor([0]), donors, torch.tensor([0, 0, 1]))
        summary = summarize_balance(balance, width=.02, cap=.05)
        self.assertEqual(summary['supported_rows'], 1)
        self.assertEqual(summary['support_by_class'], [
            dict(label=0, fitting=2, supported=1), dict(label=1, fitting=1, supported=0),
        ])
        self.assertAlmostEqual(summary['paired_abs_global_rms_difference_mean'], 0)
        self.assertAlmostEqual(summary['far_minus_near_signed_rgb_mean'][0], .02)
        self.assertAlmostEqual(summary['far_minus_near_quadrant_rms_mean'], .19)
        with self.assertRaisesRegex(ValueError, 'match constraints'):
            summarize_balance(balance, width=.005, cap=.005)
