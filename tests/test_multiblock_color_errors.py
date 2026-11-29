import unittest

import torch

from experiments.multiblock_color_errors import donor_errors, summarize_errors


class ColorErrorTests(unittest.TestCase):
    def test_donor_targets_follow_pinned_rows_without_changing_target_slots(self):
        values = torch.tensor([[[[0.], [10.]]], [[[2.], [12.]]], [[[4.], [14.]]]])
        near = torch.tensor([[1], [0], [1]])
        far = torch.tensor([[2], [2], [0]])
        groups = dict(near=near, random=near, far=far)
        errors = donor_errors(values, values, groups)
        self.assertEqual(errors.tolist(), [[0., 1.5, 1.5, 3.5], [0., 1.5, 1.5, 1.5], [0., 1.5, 1.5, 3.5]])
        summary = summarize_errors(errors)
        self.assertEqual(summary['mean_gap']['near'], 1.5)
        self.assertEqual(summary['fraction_positive']['far'], 1.)
        with self.assertRaisesRegex(ValueError, 'exclude the anchor'):
            donor_errors(values, values, groups | {'near': torch.arange(3)[:, None]})
