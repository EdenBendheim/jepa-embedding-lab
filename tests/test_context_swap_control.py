import unittest

import torch

from experiments.context_swap_control import loss_by_image, paired_loss_summary, swap_visible_context


class ContextSwapTests(unittest.TestCase):
    def test_donors_supply_only_the_anchor_visible_positions(self):
        patches = torch.arange(12).reshape(3, 4, 1)
        saved = patches.clone()
        context = torch.tensor([[0, 1], [1, 2], [2, 3]])
        actual = swap_visible_context(patches, context, shift=1)
        expected = torch.tensor([[4, 5, 2, 3], [4, 9, 10, 7], [8, 9, 2, 3]])
        self.assertTrue(torch.equal(actual.squeeze(-1), expected))
        self.assertTrue(torch.equal(patches, saved))
        with self.assertRaises(ValueError):
            swap_visible_context(patches, context, shift=3)

    def test_signed_paired_counts_and_zero_loss(self):
        target = torch.zeros(3, 2, 1)
        baseline = loss_by_image(torch.ones_like(target), target)
        candidate = loss_by_image(torch.tensor([0., 1., 2.]).view(3, 1, 1).expand_as(target), target)
        summary = paired_loss_summary(baseline, candidate)
        self.assertEqual((1, 1, 1), (summary['wins'], summary['losses'], summary['ties']))
        self.assertAlmostEqual(-1/6, summary['mean_reduction'])
