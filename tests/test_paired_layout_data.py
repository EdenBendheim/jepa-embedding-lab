import unittest

import torch

from experiments.paired_layout_data import HIDDEN, VISIBLE, stripe_pairs


class PairedLayoutDataTests(unittest.TestCase):
    def test_pairs_have_exactly_the_same_visible_vectors_and_different_hidden_layouts(self):
        rows = stripe_pairs(9, torch.Generator().manual_seed(29))
        self.assertEqual((9, 2, 16, 4), rows.shape)
        self.assertEqual(set(range(16)), set(VISIBLE) | set(HIDDEN))
        self.assertFalse(set(VISIBLE) & set(HIDDEN))
        visible = rows[:, :, VISIBLE, :]
        hidden = rows[:, :, HIDDEN, :]
        # The first scalar orders the two distinct patch vectors in each pair.
        ordered = visible.gather(2, visible[..., 0].argsort(2)[..., None].expand_as(visible))
        self.assertTrue(torch.equal(ordered[:, 0], ordered[:, 1]))
        self.assertTrue((visible[:, 0] != visible[:, 1]).all())
        self.assertTrue((hidden[:, 0] != hidden[:, 1]).all())
        self.assertTrue(torch.equal(visible, hidden))

    def test_replay_is_independent_of_global_rng(self):
        initial = torch.random.get_rng_state()
        a = stripe_pairs(4, torch.Generator().manual_seed(29))
        b = stripe_pairs(4, torch.Generator().manual_seed(29))
        c = stripe_pairs(4, torch.Generator().manual_seed(31))
        self.assertTrue(torch.equal(a, b))
        self.assertFalse(torch.equal(a, c))
        self.assertTrue(torch.equal(initial, torch.random.get_rng_state()))
