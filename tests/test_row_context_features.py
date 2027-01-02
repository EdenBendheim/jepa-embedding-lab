import unittest

import torch

from experiments.paired_layout_data import HIDDEN, VISIBLE, stripe_pairs
from experiments.row_context_features import row_context_features


class RowContextFeatureTests(unittest.TestCase):
    def test_same_brightness_and_opposite_row_values_for_paired_layouts(self):
        pairs = stripe_pairs(8, torch.Generator().manual_seed(81))
        images = pairs.flatten(0, 1)
        brightness, rows = row_context_features(images, VISIBLE, HIDDEN)
        self.assertTrue(torch.equal(brightness[::2], brightness[1::2]))
        torch.testing.assert_close(rows[::2], -rows[1::2], rtol=0, atol=0)
        expected = images[:, HIDDEN, :].double().mean(dim=2) - brightness[:, None]
        torch.testing.assert_close(rows, expected, rtol=0, atol=0)

    def test_hidden_values_are_ignored_and_unobservable_rows_are_rejected(self):
        images = torch.zeros(1, 16, 4)
        images[:, VISIBLE, :] = torch.arange(1., 9.)[None, :, None]
        expected = row_context_features(images, VISIBLE, HIDDEN)
        images[:, HIDDEN, :] = float('nan')
        actual = row_context_features(images, VISIBLE, HIDDEN)
        for a, b in zip(actual, expected, strict=True):
            self.assertTrue(torch.equal(a, b))
        with self.assertRaisesRegex(ValueError, 'target row'):
            row_context_features(images, [0, 1, 4, 5], HIDDEN)
