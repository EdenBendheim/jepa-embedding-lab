import unittest

import torch

from experiments.multiblock_caliper_errors import paired_errors


class CaliperErrorsTest(unittest.TestCase):
    def test_offsets_and_pairs_keep_their_order(self):
        targets = torch.arange(6, dtype=torch.float32).reshape(-1, 1, 1, 1)
        anchors = torch.tensor([1, 4])
        donors = {
            'regional_near': torch.tensor([[0, 2], [3, 5]]),
            'regional_far': torch.tensor([[5, 3], [0, 1]]),
        }
        expected = torch.tensor([[0, .5, .5, 3.5, 1.5], [0, .5, .5, 3.5, 2.5]],
                                dtype=torch.float64)
        torch.testing.assert_close(paired_errors(targets, targets, anchors, donors), expected)

    def test_repeated_donor_across_pair_columns_fails(self):
        targets = torch.zeros(3, 1, 1, 1)
        donors = {'regional_near': torch.tensor([[2]]), 'regional_far': torch.tensor([[2]])}
        with self.assertRaisesRegex(ValueError, 'distinct'):
            paired_errors(targets, targets, torch.tensor([1]), donors)
