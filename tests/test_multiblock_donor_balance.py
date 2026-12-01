import unittest

import torch

from experiments.multiblock_donor_balance import balance_shapes, donor_balance, summarize_balance


class DonorBalanceTests(unittest.TestCase):
    def test_cross_distances_reveal_balance_tradeoff_and_donor_turnover(self):
        descriptors = dict(global_mean=torch.tensor([0., 0., 1.])[:, None].repeat(1, 3),
                           quadrant_mean=torch.tensor([0., 1., 0.])[:, None].repeat(1, 12),
                           quadrant_moments=torch.ones(3, 24))
        matches = dict(global_mean=torch.tensor([[1], [0], [0]]),
                       quadrant_mean=torch.tensor([[2], [0], [0]]),
                       quadrant_moments=torch.tensor([[2], [2], [1]]))
        balance = donor_balance(descriptors, matches)
        self.assertEqual({name: tensor.shape for name, tensor in balance.items()}, balance_shapes(3, 1))
        report = summarize_balance(balance)
        self.assertLess(report['distances']['global_mean']['global_mean']['mean'],
                        report['distances']['quadrant_mean']['global_mean']['mean'])
        self.assertEqual(report['overlap']['global_mean/quadrant_mean'], 2/3)
        self.assertEqual(report['reuse']['global_mean'], {'distinct': 2, 'most_used': 2})
