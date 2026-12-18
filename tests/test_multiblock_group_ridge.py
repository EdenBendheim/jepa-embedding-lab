import unittest

import torch
from torch.nn.functional import one_hot

from experiments.multiblock_group_ridge import fit_group_ridge
from jepa_lab.ridge import RidgeConfig, fit_ridge


class GroupRidgeTests(unittest.TestCase):
    def test_matches_penalized_normal_equations_in_both_solve_shapes(self):
        labels = torch.arange(10).repeat(2)
        config = RidgeConfig(.1)
        for width in (8, 32):
            with self.subTest(width=width):
                x = torch.randn(20, width, generator=torch.Generator().manual_seed(29))
                x[:, -1] = 3
                probe = fit_group_ridge(x, labels, config, control_width=4, encoder_multiplier=16)
                normalized = ((x - probe.mean) / probe.scale).double()
                center = normalized.mean(0)
                centered = normalized - center
                target = one_hot(labels, 10).double()
                prior = target.mean(0)
                diagonal = torch.tensor([2.] * 4 + [32.] * (width - 4), dtype=torch.float64)
                expected = torch.linalg.solve(centered.T @ centered + torch.diag(diagonal),
                                              centered.T @ (target - prior))
                torch.testing.assert_close(probe.weight, expected.T.float())
                torch.testing.assert_close(probe.bias, (prior - center @ expected).float())
                self.assertLess(probe.weight[:, 4:].norm(), fit_ridge(x, labels, config).weight[:, 4:].norm())

    def test_equal_penalties_reproduce_historical_weights_and_reject_invalid_settings(self):
        labels = torch.arange(10).repeat(2)
        x = torch.eye(10).repeat(2, 1)
        config = RidgeConfig(.1)
        historical = fit_ridge(x, labels, config)
        current = fit_group_ridge(x, labels, config, control_width=4, encoder_multiplier=1)
        self.assertTrue(torch.equal(historical.logits(x), current.logits(x)))
        for width, multiplier in ((0, 1), (10, 1), (True, 2), (2, True), (2, float('inf')), (2, .5)):
            with self.subTest(width=width, multiplier=multiplier), self.assertRaises(ValueError):
                fit_group_ridge(x, labels, config, control_width=width, encoder_multiplier=multiplier)
