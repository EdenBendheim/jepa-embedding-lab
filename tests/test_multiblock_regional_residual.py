import unittest

import torch

from experiments.multiblock_regional_residual import fold_residuals, regional_rgb_basis
from jepa_lab.ridge import RidgeConfig


class RegionalResidualTests(unittest.TestCase):
    def test_basis_keeps_moments_and_uses_products_within_each_quadrant(self):
        rgb = torch.arange(48, dtype=torch.float32).reshape(2, 24) / 48
        basis = regional_rgb_basis(rgb)
        self.assertEqual(basis.shape, (2, 60))
        torch.testing.assert_close(basis[:, :24], rgb, rtol=0, atol=0)
        torch.testing.assert_close(basis[:, 24:48], rgb.square(), rtol=0, atol=0)
        for cell in range(4):
            red, green, blue = rgb[:, 6 * cell:6 * cell + 3].unbind(dim=1)
            expected = torch.stack((red * green, red * blue, green * blue), dim=1)
            torch.testing.assert_close(basis[:, 48 + 3 * cell:51 + 3 * cell], expected, rtol=0, atol=0)

    def test_projection_fits_a_quadratic_and_ignores_scoring_targets(self):
        generator = torch.Generator().manual_seed(32)
        rgb = torch.rand(300, 24, generator=generator)
        rgb[:, 3] = 0
        basis = regional_rgb_basis(rgb)
        target = torch.stack((2 * basis[:, 27] + 3 * basis[:, 48], basis[:, 55] - 1), dim=1)
        fitting = torch.arange(len(rgb)) % 5 != 0
        config = RidgeConfig(1e-6)
        train_residual, score_residual = fold_residuals(basis, target, fitting, config)
        self.assertLess(float(score_residual.abs().max()), 1e-4)
        altered = target.clone()
        altered[~fitting] += 4
        alternate_train, alternate_score = fold_residuals(basis, altered, fitting, config)
        torch.testing.assert_close(alternate_train, train_residual, rtol=0, atol=0)
        torch.testing.assert_close(alternate_score, score_residual + 4)

    def test_projection_rejects_unaligned_rows(self):
        basis = torch.zeros((10, 60))
        with self.assertRaisesRegex(ValueError, 'aligned'):
            fold_residuals(basis, torch.ones((9, 3)), torch.arange(10) < 8, RidgeConfig(.01))
