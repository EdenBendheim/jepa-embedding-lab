import unittest

import torch

from experiments.paired_row_ridge import apply_row_ridge, fit_paired_row_ridge


class PairedRowRidgeTests(unittest.TestCase):
    def test_calibration_removes_pair_intercepts_and_fits_distinct_target_slopes(self):
        rows = torch.tensor([[[1., 2.], [-1., -2.]], [[-3., 4.], [3., -4.]]])
        indices = torch.tensor([[0, 1], [1, 0]])
        actual_slopes = torch.tensor([[2., 3.], [-1., 4.]])
        pair_intercepts = torch.tensor([[[30., -20.]], [[-90., 100.]]])
        residuals = pair_intercepts[:, None] + rows.unsqueeze(-1) * actual_slopes[indices][:, None]
        fitted = fit_paired_row_ridge(rows, residuals, indices, positions=2)
        shrink = torch.tensor([17 / 17.01, 13 / 13.01], dtype=torch.float64)
        torch.testing.assert_close(fitted, actual_slopes.double() * shrink[:, None])
        reverse = fit_paired_row_ridge(rows.flip(1), residuals.flip(1), indices, positions=2)
        self.assertTrue(torch.equal(fitted, reverse))

        held_out = torch.tensor([[2., -1.]])
        baseline = torch.ones(1, 2, 2)
        corrected = apply_row_ridge(fitted, held_out, [1, 0], baseline)
        torch.testing.assert_close(corrected, baseline + held_out[..., None] * fitted[[1, 0]])

    def test_requires_calibration_coverage_of_every_target_coordinate(self):
        with self.assertRaisesRegex(ValueError, 'Every position'):
            fit_paired_row_ridge(torch.zeros(2, 2, 1), torch.zeros(2, 2, 1, 4), [0], positions=2)
