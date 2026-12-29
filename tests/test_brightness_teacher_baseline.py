import unittest

import torch

from experiments.brightness_teacher_baseline import fit_brightness_only, predict_brightness_only, visible_brightness


class BrightnessBaselineTests(unittest.TestCase):
    def test_brightness_ignores_hidden_values_and_patch_order(self):
        patches = torch.tensor([[[1., 2.], [float('nan'), float('nan')], [3., 6.]]])
        expected = torch.tensor([3.], dtype=torch.float64)
        torch.testing.assert_close(visible_brightness(patches, [0, 2]), expected)
        torch.testing.assert_close(visible_brightness(patches, [2, 0]), expected)

    def test_fits_one_intercept_and_slope_for_each_coordinate(self):
        brightness = torch.tensor([-1., 1., -2., 2.], dtype=torch.float64)
        positions = [[0], [0], [1], [1]]
        teacher = torch.tensor([[[-1., 3.]], [[3., 1.]], [[8., 8.]], [[8., 0.]]], dtype=torch.float64)
        readout = fit_brightness_only(brightness, positions, teacher, positions=2)
        expected = torch.tensor([[[1., 2.], [4 / 2.01, -2 / 2.01]],
                                 [[8., 4.], [0., -16 / 8.01]]], dtype=torch.float64)
        torch.testing.assert_close(readout, expected)
        prediction = predict_brightness_only(readout, torch.tensor([0.5, 0.5]), [1, 0])
        torch.testing.assert_close(prediction[0, 0], expected[1, 0] + 0.5 * expected[1, 1])
        torch.testing.assert_close(prediction[0, 1], expected[0, 0] + 0.5 * expected[0, 1])

    def test_rejects_missing_calibration_support_at_a_position(self):
        with self.assertRaisesRegex(ValueError, 'at least two'):
            fit_brightness_only(torch.tensor([0., 1.]), [0], torch.zeros(2, 1, 3), positions=2)
