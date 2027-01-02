import unittest

import torch

from experiments.paired_layout_data import stripe_pairs
from experiments.paired_row_ridge import apply_row_ridge
from experiments.row_readout_calibration import (
    CALIBRATION_MASKS, CHECKERBOARD, CHECKERBOARD_TARGET, FrozenView, fit_row_readouts,
)
from experiments.row_context_features import row_context_features


class ReadoutCalibrationTests(unittest.TestCase):
    def test_complementary_masks_fit_all_positions_and_predict_on_an_unseen_mask(self):
        images = stripe_pairs(12, torch.Generator().manual_seed(29)).flatten(0, 1)

        def view(mask):
            context, target = mask
            brightness, rows = row_context_features(images, context, target)
            indices = torch.tensor(target).expand(len(images), -1)
            base = torch.zeros_like(rows).unsqueeze(-1)
            return FrozenView(indices, brightness, rows, (3 * rows).unsqueeze(-1), base)

        views = [view(mask) for mask in CALIBRATION_MASKS]
        fitting = fit_row_readouts(views)
        torch.testing.assert_close(fitting.jepa_row, fitting.brightness_row)
        checkerboard = (CHECKERBOARD, CHECKERBOARD_TARGET)
        self.assertNotIn(checkerboard, CALIBRATION_MASKS)
        score = view(checkerboard)
        result = apply_row_ridge(fitting.jepa_row, score.row_features, score.indices, score.prediction)
        torch.testing.assert_close(result, score.teacher, rtol=0.005, atol=0)
        self.assertEqual((16, 1), fitting.jepa_row.shape)
