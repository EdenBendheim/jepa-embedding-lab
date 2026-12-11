import unittest

import torch

from experiments.multiblock_crossed_readout import HEADS, PROJECTIONS, crossed_readout_predictions
from experiments.multiblock_kernel_scoring import _fold_logits
from experiments.multiblock_regional_residual import regional_rgb_basis
from experiments.multiblock_regional_residual_scoring import _predict_residuals
from jepa_lab.analysis.spatial_evaluation import crossfit_ridge, stratified_folds
from jepa_lab.ridge import RidgeConfig


class CrossedReadoutTests(unittest.TestCase):
    def test_original_combinations_preserve_every_prediction(self):
        generator = torch.Generator().manual_seed(27)
        rgb = torch.rand(50, 24, generator=generator)
        labels = torch.arange(10).repeat(5)
        folds = stratified_folds(labels)
        embeddings = {'synthetic': torch.rand(50, 8, generator=generator)}
        projection, classifier = RidgeConfig(.01), RidgeConfig(.1)
        controls, cells = crossed_readout_predictions(
            rgb, embeddings, labels, folds, projection=projection, classifier=classifier)
        basis = regional_rgb_basis(rgb)
        _, original_columns = _predict_residuals(basis, embeddings['synthetic'], labels, folds, projection, classifier)
        original_rgb, _ = crossfit_ridge(basis, labels, folds, config=classifier)
        torch.testing.assert_close(controls['quadratic_columns'], original_rgb)
        torch.testing.assert_close(cells['quadratic', 'quadratic_columns']['synthetic'], original_columns)
        for fold in folds.unique().tolist():
            fit = folds != fold
            original_kernel = _fold_logits(rgb, embeddings, labels, fit, projection, classifier)
            torch.testing.assert_close(controls['additive_kernel'][~fit], original_kernel['rgb_rbf'].argmax(1))
            torch.testing.assert_close(cells['rbf', 'additive_kernel']['synthetic'][~fit],
                                       original_kernel['synthetic'].argmax(1))

    def test_constant_embeddings_leave_each_color_control_unchanged(self):
        labels = torch.arange(10).repeat(5)
        rgb = torch.rand(50, 24, generator=torch.Generator().manual_seed(31))
        controls, cells = crossed_readout_predictions(
            rgb, {'constant': torch.full((50, 8), .25)}, labels, stratified_folds(labels),
            projection=RidgeConfig(.01), classifier=RidgeConfig(.1))
        self.assertEqual(set(cells), {(projection, head) for projection in PROJECTIONS for head in HEADS})
        for (_, head), predictions in cells.items():
            torch.testing.assert_close(predictions['constant'], controls[head])
