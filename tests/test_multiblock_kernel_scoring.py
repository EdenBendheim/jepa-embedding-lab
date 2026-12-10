import unittest

import torch

from experiments.multiblock_color_readout import RGB_SOURCE, VIEWS
from experiments.multiblock_kernel_scoring import _fold_logits, _rgb_kernel, compare_kernel_readouts
from jepa_lab.analysis.spatial_evaluation import stratified_folds
from jepa_lab.ridge import RidgeConfig


class RegionalKernelTests(unittest.TestCase):
    def test_centered_color_kernel_and_constant_control(self):
        fit = torch.tensor([[0.], [1.], [3.]], dtype=torch.float64)
        held = torch.tensor([[1.], [10.]], dtype=torch.float64)
        fit_kernel, held_kernel = _rgb_kernel(fit, held)
        torch.testing.assert_close(fit_kernel.mean(dim=0), torch.zeros(3, dtype=fit.dtype))
        torch.testing.assert_close(fit_kernel.diagonal().mean(), fit.new_tensor(1.))
        torch.testing.assert_close(fit_kernel[1], held_kernel[0])
        torch.testing.assert_close(torch.stack(_rgb_kernel(fit[:2] * 0, held)),
                                  fit.new_zeros((2, 2, 2)))

    def test_fitting_predictions_cannot_depend_on_other_scoring_rows_or_labels(self):
        rng = torch.Generator().manual_seed(29)
        rgb = torch.rand(50, 24, generator=rng)
        embeddings = {'encoder': torch.rand(50, 10, generator=rng)}
        labels = torch.arange(10).repeat(5)
        fitting = torch.arange(len(labels)) < 40
        projection, classifier = RidgeConfig(.01), RidgeConfig(.1)
        reference = _fold_logits(rgb, embeddings, labels, fitting, projection, classifier)
        rgb[-1] = 900
        embeddings['encoder'][-1] = -900
        labels[~fitting] = 0
        updated = _fold_logits(rgb, embeddings, labels, fitting, projection, classifier)
        for name in reference:
            torch.testing.assert_close(reference[name][:-1], updated[name][:-1], rtol=0, atol=0)

    def test_scores_condition_matched_random_and_zero_residual_controls(self):
        labels = torch.arange(10).repeat(5)
        folds = stratified_folds(labels)
        signal = torch.nn.functional.one_hot(labels, 10).float()
        panel = {}
        for view in VIEWS:
            panel[f'{RGB_SOURCE}/{view}'] = torch.zeros((len(labels), 24))
            panel[f'29/random/{view}'] = torch.zeros_like(signal)
            panel[f'29/position_margin/{view}'] = torch.ones_like(signal)
            panel[f'29/prediction_only/{view}'] = signal
        report = compare_kernel_readouts(panel, labels, folds, (29,), projection_alpha=.01, classifier_alpha=.1)
        for view in VIEWS:
            result = report[view]
            self.assertEqual(0, result['combined_vs_rbf_rgb']['29/position_margin']['predictions_changed'])
            paired = result['combined_vs_matched_random']['29/prediction_only']
            self.assertEqual((5, 50, 45, 0),
                             (paired['baseline_correct'], paired['candidate_correct'],
                              paired['recovered'], paired['regressed']))
        del panel['29/random/mean_rgb']
        with self.assertRaisesRegex(ValueError, 'every declared encoder'):
            compare_kernel_readouts(panel, labels, folds, (29,), projection_alpha=.01, classifier_alpha=.1)
