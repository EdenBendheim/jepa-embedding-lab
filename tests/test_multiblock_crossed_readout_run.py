import unittest

import torch

from experiments.multiblock_color_readout import RGB_SOURCE, VIEWS
from experiments.multiblock_color_readout_scoring import ARMS
from experiments.multiblock_crossed_readout_summary import compare_crossed_readouts
from experiments.multiblock_kernel_scoring import compare_kernel_readouts
from experiments.multiblock_regional_residual_scoring import compare_regional_residuals
from experiments.run_multiblock_crossed_readout_20261210 import verify_diagonals
from jepa_lab.analysis.spatial_evaluation import stratified_folds


class CrossedReadoutRunTests(unittest.TestCase):
    def test_reproduces_both_predecessors_and_rejects_paired_error_drift(self):
        labels = torch.arange(10).repeat(5)
        generator = torch.Generator().manual_seed(12)
        panel = {f'29/{arm}/{view}': torch.rand(50, 8, generator=generator) for view in VIEWS for arm in ARMS}
        panel.update({f'{RGB_SOURCE}/{view}': torch.rand(50, 24, generator=generator) for view in VIEWS})
        args = (panel, labels, stratified_folds(labels), (29,))
        views = compare_crossed_readouts(*args, projection_alpha=.01, classifier_alpha=.1)
        quadratic = compare_regional_residuals(*args, projection_alpha=.01, classifier_alpha=.1)
        kernel = compare_kernel_readouts(*args, projection_alpha=.01, classifier_alpha=.1)
        verify_diagonals(views, quadratic, kernel)
        counts = kernel['quadrant_mean']['combined_vs_matched_random']['29/prediction_only']
        counts['per_class'][0]['regressed'] += 1
        with self.assertRaisesRegex(ValueError, 'December 9 kernel readout differs on quadrant_mean'):
            verify_diagonals(views, quadratic, kernel)
