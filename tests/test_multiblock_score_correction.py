import unittest

import torch
from torch.nn.functional import one_hot

from experiments.multiblock_score_correction import fit_score_correction
from jepa_lab.ridge import RidgeConfig


class ScoreCorrectionTests(unittest.TestCase):
    def test_zero_residual_keeps_the_original_scores(self):
        labels = torch.arange(10).repeat(2)
        features = torch.eye(10).repeat(2, 1)
        original = one_hot(labels, 10).float()
        fit = fit_score_correction(features, labels, original, RidgeConfig(.1))
        self.assertTrue(torch.equal(original, original + fit.logits(features)))

    def test_learns_the_score_residual_without_mutating_the_baseline(self):
        labels = torch.arange(10).repeat(2)
        features = torch.eye(10).repeat(2, 1)
        baseline = torch.roll(features, shifts=1, dims=1)
        saved = baseline.clone()
        fit = fit_score_correction(features, labels, baseline, RidgeConfig(.1))
        self.assertTrue(torch.equal((baseline + fit.logits(features)).argmax(1), labels))
        self.assertTrue(torch.equal(baseline, saved))
        with self.assertRaisesRegex(ValueError, 'aligned to labels'):
            fit_score_correction(features, labels, baseline[:-1], RidgeConfig(.1))

    def test_matches_primal_solution_with_more_columns_than_rows(self):
        labels = torch.arange(10).repeat(2)
        features = torch.randn(20, 32, generator=torch.Generator().manual_seed(29))
        baseline = torch.zeros(20, 10)
        fit = fit_score_correction(features, labels, baseline, RidgeConfig(.1))
        normalized = ((features - fit.mean) / fit.scale).double()
        centered = normalized - normalized.mean(0)
        target = one_hot(labels, 10).double()
        expected = torch.linalg.solve(centered.T @ centered + 2 * torch.eye(32, dtype=torch.double),
                                      centered.T @ (target - target.mean(0)))
        torch.testing.assert_close(fit.weight, expected.T.float())
