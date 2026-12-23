import unittest

import torch

from experiments.affine_context_baseline import reconstruct_affine
from jepa_lab.model import ModelConfig


class AffineContextBaselineTests(unittest.TestCase):
    def test_recovers_a_plane_using_only_visible_values(self):
        config = ModelConfig(rows=2, cols=2, patch_dim=2)
        clean = torch.tensor([[1., 3., 4., 6.], [2., 3., 0., 1.]]).unsqueeze(-1).expand(-1, -1, 2)
        context = torch.tensor([[0, 1, 2], [0, 1, 3]])
        observations = clean.clone()
        observations[0, 3] = 400
        observations[1, 2] = -400
        torch.testing.assert_close(reconstruct_affine(observations, context, config), clean,
                                   atol=1e-6, rtol=0)
        observations[0, 0] = torch.inf
        with self.assertRaisesRegex(ValueError, 'finite visible'):
            reconstruct_affine(observations, context, config)
