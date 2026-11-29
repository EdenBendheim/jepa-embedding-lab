from types import SimpleNamespace
import unittest

import torch

from jepa_lab.embeddings import random_encoder
from jepa_lab.model import ModelConfig

from experiments.multiblock_audit_masks import balanced_masks
from experiments.multiblock_color_panel import measure_color_panel


class ColorPanelTests(unittest.TestCase):
    def test_one_read_per_row_with_donors_from_outside_inference_batch(self):
        torch.set_num_threads(1)
        model = random_encoder(ModelConfig(patch_dim=48, embedding_dim=8), 29)
        images = torch.zeros(5, 3, 32, 32, dtype=torch.uint8)
        images[1:3] = 100
        images[4] = 200
        seen = []

        def read(indices):
            seen.extend(indices)
            return images[list(indices)], None

        data = SimpleNamespace(read=read, indices=range(5))
        errors, distances = measure_color_panel(data, list(range(5)), {'random': model},
                                                balanced_masks(2601)[:1], batch_size=2,
                                                donor_count=1, donor_seed=11)
        self.assertEqual(seen, list(range(5)))
        self.assertEqual(float(distances['near'][0, 0]), 0.)
        for matrix in errors.values():
            self.assertEqual((1, 5, 4), matrix.shape)
            self.assertAlmostEqual(float(matrix[0, 0, 0]), float(matrix[0, 0, 1]), places=6)
