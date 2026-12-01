from types import SimpleNamespace
import unittest

import torch

from experiments.multiblock_audit_masks import balanced_masks
from experiments.multiblock_regional_panel import measure_regional_panel
from jepa_lab.embeddings import random_encoder
from jepa_lab.model import ModelConfig


class RegionalPanelTests(unittest.TestCase):
    def test_single_read_and_shared_donors_for_an_identical_image_pair(self):
        torch.set_num_threads(1)
        model = random_encoder(ModelConfig(patch_dim=48, embedding_dim=8), 29)
        images = torch.zeros(3, 3, 32, 32, dtype=torch.uint8)
        images[1] = 200
        seen = []

        def read(rows):
            seen.extend(rows)
            return images[list(rows)], None

        data = SimpleNamespace(indices=range(3), read=read)
        errors, _, donors = measure_regional_panel(
            data, [0, 1, 2], {'random': model}, balanced_masks(2601)[:1], batch_size=2,
            donor_count=1, shuffle_seed=3002)
        self.assertEqual(seen, [0, 1, 2])
        self.assertTrue(all(int(offsets[0, 0]) == 2 for offsets in donors.values()))
        for matrix in errors.values():
            self.assertEqual(matrix.shape, (1, 3, 4))
            torch.testing.assert_close(matrix[0, 0], matrix[0, 0, 0].expand(4))
