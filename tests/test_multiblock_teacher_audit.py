from types import SimpleNamespace
import unittest

import torch

from experiments.multiblock_audit_masks import balanced_masks
from experiments.multiblock_teacher_audit import measure_teacher_panel, relabeled_teacher_tokens
from experiments.multiblock_teacher_views import half_grid_relabel
from jepa_lab.embeddings import random_encoder
from jepa_lab.model import ModelConfig, scaled_positions


class TeacherPanelTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.model = random_encoder(ModelConfig(patch_dim=48, embedding_dim=16), 29)

    def test_relabel_changes_only_coordinate_codes_with_target_identity_restored(self):
        patches = torch.randn(2, 64, 48, generator=torch.Generator().manual_seed(42))
        teacher = self.model.target_encoder
        _, mapping = half_grid_relabel(patches)
        with torch.inference_mode():
            expected = teacher.blocks(teacher.projection(patches)
                + scaled_positions(teacher.positions, mapping, teacher.config.position_scale))
            actual = relabeled_teacher_tokens(self.model, patches)
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)

    def test_shared_mask_panel_reads_once_and_neutral_view_has_no_image_gap(self):
        images = torch.randint(0, 256, (4, 3, 32, 32), dtype=torch.uint8,
                               generator=torch.Generator().manual_seed(41))
        reads = []

        def read(indices):
            reads.extend(indices)
            return images[list(indices)], None

        data = SimpleNamespace(read=read, indices=range(4))
        masks = balanced_masks(2601)
        rng = torch.get_rng_state()
        report = measure_teacher_panel(data, list(range(4)), {'random': self.model}, masks, batch_size=2)
        self.assertEqual([0, 1, 2, 3], reads)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        views = report['random']
        self.assertEqual([0, 1, 2, 3], [row['mask'] for row in views['original']])
        self.assertTrue(all('relabel_gap' in row['contrasts'] for row in views['original']))
        self.assertTrue(all(abs(row['contrasts']['image_gap']) < 1e-12 for row in views['neutral']))
        with self.assertRaises(ValueError):
            measure_teacher_panel(data, [0, 1, 3, 4], {'random': self.model}, masks, batch_size=2)
        self.assertEqual([0, 1, 2, 3], reads)
