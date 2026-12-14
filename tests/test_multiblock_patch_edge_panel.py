from types import SimpleNamespace
import unittest

import torch

from experiments.multiblock_color_readout import RGB_SOURCE
from experiments.multiblock_edge_features import quadrant_edge_statistics
from experiments.multiblock_edge_panel import EDGE_SOURCE, VIEWS
from experiments.multiblock_patch_edge_panel import BOUNDARY, INTERIOR, extract_patch_panel, verify_patch_panel
from experiments.multiblock_quadrant_shuffle import shuffle_within_quadrants
from jepa_lab.analysis.color_statistics import quadrant_rgb_statistics


class PatchEdgePanelTests(unittest.TestCase):
    def test_reads_exact_fitting_order_and_matches_the_predecessor_shuffle(self):
        images = torch.randint(0, 256, (4, 3, 32, 32), dtype=torch.uint8,
                               generator=torch.Generator().manual_seed(29))
        indices, labels, reads = [3, 1, 0], [1, 8, 2, 7], []
        seeds = (3002, 3003, 3004)
        selected = images[indices]
        reference = {
            f'{RGB_SOURCE}/original': quadrant_rgb_statistics(selected),
            f'{EDGE_SOURCE}/original': quadrant_edge_statistics(selected),
            f'{EDGE_SOURCE}/{VIEWS[1]}': quadrant_edge_statistics(
                shuffle_within_quadrants(selected, indices, seed=seeds[0])),
        }

        def read(batch):
            reads.extend(batch)
            return images[batch], torch.tensor([labels[index] for index in batch])

        data = SimpleNamespace(indices=range(4), labels=labels, read=read)
        panel = extract_patch_panel(data, indices, reference, seeds, batch_size=2)
        self.assertEqual(indices, reads)
        self.assertTrue(torch.equal(panel[f'{INTERIOR}/original'], panel[f'{INTERIOR}/shuffle_3004']))
        self.assertFalse(torch.equal(panel[f'{BOUNDARY}/original'], panel[f'{BOUNDARY}/shuffle_3004']))
        wrong = panel | {f'{EDGE_SOURCE}/shuffle_3002': panel[f'{EDGE_SOURCE}/shuffle_3003']}
        with self.assertRaisesRegex(ValueError, 'December 11 anchor'):
            verify_patch_panel(wrong, reference, seeds)
