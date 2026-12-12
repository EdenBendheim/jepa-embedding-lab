import unittest

import torch

from experiments.multiblock_color_readout import RGB_SOURCE
from experiments.multiblock_edge_panel import VIEWS
from experiments.run_multiblock_edges_20261211 import verify_controls


class EdgeRunTests(unittest.TestCase):
    def test_cache_original_anchor_rejects_independent_changes(self):
        originals = {f'{RGB_SOURCE}/original': torch.ones(20, 24), '29/random/original': torch.ones(20, 8)}
        panel = originals | {f'{RGB_SOURCE}/{VIEWS[1]}': originals[f'{RGB_SOURCE}/original'].clone()}
        verify_controls(panel, originals)
        with self.assertRaisesRegex(ValueError, 'verified December 6 tensors'):
            verify_controls(panel | {'29/random/original': torch.zeros(20, 8)}, originals)
        with self.assertRaisesRegex(ValueError, 'differs between views'):
            verify_controls(panel | {f'{RGB_SOURCE}/{VIEWS[1]}': torch.zeros(20, 24)}, originals)
