from copy import deepcopy
import unittest

from experiments.multiblock_color_readout import RGB_SOURCE
from experiments.multiblock_edge_scoring import RGB_EDGES
from experiments.multiblock_patch_edge_scoring import score_patch_readouts
from experiments.run_multiblock_patch_edges_20261213 import verify_predecessor
from test_multiblock_patch_edge_scoring import patch_fixture


class PatchEdgeRunTests(unittest.TestCase):
    def test_reference_check_rejects_paired_detail_drift_with_equal_accuracy(self):
        features, labels, folds, seeds = patch_fixture()
        results, _ = score_patch_readouts(features, labels, folds, seeds, alpha=.1)
        previous = {'frozen': {'sources': {}}}
        for source in (RGB_SOURCE, RGB_EDGES):
            row = results[source]
            shuffle = row['shuffles']['shuffle_3002']
            previous['frozen']['sources'][source] = deepcopy(dict(
                original=row['original'], shuffled_refit=shuffle['refit'],
                transfer_vs_original=shuffle['transfer_vs_original'], refit_vs_transfer=shuffle['refit_vs_transfer']))
        verify_predecessor(results, previous, 'shuffle_3002')
        previous['frozen']['sources'][RGB_EDGES]['transfer_vs_original']['per_class'][0]['regressed'] += 1
        with self.assertRaisesRegex(ValueError, 'December 11 readout differs'):
            verify_predecessor(results, previous, 'shuffle_3002')
