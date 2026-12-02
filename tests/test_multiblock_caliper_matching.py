import unittest

import torch

from experiments.multiblock_caliper_matching import match_within_global_bins


class GlobalBinMatchingTests(unittest.TestCase):
    def test_pairs_never_cross_bins_and_excludes_rows_without_support(self):
        colors = torch.tensor([0., .012, .014, .032, .039, .5], dtype=torch.float64)
        global_rgb = colors[:, None].expand(-1, 3)
        features = torch.tensor([0., .45, .20, .25, .80, 0.])[:, None].expand(-1, 24)
        anchors, donors = match_within_global_bins(global_rgb, features, count=2, cap=.05, width=.01)
        self.assertNotIn(5, anchors.tolist())
        first = anchors.tolist().index(0)
        self.assertEqual(donors['regional_near'][first].tolist(), [2, 3])
        self.assertEqual(donors['regional_far'][first].tolist(), [1, 4])
        for i, anchor in enumerate(anchors):
            near, far = (donors[name][i] for name in ('regional_near', 'regional_far'))
            self.assertEqual(len(set(near.tolist() + far.tolist())), 4)
            self.assertTrue((near != anchor).all() and (far != anchor).all())
            self.assertTrue(torch.equal(((colors[near]-colors[anchor]).abs()/.01).floor(),
                                        ((colors[far]-colors[anchor]).abs()/.01).floor()))

    def test_empty_support_keeps_explicit_tensor_shapes(self):
        values = torch.tensor([0., .5, 1.])[:, None]
        anchors, donors = match_within_global_bins(values.expand(-1, 3), values.expand(-1, 24),
                                                  count=1, cap=.02, width=.01)
        self.assertEqual(tuple(anchors.shape), (0,))
        self.assertEqual(tuple(donors['regional_near'].shape), (0, 1))
