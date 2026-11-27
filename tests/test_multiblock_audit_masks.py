import random
import unittest

from experiments.multiblock_audit_masks import balanced_masks


class BalancedAuditMaskTests(unittest.TestCase):
    def test_every_target_position_occurs_once_and_context_geometry_is_fixed(self):
        rng_before = random.getstate()
        masks = balanced_masks(2601)
        self.assertEqual(len(masks), 4)
        self.assertEqual(sorted(slot for mask in masks for block in mask.blocks for slot in block), list(range(64)))
        for mask in masks:
            self.assertEqual((36, 4, 12), (len(mask.context), len(mask.blocks), len(mask.unused)))
            self.assertTrue(all(len(block) == 4 for block in mask.blocks))
        self.assertEqual(masks, balanced_masks(2601))
        self.assertNotEqual(masks, balanced_masks(2602))
        self.assertEqual(rng_before, random.getstate())

    def test_invalid_seed_is_refused(self):
        for seed in (True, -1, 2**63):
            with self.subTest(seed=seed), self.assertRaises(ValueError):
                balanced_masks(seed)
