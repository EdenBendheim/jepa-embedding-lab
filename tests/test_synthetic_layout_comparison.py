import unittest

import torch

from experiments.run_synthetic_layout_20261228 import PANEL_SETTINGS, compare_seed, make_panel


class SyntheticLayoutComparisonTests(unittest.TestCase):
    def test_all_comparisons_share_frozen_targets_and_keep_paired_counts(self):
        torch.set_num_threads(1)
        scoring = make_panel(**PANEL_SETTINGS['scoring'])
        calibration = make_panel(**PANEL_SETTINGS['calibration'])
        rng = torch.get_rng_state()
        report = compare_seed(29, scoring, calibration, milestones=(1, 2))
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertEqual(report, compare_seed(29, scoring, calibration, milestones=(1, 2)))
        stages = report['trajectory']
        self.assertEqual([0, 1, 2], [stage['step'] for stage in stages])
        for stage in stages:
            paired = stage['paired']
            self.assertEqual({'position_only', 'brightness_only', 'affine', 'initial',
                              'layout_rotation', 'other_image'}, set(paired))
            self.assertEqual(1, len({row['candidate_mean'] for row in paired.values()}))
            for row in paired.values():
                self.assertEqual(len(scoring.images), row['wins'] + row['losses'] + row['ties'])
            for key in ('position_only', 'brightness_only', 'affine', 'initial'):
                self.assertEqual(stages[0]['paired'][key]['baseline_mean'], paired[key]['baseline_mean'])
        self.assertEqual(len(scoring.images), stages[0]['paired']['initial']['ties'])
