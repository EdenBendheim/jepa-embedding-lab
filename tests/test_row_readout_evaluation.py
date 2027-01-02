import unittest

import torch

from experiments.run_row_readout_20270101 import evaluate_seed, paired_panel


class RowReadoutEvaluationTests(unittest.TestCase):
    def test_both_masks_keep_paired_counts_and_brightness_is_unchanged_by_a_swap(self):
        torch.set_num_threads(1)
        calibration = paired_panel(pairs=12, seed=7)
        scoring = paired_panel(pairs=5, seed=8)
        report = evaluate_seed(29, calibration, scoring, steps=2)
        self.assertEqual(report, evaluate_seed(29, calibration, scoring, steps=2))
        self.assertEqual({'left_half', 'checkerboard'}, set(report['masks']))
        for result in report['masks'].values():
            self.assertEqual(5, result['swap']['brightness']['ties'])
            self.assertEqual(0, result['swap']['brightness']['mean_reduction'])
            for group in result.values():
                for comparison in group.values():
                    self.assertEqual(5, sum(comparison[name] for name in ('wins', 'losses', 'ties')))
            self.assertEqual(result['comparisons']['jepa_correction']['candidate_mean'],
                             result['swap']['jepa_row']['candidate_mean'])
