import unittest

import torch

from experiments.multiblock_color_readout import RGB_SOURCE, VIEWS
from experiments.multiblock_crossed_readout import HEADS, PROJECTIONS
from experiments.multiblock_crossed_readout_summary import compare_crossed_readouts, summarize_crossed_readouts
from jepa_lab.analysis.spatial_evaluation import stratified_folds


class CrossedReadoutSummaryTests(unittest.TestCase):
    def test_contrasts_use_the_matched_random_gap_in_each_cell(self):
        labels = torch.arange(10).repeat(2)

        def with_score(count):
            prediction = (labels + 1) % 10
            prediction[:count] = labels[:count]
            return prediction

        controls = {head: with_score(8) for head in HEADS}
        counts = [(4, 5), (10, 8), (7, 10), (9, 11)]
        cells = {
            (projection, head): {'29/random': with_score(random), '29/position_margin': with_score(random),
                                 '29/prediction_only': with_score(trained)}
            for (projection, head), (trained, random) in zip(
                ((p, h) for p in PROJECTIONS for h in HEADS), counts, strict=True)
        }
        report = summarize_crossed_readouts(labels, controls, cells, (29,))
        expected = dict(projection_at_columns=-2, projection_at_kernel=-4,
                        head_after_quadratic=3, head_after_rbf=1, interaction=-2)
        self.assertEqual(expected, report['matched_effects_correct_count']['29/prediction_only'])
        self.assertEqual({key: value / len(labels) for key, value in expected.items()},
                         report['mean_matched_effects']['prediction_only'])
        del cells['quadratic', 'additive_kernel']['29/random']
        with self.assertRaisesRegex(ValueError, 'matching random'):
            summarize_crossed_readouts(labels, controls, cells, (29,))

    def test_all_four_heads_use_residual_signal_on_matching_folds(self):
        labels = torch.arange(10).repeat(5)
        signal = torch.nn.functional.one_hot(labels, 10).float()
        panel = {}
        for view in VIEWS:
            panel[f'{RGB_SOURCE}/{view}'] = torch.zeros((len(labels), 24))
            panel[f'29/random/{view}'] = panel[f'29/position_margin/{view}'] = torch.zeros_like(signal)
            panel[f'29/prediction_only/{view}'] = signal
        reports = compare_crossed_readouts(panel, labels, stratified_folds(labels), (29,),
                                           projection_alpha=.01, classifier_alpha=.1)
        for view in VIEWS:
            for projection in PROJECTIONS:
                for head in HEADS:
                    cell = reports[view]['cells'][projection][head]
                    pair = cell['vs_matched_random']['29/prediction_only']
                    self.assertEqual((5, 50, 45, 0), (pair['baseline_correct'], pair['candidate_correct'],
                                                     pair['recovered'], pair['regressed']))
