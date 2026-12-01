import unittest

from experiments.multiblock_regional_reference import verify_global_reference


class RegionalReferenceTests(unittest.TestCase):
    def test_checks_both_frozen_scores_and_rms_conversion(self):
        original = dict(own_mean=.2, gaps={'global_mean': {'mean': .3, 'fraction_positive': .4}})
        summary = dict(seed_scores={'29/model': {'original': original}})
        reference = dict(seed_scores={'29/model/original': {
            'mean_error': {'own': .2}, 'mean_gap': {'near': .3}, 'fraction_positive': {'near': .4},
        }}, color_distances={'near': {'mean': .09, 'p90': .12}})
        from math import sqrt
        distances = {key: value / sqrt(3) for key, value in reference['color_distances']['near'].items()}
        balance = dict(distances={'global_mean': {'global_mean': distances}})
        verify_global_reference(summary, balance, reference)
        original['own_mean'] += .01
        with self.assertRaisesRegex(ValueError, 'scores changed'):
            verify_global_reference(summary, balance, reference)
        original['own_mean'] = .2
        distances['p90'] = .12
        with self.assertRaisesRegex(ValueError, 'donor distances changed'):
            verify_global_reference(summary, balance, reference)
