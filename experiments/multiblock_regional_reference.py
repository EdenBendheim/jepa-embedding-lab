"""Reconcile the shared global-mean condition with the November 28 audit."""

from math import isclose, sqrt


def verify_global_reference(summary, balance, reference):
    old_seeds = {key.removesuffix('/original'): value for key, value in reference['seed_scores'].items()
                 if key.endswith('/original')}
    if summary['seed_scores'].keys() != old_seeds.keys():
        raise ValueError('Global-color reference seed or arm changed')
    for name, report in summary['seed_scores'].items():
        original = report['original']
        old = old_seeds[name]
        gap = original['gaps']['global_mean']
        for observed, expected in (
            (original['own_mean'], old['mean_error']['own']),
            (gap['mean'], old['mean_gap']['near']),
            (gap['fraction_positive'], old['fraction_positive']['near']),
        ):
            if not isclose(observed, expected, rel_tol=0, abs_tol=1e-12):
                raise ValueError(f'Global-color reference scores changed for {name}')
    measured = balance['distances']['global_mean']['global_mean']
    for metric in ('mean', 'p90'):
        expected = reference['color_distances']['near'][metric] / sqrt(3)
        if not isclose(measured[metric], expected, rel_tol=0, abs_tol=1e-12):
            raise ValueError('Global-color reference donor distances changed')
