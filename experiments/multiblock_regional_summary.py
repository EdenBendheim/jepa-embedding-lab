"""Report fixed-row donor gaps and within-image paired changes."""

from statistics import mean

from experiments.multiblock_regional_colors import MATCHES
from experiments.multiblock_regional_panel import VIEWS


def _distribution(values):
    return dict(mean=float(values.mean()), fraction_positive=float((values > 0).double().mean()))


def summarize_regional_errors(errors):
    seeds = {}
    for full_name, matrix in errors.items():
        model, view = full_name.rsplit('/', 1)
        averaged = matrix.mean(dim=0)
        gaps = averaged[:, 1:] - averaged[:, :1]
        seeds.setdefault(model, {})[view] = {
            'own_mean': float(averaged[:, 0].mean()),
            'gaps': {match: _distribution(column) for match, column in zip(MATCHES, gaps.T, strict=True)},
            'moments_minus_global': _distribution(gaps[:, 2] - gaps[:, 0]),
        }
    for model, report in seeds.items():
        original, shuffled = (errors[f'{model}/{view}'].mean(dim=0) for view in VIEWS)
        paired = (shuffled[:, 1:] - shuffled[:, :1]) - (original[:, 1:] - original[:, :1])
        report['shuffle_minus_original'] = {
            match: _distribution(column) for match, column in zip(MATCHES, paired.T, strict=True)
        }
    arms = {}
    for arm in sorted({name.split('/')[1] for name in seeds}):
        reports = [report for model, report in seeds.items() if model.endswith(f'/{arm}')]
        arms[arm] = {view: {match: mean(report[view]['gaps'][match]['mean'] for report in reports)
                            for match in MATCHES} for view in VIEWS}
        arms[arm]['shuffle_minus_original'] = {
            match: mean(report['shuffle_minus_original'][match]['mean'] for report in reports)
            for match in MATCHES
        }
    return dict(seed_scores=seeds, arm_gap_means=arms)
