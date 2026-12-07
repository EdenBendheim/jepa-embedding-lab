"""Separate cross-view head transfer from same-view class readout."""

from statistics import mean

from experiments.multiblock_color_readout import RGB_SOURCE, VIEWS
from experiments.multiblock_spatial_scoring import _pair, _score_views
from jepa_lab.analysis.spatial_evaluation import crossfit_ridge
from jepa_lab.ridge import RidgeConfig


ARMS = ('prediction_only', 'position_margin', 'random')


def score_color_views(features, labels, folds, config):
    """Fit each original-fold head once, then fit controls on the altered views."""
    alternatives = {view: features[view] for view in VIEWS if view != 'original'}
    result, transferred = _score_views(features['original'], alternatives, labels, folds, config)
    matched = {'original': transferred['original']}
    refitted = {}
    for view, values in alternatives.items():
        matched[view], score = crossfit_ridge(values, labels, folds, config=config)
        refitted[view] = dict(score=score, paired_vs_original=_pair(labels, matched['original'], matched[view]))
    result['refitted'] = refitted
    return result, matched


def compare_color_readouts(panel, labels, folds, seeds, *, alpha):
    """Evaluate each frozen source against its matching random and RGB controls."""
    groups = {arm: [f'{seed}/{arm}' for seed in seeds] for arm in ARMS} | {RGB_SOURCE: [RGB_SOURCE]}
    sources = [source for members in groups.values() for source in members]
    expected = {f'{name}/{view}' for name in sources for view in VIEWS}
    if not seeds or len(set(seeds)) != len(seeds) or set(panel) != expected:
        raise ValueError('Use the same views for all declared sources and seeds')
    reports, matched = {}, {}
    config = RidgeConfig(alpha)
    for source in sources:
        views = {view: panel[f'{source}/{view}'] for view in VIEWS}
        reports[source], matched[source] = score_color_views(views, labels, folds, config)

    pairs = {}
    for seed in seeds:
        for arm in ARMS[:2]:
            key = f'{seed}/{arm}'
            pairs[key] = {
                view: dict(vs_random=_pair(labels, matched[f'{seed}/random'][view], matched[key][view]),
                           vs_rgb=_pair(labels, matched[RGB_SOURCE][view], matched[key][view]))
                for view in VIEWS
            }
    accuracy = {}
    for arm, members in groups.items():
        accuracy[arm] = {'original': {'original_head': mean(reports[src]['original']['accuracy'] for src in members)}}
        for view in VIEWS[1:]:
            accuracy[arm][view] = dict(
                original_head=mean(reports[src]['transfer'][view]['candidate_correct'] / len(labels)
                                   for src in members),
                same_view_head=mean(reports[src]['refitted'][view]['score']['accuracy'] for src in members))
    return dict(sources=reports, same_view_paired=pairs, mean_accuracy=accuracy)
