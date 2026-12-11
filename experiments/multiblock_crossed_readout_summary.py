"""Report paired readout results and the projection-by-classifier interaction."""

from statistics import mean

from experiments.multiblock_color_readout import RGB_SOURCE, VIEWS
from experiments.multiblock_color_readout_scoring import ARMS
from experiments.multiblock_crossed_readout import HEADS, PROJECTIONS, crossed_readout_predictions
from experiments.multiblock_spatial_scoring import _pair
from jepa_lab.ridge import RidgeConfig


def _net(pair):
    return pair['recovered'] - pair['regressed']


def summarize_crossed_readouts(labels, controls, predictions, seeds):
    """Measure changes in trained-minus-matched-random accuracy on identical rows."""
    sources = {f'{seed}/{arm}' for seed in seeds for arm in ARMS}
    if (not seeds or len(set(seeds)) != len(seeds) or controls.keys() != set(HEADS)
            or predictions.keys() != {(projection, head) for projection in PROJECTIONS for head in HEADS}
            or any(cell.keys() != sources for cell in predictions.values())):
        raise ValueError('Use the full crossed panel with the matching random encoders')
    cells = {}
    for projection in PROJECTIONS:
        cells[projection] = {}
        for head in HEADS:
            cell = predictions[projection, head]
            rgb_pairs = {source: _pair(labels, controls[head], values) for source, values in cell.items()}
            matched = {f'{seed}/{arm}': _pair(labels, cell[f'{seed}/random'], cell[f'{seed}/{arm}'])
                       for seed in seeds for arm in ARMS[:2]}
            cells[projection][head] = dict(vs_rgb=rgb_pairs, vs_matched_random=matched, mean_accuracy={
                arm: mean(rgb_pairs[f'{seed}/{arm}']['candidate_correct'] for seed in seeds) / len(labels)
                for arm in ARMS
            })

    effects = {}
    for source in cells['quadratic']['quadratic_columns']['vs_matched_random']:
        quadratic_column = _net(cells['quadratic']['quadratic_columns']['vs_matched_random'][source])
        quadratic_kernel = _net(cells['quadratic']['additive_kernel']['vs_matched_random'][source])
        rbf_column = _net(cells['rbf']['quadratic_columns']['vs_matched_random'][source])
        rbf_kernel = _net(cells['rbf']['additive_kernel']['vs_matched_random'][source])
        effects[source] = dict(
            projection_at_columns=rbf_column - quadratic_column,
            projection_at_kernel=rbf_kernel - quadratic_kernel,
            head_after_quadratic=quadratic_kernel - quadratic_column,
            head_after_rbf=rbf_kernel - rbf_column,
            interaction=(rbf_kernel - quadratic_kernel) - (rbf_column - quadratic_column),
        )
    average = {
        arm: {effect: mean(effects[f'{seed}/{arm}'][effect] for seed in seeds) / len(labels)
              for effect in effects[f'{seeds[0]}/{arm}']}
        for arm in ARMS[:2]
    }
    return dict(color_correct={head: int((values == labels).sum()) for head, values in controls.items()},
                cells=cells, matched_effects_correct_count=effects, mean_matched_effects=average)


def compare_crossed_readouts(panel, labels, folds, seeds, *, projection_alpha, classifier_alpha):
    sources = [f'{seed}/{arm}' for seed in seeds for arm in ARMS]
    expected = {f'{source}/{view}' for source in (*sources, RGB_SOURCE) for view in VIEWS}
    if not seeds or len(seeds) != len(set(seeds)) or panel.keys() != expected:
        raise ValueError('Use every declared encoder and RGB control on every view')
    projection, classifier = RidgeConfig(projection_alpha), RidgeConfig(classifier_alpha)
    reports = {}
    for view in VIEWS:
        rgb = panel[f'{RGB_SOURCE}/{view}']
        embeddings = {source: panel[f'{source}/{view}'] for source in sources}
        controls, predictions = crossed_readout_predictions(
            rgb, embeddings, labels, folds, projection=projection, classifier=classifier)
        reports[view] = summarize_crossed_readouts(labels, controls, predictions, seeds)
    return reports
