"""Fit and replay color and texture controls on the original classifier folds."""

import json
from pathlib import Path

import torch

from experiments.multiblock_edge_heads import EdgeFoldHeads
from experiments.multiblock_edge_scoring import RGB_EDGES
from experiments.multiblock_patch_distribution_panel import distribution_parser, prepare_panel, verify_destination
from experiments.multiblock_patch_edge_panel import view_names
from experiments.multiblock_patch_edge_scoring import RGB_INTERIOR, _score_source, patch_readout_features
from experiments.multiblock_patch_statistics import PATCH_COLOR, PATCH_TEXTURE
from experiments.multiblock_spatial_scoring import _pair
from jepa_lab.compare import write_report
from jepa_lab.objective_run import file_sha
from jepa_lab.ridge import RidgeConfig


COLOR = 'rgb_within_edges_and_color_distribution'
TEXTURE = 'rgb_within_edges_and_texture_distribution'
FULL = 'rgb_within_edges_and_patch_distributions'


def low_level_features(within, statistics):
    """Add each declared feature family individually and jointly."""
    color = statistics[PATCH_COLOR]
    texture = statistics[PATCH_TEXTURE]
    return {
        f'{COLOR}/original': torch.cat((within, color), dim=1),
        f'{TEXTURE}/original': torch.cat((within, texture), dim=1),
        f'{FULL}/original': torch.cat((within, color, texture), dim=1),
    }


def score_low_level(args, prepared, *, replay=False):
    protocol, patch, statistics, labels, folds, identity, prior = prepared
    views = view_names(protocol['seeds'])
    config = RidgeConfig(protocol['alpha'])
    features = patch_readout_features(patch, protocol['seeds'])
    original_heads = EdgeFoldHeads(args.patch_directory / 'heads', features, labels, folds,
                                   identity['patch_identity'], replay=True)
    scores, predictions = {}, {}
    for source in (RGB_INTERIOR, RGB_EDGES):
        scores[source], predictions[source] = _score_source(
            features, source, views, labels, folds, config, original_heads)
        if scores[source] != prior['sources'][source]:
            raise ValueError(f'The retained patch-edge report differs for {source}')
    if any(prior['head_states_sha256'].get(key) != sha for key, sha in original_heads.states.items()):
        raise ValueError('An archived patch-edge head differs from its pinned digest')

    within = predictions[RGB_INTERIOR]['original']
    if any(not torch.equal(within, predictions[RGB_INTERIOR][view]['transfer']) for view in views[1:]):
        raise ValueError('Within-patch predictions changed under shuffling')
    ablations = low_level_features(features[f'{RGB_INTERIOR}/original'], statistics)
    control_identity = identity | dict(control_code_sha256=file_sha(Path(__file__)))
    heads = EdgeFoldHeads(args.directory / 'control-heads', ablations, labels, folds, control_identity, replay=replay)
    comparisons = {}
    pooled = predictions[RGB_EDGES]
    for source in (COLOR, TEXTURE, FULL):
        scores[source], predictions[source] = _score_source(
            ablations, source, ('original',), labels, folds, config, heads)
        current = predictions[source]['original']
        comparisons[source] = dict(
            vs_within=_pair(labels, within, current),
            vs_pooled_original=_pair(labels, pooled['original'], current),
            vs_pooled_transfer={view: _pair(labels, pooled[view]['transfer'], current) for view in views[1:]},
        )

    report = dict(identity=control_identity, rows=len(labels), scores=scores, comparisons=comparisons,
                  archive_heads=original_heads.states, control_heads=heads.states)
    return report, predictions, heads.fitted


def run_low_level(args, prepared, *, replay=False):
    path = args.directory / 'controls.json'
    if replay and not path.is_file():
        raise ValueError('Replay requires the original low-level control report')
    report, predictions, fitted = score_low_level(args, prepared, replay=replay)
    if path.exists():
        if json.loads(path.read_text()) != report:
            raise ValueError('Low-level control replay differs from the saved report')
    else:
        write_report(path, report)
    return report, predictions, fitted


def main():
    cli = distribution_parser()
    cli.description = __doc__
    cli.add_argument('--replay', action='store_true')
    args = cli.parse_args()
    torch.set_num_threads(1)
    try:
        verify_destination(args)
        report, _, fitted = run_low_level(args, prepare_panel(args, cache_only=True), replay=args.replay)
        print(json.dumps(dict(rows=report['rows'], fitted=fitted,
                              control_heads=len(report['control_heads']), archive_heads=len(report['archive_heads']))))
    except (KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
        cli.error(str(exc))


if __name__ == '__main__':
    main()
