"""Score frozen encoder additions to a patch-shuffle-invariant edge baseline."""

import json
from pathlib import Path
from statistics import mean

import torch

from experiments.multiblock_color_readout_scoring import ARMS
from experiments.multiblock_edge_comparison import encoder_sources
from experiments.multiblock_edge_heads import EdgeFoldHeads
from experiments.multiblock_edge_scoring import RGB_EDGES
from experiments.multiblock_patch_edge_panel import view_names
from experiments.multiblock_patch_edge_scoring import RGB_INTERIOR, _score_source, patch_readout_features
from experiments.multiblock_patch_transfer_panel import parser, prepare_panel, verify_output_directory
from experiments.multiblock_spatial_scoring import _pair
from jepa_lab.compare import write_report
from jepa_lab.objective_run import file_sha
from jepa_lab.ridge import RidgeConfig


def compare_additions(labels, predictions, seeds):
    """Pair each encoder addition with both its low-level and random controls."""
    baseline = predictions[RGB_INTERIOR]
    vs_control = {source: _pair(labels, baseline, predictions[source]) for source in encoder_sources(seeds)}
    vs_random = {
        f'{seed}/{arm}': _pair(labels, predictions[f'{seed}/random'], predictions[f'{seed}/{arm}'])
        for seed in seeds for arm in ARMS[:2]
    }
    return dict(
        vs_within_patch=vs_control, vs_matched_random=vs_random,
        mean_accuracy={
            arm: mean(vs_control[f'{seed}/{arm}']['candidate_correct'] for seed in seeds) / len(labels)
            for arm in ARMS
        },
    )


def score_panel(args, *, replay=False):
    protocol, patch, encoders, labels, folds, identity, pilot, prior = prepare_panel(args, cache_only=True)
    views = list(view_names(protocol['seeds']))
    seeds = pilot['seeds']
    config = RidgeConfig(protocol['alpha'])
    controls = patch_readout_features(patch, protocol['seeds'])
    control_heads = EdgeFoldHeads(args.patch_directory / 'heads', controls, labels, folds,
                                  identity['patch_identity'], replay=True)
    scores, predictions = {}, {}
    for name in (RGB_INTERIOR, RGB_EDGES):
        scores[name], predictions[name] = _score_source(controls, name, views, labels, folds, config, control_heads)
        if scores[name] != prior['sources'][name]:
            raise ValueError(f'Saved control differs from the patch-edge report for {name}')
    if any(prior['head_states_sha256'].get(key) != sha for key, sha in control_heads.states.items()):
        raise ValueError('Low-level control head differs from its pinned predecessor state')
    within = predictions[RGB_INTERIOR]
    if any(not torch.equal(within['original'], within[view][mode])
           for view in views[1:] for mode in ('transfer', 'refit')):
        raise ValueError('The within-patch baseline changed predictions under shuffling')

    encoder_names = encoder_sources(seeds)
    augmented = {
        f'{name}/{view}': torch.cat((controls[f'{RGB_INTERIOR}/{view}'], encoders[f'{name}/{view}']), dim=1)
        for name in encoder_names for view in views
    }
    identity['scoring_sha256'] = file_sha(Path(__file__))
    augmented_heads = EdgeFoldHeads(args.directory / 'heads', augmented, labels, folds, identity, replay=replay)
    for name in encoder_names:
        scores[name], predictions[name] = _score_source(augmented, name, views, labels, folds, config, augmented_heads)

    included = (RGB_INTERIOR, *encoder_names)
    original = compare_additions(labels, {name: predictions[name]['original'] for name in included}, seeds)
    shuffles = {
        view: {
            mode: compare_additions(labels, {name: predictions[name][view][mode] for name in included}, seeds)
            for mode in ('transfer', 'refit')
        }
        for view in views[1:]
    }
    report = dict(identity=identity, rows=len(labels), seed_order=seeds, views=views,
                  alpha=config.alpha, readout_scores=scores, original_comparisons=original,
                  shuffle_comparisons=shuffles, control_states_sha256=control_heads.states,
                  addition_states_sha256=augmented_heads.states)
    return report, augmented_heads.fitted


def run(args):
    verify_output_directory(args)
    output = args.directory / 'audit.json'
    if args.replay and not output.is_file():
        raise ValueError('Replay requires the original patch transfer report')
    report, fitted = score_panel(args, replay=args.replay)
    if output.exists():
        if json.loads(output.read_text()) != report:
            raise ValueError('Patch transfer results differ from the retained report')
    else:
        write_report(output, report)
    return dict(report=str(output), control_heads=len(report['control_states_sha256']),
                addition_heads=len(report['addition_states_sha256']), fitted=fitted)


def main():
    cli = parser()
    cli.description = __doc__
    cli.add_argument('--replay', action='store_true')
    torch.set_num_threads(1)
    try:
        print(json.dumps(run(cli.parse_args())))
    except (KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
        cli.error(str(exc))


if __name__ == '__main__':
    main()
