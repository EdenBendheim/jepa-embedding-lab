"""Compare the gain from frozen encoders over the richer patch control."""

import json
from statistics import mean
from types import SimpleNamespace

import torch

from experiments.multiblock_color_readout_scoring import ARMS
from experiments.multiblock_edge_comparison import encoder_sources
from experiments.multiblock_edge_heads import EdgeFoldHeads
from experiments.multiblock_patch_distribution_panel import (
    TRANSFER_REPORT_SHA, distribution_parser, prepare_panel, verify_destination,
)
from experiments.multiblock_patch_edge_panel import view_names
from experiments.multiblock_patch_edge_scoring import RGB_INTERIOR, patch_readout_features
from experiments.multiblock_patch_transfer_panel import prepare_panel as prepare_transfer
from experiments.run_multiblock_caliper_20261201 import verify_inputs
from experiments.run_multiblock_patch_controls_20261216 import FULL, low_level_features, run_low_level
from experiments.run_multiblock_patch_transfer_20261215 import compare_additions
from jepa_lab.analysis.spatial_evaluation import crossfit_ridge
from jepa_lab.compare import write_report
from jepa_lab.objective_run import file_sha
from jepa_lab.ridge import RidgeConfig


def original_head_predictions(features, source, views, labels, folds, config, heads):
    """Fit the original folds once and transfer each head to aligned shuffled rows."""
    predictions = {view: torch.empty_like(labels) for view in views[1:]}

    def apply_fold(fold, fitting, fitting_labels, settings):
        head = heads(f'{source}/original', fold, fitting, fitting_labels, settings)
        scoring = folds == fold
        for view in predictions:
            predictions[view][scoring] = head.logits(features[f'{source}/{view}'][scoring]).argmax(1)
        return head

    predictions['original'], score = crossfit_ridge(
        features[f'{source}/original'], labels, folds, config=config, fold_provider=apply_fold)
    return predictions, score


def gain_changes(before, after, seeds):
    """Compute change in incremental accuracy from the same encoder."""
    def arm_delta(pairs, arm):
        return mean(pairs[f'{seed}/{arm}']['accuracy_delta'] for seed in seeds)

    return {arm: arm_delta(after, arm) - arm_delta(before, arm) for arm in ARMS}


def score_additions(args, prepared, *, replay=False):
    protocol, patch, statistics, labels, folds, identity, _ = prepared
    views = list(view_names(protocol['seeds']))
    prior_path = args.transfer_directory / 'audit.json'
    verify_inputs(((prior_path, TRANSFER_REPORT_SHA),))
    previous = json.loads(prior_path.read_text())
    transfer_args = SimpleNamespace(directory=args.transfer_directory, patch_directory=args.patch_directory,
                                    edge_directory=args.edge_directory, reference=args.reference)
    _, _, encoders, earlier_labels, earlier_folds, old_identity, pilot, _ = prepare_transfer(
        transfer_args, cache_only=True)
    if (previous['views'] != views or old_identity['patch_identity'] != identity['patch_identity']
            or old_identity != {key: previous['identity'][key] for key in old_identity}
            or not torch.equal(labels, earlier_labels) or not torch.equal(folds, earlier_folds)):
        raise ValueError('The preceding encoder experiment does not match the fitting rows and views')

    low_level, controls, control_fits = run_low_level(args, prepared, replay=True)
    if control_fits:
        raise ValueError('Encoder additions require frozen low-level controls')
    controls_path = args.directory / 'controls.json'
    base = patch_readout_features(patch, protocol['seeds'])[f'{RGB_INTERIOR}/original']
    full = low_level_features(base, statistics)[f'{FULL}/original']
    seeds = pilot['seeds']
    sources = encoder_sources(seeds)
    features = {f'{source}/{view}': torch.cat((full, encoders[f'{source}/{view}']), dim=1)
                for source in sources for view in views}
    model_identity = identity | dict(
        encoder_identity=old_identity, prior_transfer_report_sha256=TRANSFER_REPORT_SHA,
        low_level_report_sha256=file_sha(controls_path), scoring_sha256=file_sha(__file__))
    heads = EdgeFoldHeads(args.directory / 'encoder-heads', features, labels, folds, model_identity, replay=replay)
    predictions, scores = {}, {}
    config = RidgeConfig(protocol['alpha'])
    for source in sources:
        predictions[source], scores[source] = original_head_predictions(
            features, source, views, labels, folds, config, heads)

    comparisons = {}
    for view in views:
        # The comparison helper already pairs every trained arm with its own
        # random seed. Here the shared low-level control also includes patch statistics.
        candidates = {source: predictions[source][view] for source in sources}
        candidates[RGB_INTERIOR] = controls[FULL]['original']
        result = compare_additions(labels, candidates, seeds)
        result['vs_full_control'] = result.pop('vs_within_patch')
        prior = previous['original_comparisons'] if view == 'original' else previous['shuffle_comparisons'][view]['transfer']
        result['gain_change_from_prior'] = gain_changes(prior['vs_within_patch'], result['vs_full_control'], seeds)
        comparisons[view] = result

    report = dict(identity=model_identity, rows=len(labels), seeds=seeds, views=views,
                  control_accuracy=low_level['scores'][FULL]['original']['accuracy'],
                  original_scores=scores, comparisons=comparisons, encoder_heads=heads.states)
    return report, heads.fitted


def run(args):
    verify_destination(args)
    path = args.directory / 'encoder-additions.json'
    if args.replay and not path.is_file():
        raise ValueError('Replay requires the original encoder addition report')
    report, fitted = score_additions(args, prepare_panel(args, cache_only=True), replay=args.replay)
    if path.exists():
        if json.loads(path.read_text()) != report:
            raise ValueError('Encoder addition replay differs from the saved report')
    else:
        write_report(path, report)
    return dict(rows=report['rows'], report=str(path), encoder_heads=len(report['encoder_heads']), fitted=fitted)


def main():
    cli = distribution_parser()
    cli.description = __doc__
    cli.add_argument('--replay', action='store_true')
    torch.set_num_threads(1)
    try:
        print(json.dumps(run(cli.parse_args())))
    except (KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
        cli.error(str(exc))


if __name__ == '__main__':
    main()
