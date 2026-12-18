"""Compare separate classifier penalties on the frozen patch-distribution panel."""

import json
from pathlib import Path
from types import SimpleNamespace

import torch

from experiments.multiblock_edge_comparison import encoder_sources
from experiments.multiblock_group_ridge import fit_group_ridge
from experiments.multiblock_patch_distribution_panel import distribution_parser, prepare_panel, verify_destination
from experiments.multiblock_patch_edge_panel import view_names
from experiments.multiblock_patch_edge_scoring import RGB_INTERIOR, patch_readout_features
from experiments.multiblock_patch_transfer_panel import prepare_panel as prepare_transfer
from experiments.run_multiblock_caliper_20261201 import verify_inputs
from experiments.run_multiblock_patch_controls_20261216 import FULL, low_level_features, run_low_level
from experiments.run_multiblock_patch_distribution_additions_20261216 import original_head_predictions
from experiments.run_multiblock_patch_transfer_20261215 import compare_additions
from jepa_lab.compare import write_report
from jepa_lab.objective_run import file_sha
from jepa_lab.ridge import RidgeConfig


PROTOCOL = Path(__file__).with_name('MULTIBLOCK-GROUP-RIDGE-2026-12-18-PROTOCOL.md')
RESULT = Path('runs/multiblock-group-ridge-20261218/results.json')
PREDECESSOR_SHA = 'a0c7e9a43e8cc4b9ffcc32298861e47dfb152e6f5fd61f24d5facf92dab71a5c'
MULTIPLIERS = (1, 4, 16, 64)


def evaluate(args):
    prior_path = args.directory / 'encoder-additions.json'
    verify_inputs(((prior_path, PREDECESSOR_SHA),))
    prior = json.loads(prior_path.read_text())
    prepared = prepare_panel(args, cache_only=True)
    protocol, patch, statistics, labels, folds, identity, _ = prepared
    views = list(view_names(protocol['seeds']))
    transfer_args = SimpleNamespace(directory=args.transfer_directory, patch_directory=args.patch_directory,
                                    edge_directory=args.edge_directory, reference=args.reference)
    _, _, encoders, earlier_labels, earlier_folds, old_identity, pilot, _ = prepare_transfer(
        transfer_args, cache_only=True)
    seeds = pilot['seeds']
    if (any(prior['identity'].get(key) != value for key, value in identity.items())
            or prior['identity']['encoder_identity'] != old_identity or prior['views'] != views
            or prior['seeds'] != seeds or not torch.equal(labels, earlier_labels)
            or not torch.equal(folds, earlier_folds)):
        raise ValueError('Feature caches differ from the archived penalty-1 comparison')
    controls_path = args.directory / 'controls.json'
    verify_inputs(((controls_path, prior['identity']['low_level_report_sha256']),))
    low_scores, controls, fitted = run_low_level(args, prepared, replay=True)
    control = controls[FULL]['original']
    if fitted or low_scores['scores'][FULL]['original']['accuracy'] != prior['control_accuracy']:
        raise ValueError('Use the archived low-level control')
    base = patch_readout_features(patch, protocol['seeds'])[f'{RGB_INTERIOR}/original']
    full = low_level_features(base, statistics)[f'{FULL}/original']
    sources = encoder_sources(seeds)
    features = {f'{source}/{view}': torch.cat((full, encoders[f'{source}/{view}']), dim=1)
                for source in sources for view in views}
    config = RidgeConfig(protocol['alpha'])
    candidates = {}
    for multiplier in MULTIPLIERS:
        def fit_head(_key, _fold, rows, y, settings):
            return fit_group_ridge(rows, y, settings, control_width=full.shape[1], encoder_multiplier=multiplier)

        original_scores, predictions = {}, {}
        for source in sources:
            predictions[source], original_scores[source] = original_head_predictions(
                features, source, views, labels, folds, config, fit_head)
        comparisons = {}
        for view in views:
            candidates_by_source = {source: predictions[source][view] for source in sources}
            result = compare_additions(labels, candidates_by_source | {RGB_INTERIOR: control}, seeds)
            result['vs_full_control'] = result.pop('vs_within_patch')
            comparisons[view] = result
        if multiplier == 1:
            expected = {view: {key: prior['comparisons'][view][key] for key in comparisons[view]}
                        for view in views}
            if comparisons != expected or original_scores != prior['original_scores']:
                raise ValueError('Multiplier 1 failed to reproduce the December 16 scores')
        candidates[str(multiplier)] = dict(comparisons=comparisons, original_scores=original_scores)

    return dict(rows=len(labels), folds=len(folds.unique()), fixed_alpha=config.alpha,
                control_columns=full.shape[1], total_columns=next(iter(features.values())).shape[1],
                control_accuracy=prior['control_accuracy'], seeds=seeds, views=views,
                protocol_sha256=file_sha(PROTOCOL), prior_sha256=PREDECESSOR_SHA,
                procedure_sha256=file_sha(__file__), candidates=candidates)


def main():
    cli = distribution_parser()
    cli.description = __doc__
    cli.add_argument('--output', type=Path, default=RESULT)
    cli.add_argument('--verify', action='store_true', help='Refit from frozen features and compare with the saved report')
    args = cli.parse_args()
    torch.set_num_threads(1)
    try:
        verify_destination(args)
        output = args.output.resolve()
        if any(output.is_relative_to(path.resolve()) for path in (
                args.root, args.checkpoints, args.reference.parent, args.directory,
                args.edge_directory, args.patch_directory, args.transfer_directory,
        )):
            raise ValueError('Choose an output outside the dataset and source caches')
        if args.verify and not output.is_file():
            raise ValueError('Verification requires the saved group ridge report')
        report = evaluate(args)
        if output.is_file():
            if json.loads(output.read_text()) != report:
                raise ValueError('Recomputed group ridge results differ from the saved report')
        else:
            write_report(output, report)
        print(json.dumps(dict(report=str(args.output), rows=report['rows'], multipliers=MULTIPLIERS)))
    except (KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
        cli.error(str(exc))


if __name__ == '__main__':
    main()
