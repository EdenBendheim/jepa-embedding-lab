"""Audit the frozen classifier after masking its encoder coefficients."""

import json
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

import torch
from torch.nn.functional import linear

from experiments.immutable_report import publish_report
from experiments.multiblock_color_readout_scoring import ARMS
from experiments.multiblock_edge_comparison import encoder_sources
from experiments.multiblock_edge_heads import EdgeFoldHeads
from experiments.multiblock_patch_distribution_panel import distribution_parser, prepare_panel
from experiments.multiblock_patch_edge_panel import view_names
from experiments.multiblock_patch_edge_scoring import RGB_INTERIOR, patch_readout_features
from experiments.multiblock_patch_transfer_panel import prepare_panel as prepare_transfer
from experiments.multiblock_spatial_scoring import _pair
from experiments.run_multiblock_caliper_20261201 import verify_inputs
from experiments.run_multiblock_group_ridge_20261218 import PREDECESSOR_SHA
from experiments.run_multiblock_patch_controls_20261216 import FULL, low_level_features, run_low_level
from jepa_lab.ridge import RidgeConfig


def load_verified_panel(args):
    """Reopen the completed December 16 experiment from ignored caches."""
    archive = args.directory / 'encoder-additions.json'
    verify_inputs(((archive, PREDECESSOR_SHA),))
    prior = json.loads(archive.read_text())
    prepared = prepare_panel(args, cache_only=True)
    protocol, patch, statistics, labels, folds, identity, _ = prepared
    transfer_args = SimpleNamespace(directory=args.transfer_directory, patch_directory=args.patch_directory,
                                    edge_directory=args.edge_directory, reference=args.reference)
    _, _, encoders, old_labels, old_folds, encoder_identity, pilot, _ = prepare_transfer(
        transfer_args, cache_only=True)
    views = view_names(protocol['seeds'])
    if (any(prior['identity'].get(key) != value for key, value in identity.items())
            or prior['identity']['encoder_identity'] != encoder_identity or prior['views'] != list(views)
            or prior['seeds'] != pilot['seeds'] or not torch.equal(labels, old_labels)
            or not torch.equal(folds, old_folds)):
        raise ValueError('Cache identity, labels or folds differ from December 16')
    verify_inputs(((args.directory / 'controls.json', prior['identity']['low_level_report_sha256']),))
    low_report, predictions, fitted = run_low_level(args, prepared, replay=True)
    control = predictions[FULL]['original']
    if fitted or float((control == labels).sum()) / len(labels) != prior['control_accuracy']:
        raise ValueError('The original low-level head must reproduce its saved scores')
    within = patch_readout_features(patch, protocol['seeds'])[f'{RGB_INTERIOR}/original']
    controls = low_level_features(within, statistics)
    return SimpleNamespace(prior=prior, labels=labels, folds=folds, views=views, seeds=pilot['seeds'],
                           config=RidgeConfig(protocol['alpha']), control=control, encoders=encoders,
                           controls=controls, control_report=low_report)


def masked_encoder_logits(head, control):
    """Use the joint head's low-level normalization, weights, and bias."""
    width = control.shape[1]
    if width >= head.weight.shape[1]:
        raise ValueError('Expected a joint head with an appended encoder block')
    normalized = (control - head.mean[:width]) / head.scale[:width]
    return linear(normalized, head.weight[:, :width], head.bias)


def audit(args):
    panel = load_verified_panel(args)
    sources = encoder_sources(panel.seeds)
    full = panel.controls[f'{FULL}/original']
    joined = {f'{source}/original': torch.cat((full, panel.encoders[f'{source}/original']), dim=1)
              for source in sources}
    heads = EdgeFoldHeads(args.directory / 'encoder-heads', joined, panel.labels, panel.folds,
                          panel.prior['identity'], replay=True)
    masked_scores, views = {}, {view: {} for view in panel.views}
    for source in sources:
        key = f'{source}/original'
        masked = torch.empty_like(panel.labels)
        joint = {view: torch.empty_like(panel.labels) for view in views}
        for fold in panel.folds.unique().tolist():
            held = panel.folds == fold
            head = heads(key, fold, joined[key][~held], panel.labels[~held], panel.config)
            masked[held] = masked_encoder_logits(head, full[held]).argmax(1)
            for view in views:
                full_view = torch.cat((full[held], panel.encoders[f'{source}/{view}'][held]), dim=1)
                joint[view][held] = head.logits(full_view).argmax(1)
        masked_scores[source] = _pair(panel.labels, panel.control, masked)
        for view in views:
            expected = panel.prior['comparisons'][view]['vs_full_control'][source]
            if _pair(panel.labels, panel.control, joint[view]) != expected:
                raise ValueError(f'Joint predictions differ from December 16 for {source}/{view}')
            views[view][source] = _pair(panel.labels, masked, joint[view])
    if heads.states != panel.prior['encoder_heads'] or heads.fitted:
        raise ValueError('Saved joint classifier states differ from the archive')
    return dict(rows=len(panel.labels), archive_sha256=PREDECESSOR_SHA, heads_verified=len(heads.states),
                control_accuracy=panel.prior['control_accuracy'], masked_vs_control=masked_scores,
                joint_vs_masked=views, masked_mean_accuracy={
                    arm: mean(masked_scores[f'{seed}/{arm}']['candidate_correct'] for seed in panel.seeds) / len(panel.labels)
                    for arm in ARMS
                })


def main():
    cli = distribution_parser()
    cli.description = __doc__
    cli.add_argument('--output', type=Path)
    cli.add_argument('--verify', action='store_true')
    args = cli.parse_args()
    if args.verify and args.output is None:
        cli.error('--verify requires an output to compare')
    torch.set_num_threads(1)
    try:
        report = audit(args)
        if args.output:
            publish_report(args.output, report, verify=args.verify)
        print(json.dumps(report, indent=2))
    except (KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
        cli.error(str(exc))


if __name__ == '__main__':
    main()
