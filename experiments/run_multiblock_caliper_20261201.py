"""Run or replay the fixed December 1 common-support color audit."""

import argparse
import json
from pathlib import Path

import torch

from experiments.multiblock_audit_masks import balanced_masks
from experiments.multiblock_caliper_balance import balance_shapes, summarize_balance
from experiments.multiblock_caliper_class import summarize_by_anchor_class
from experiments.multiblock_caliper_panel import VIEWS, measure_caliper_panel
from experiments.multiblock_caliper_sensitivity import summarize_sensitivities
from experiments.multiblock_caliper_summary import summarize_errors, view_means
from experiments.multiblock_color_cache import read_color_cache, save_color_cache
from experiments.multiblock_teacher_sources import reopen_teacher_sources
from experiments.run_multiblock_regional_20261130 import (
    ARMS, PILOT_RESULTS, PROTOCOL as REGIONAL_PROTOCOL, load_declaration as load_regional,
)
from jepa_lab.compare import write_report
from jepa_lab.objective_run import file_sha
from jepa_lab.selection import validate_pilot
from jepa_lab.variants.cifar_batches import CifarTrainingData
from jepa_lab.variants.multiblock_train import _mask_digest


HERE = Path(__file__).parent
PROTOCOL = HERE / 'multiblock-caliper-protocol-20261201.json'


def load_declaration():
    protocol = json.loads(PROTOCOL.read_text())
    if protocol['version'] != 1 or file_sha(REGIONAL_PROTOCOL) != protocol['prior_protocol_sha256']:
        raise ValueError('Common-support declaration or prior protocol differs')
    if any(file_sha(HERE / name) != digest for name, digest in protocol['experiment_files'].items()):
        raise ValueError('Experiment source differs from the declaration')
    regional, pilot = load_regional()
    if protocol['views'] != list(VIEWS) or not (
        0 < protocol['tight_radius'] < protocol['global_bin_width'] <= protocol['global_cap'] <= 1
    ):
        raise ValueError('Views or caliper thresholds differ from the audit design')
    return protocol, regional, pilot


def verify_inputs(inputs):
    if any(file_sha(path) != digest for path, digest in inputs):
        raise ValueError('Manifest, selection or exposure record differs')


def build_report(identity, protocol, errors, balance):
    audit = summarize_balance(balance, width=protocol['global_bin_width'], cap=protocol['global_cap'])
    means = view_means(errors, balance['support'] == 1)
    return dict(identity=identity, partition='train', balance=audit, **summarize_errors(means),
                sensitivity=summarize_sensitivities(means, balance, tight_radius=protocol['tight_radius']),
                anchor_class=summarize_by_anchor_class(means, balance))


def run(args):
    protocol, regional, pilot = load_declaration()
    inputs = ((args.manifest, pilot['manifest_file_sha256']), (args.selection, pilot['selection_file_sha256']),
              (args.exposure, pilot['exposure_file_sha256']))
    verify_inputs(inputs)
    if any(args.directory.resolve().is_relative_to(path.resolve()) for path in (args.root, args.checkpoints)):
        raise ValueError('Keep outputs outside dataset and checkpoint directories')
    masks = balanced_masks(regional['mask_seed'])
    if _mask_digest(masks) != regional['mask_sha256']:
        raise ValueError('Mask schedule differs')

    rows, pairs = regional['rows'], regional['donor_count']
    identity = dict(protocol_sha256=file_sha(PROTOCOL), pilot_sha256=file_sha(PILOT_RESULTS), rows=rows)
    cache = args.directory / 'paired-losses.pt'
    if args.preflight or not cache.exists():
        if args.replay:
            raise ValueError('Replay requires the original paired-loss cache')
        data = CifarTrainingData(args.root, args.manifest)
        selection = validate_pilot(json.loads(args.selection.read_text()), data.manifest, data.labels)
        indices = selection['partitions']['train']['indices']
        if len(indices) != rows:
            raise ValueError('Fitting panel differs from the declared size')
        models = reopen_teacher_sources(data, selection, args.checkpoints, pilot,
                                        json.loads(PILOT_RESULTS.read_text()))
        if args.preflight:
            return dict(preflight=True, **identity)
        errors, balance = measure_caliper_panel(data, indices, models, masks,
            batch_size=regional['batch_size'], donor_count=pairs,
            cap=protocol['global_cap'], width=protocol['global_bin_width'],
            shuffle_seed=regional['shuffle_seed'])
        verify_inputs(inputs)
        build_report(identity, protocol, errors, balance)
        save_color_cache(cache, identity, errors, balance)

    shapes = {f'{seed}/{arm}/{view}': (len(masks), rows, 1 + 2 * pairs)
              for seed in pilot['seeds'] for arm in ARMS for view in VIEWS}
    errors, balance = read_color_cache(cache, identity, error_shapes=shapes,
                                       distance_shapes=balance_shapes(rows, pairs))
    report = build_report(identity, protocol, errors, balance)
    output = args.directory / 'audit.json'
    if output.exists():
        if json.loads(output.read_text()) != report:
            raise ValueError('Replayed audit differs from the saved report')
    else:
        write_report(output, report)
    return dict(report=str(output), supported_rows=report['balance']['supported_rows'],
                arm_far_minus_near=report['arm_far_minus_near'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('data/cifar-10-batches-bin'))
    parser.add_argument('--manifest', type=Path, default=Path('runs/cifar10-manifest.json'))
    parser.add_argument('--selection', type=Path, default=Path('runs/pilot-selection-20261009.json'))
    parser.add_argument('--exposure', type=Path,
                        default=Path('runs/multiblock-budget-20261118/observed-exposure.json'))
    parser.add_argument('--checkpoints', type=Path, default=Path('runs/multiblock-position-20261125'))
    parser.add_argument('--directory', type=Path, default=Path('runs/multiblock-caliper-20261201'))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--preflight', action='store_true')
    mode.add_argument('--replay', action='store_true')
    torch.set_num_threads(1)
    try:
        print(json.dumps(run(parser.parse_args())))
    except (KeyError, OSError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
