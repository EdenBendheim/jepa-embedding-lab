"""Run and replay the December 6 frozen color readout diagnostic."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from experiments.multiblock_audit_panel import _fingerprints, _read_cache
from experiments.multiblock_color_readout import RGB_SOURCE, VIEWS, extract_color_readouts
from experiments.multiblock_color_readout_scoring import ARMS, compare_color_readouts
from experiments.multiblock_teacher_sources import reopen_teacher_sources
from experiments.run_multiblock_caliper_20261201 import (
    PILOT_RESULTS, PROTOCOL as PAIRED_PROTOCOL, load_declaration as load_paired, verify_inputs,
)
from jepa_lab.analysis.spatial_evaluation import stratified_folds
from jepa_lab.compare import write_report
from jepa_lab.objective_run import file_sha
from jepa_lab.selection import validate_pilot
from jepa_lab.variants.cifar_batches import CifarTrainingData
from jepa_lab.variants.multiblock_train import _digest


HERE = Path(__file__).parent
PROTOCOL = HERE / 'multiblock-readout-protocol-20261206.json'


def load_declaration():
    protocol = json.loads(PROTOCOL.read_text())
    if protocol['version'] != 1 or protocol['views'] != list(VIEWS) or protocol['batch_size'] != 16:
        raise ValueError('Use the declared three views and the November 25 readout batch size')
    pins = protocol['experiment_files'] | {PAIRED_PROTOCOL.name: protocol['paired_protocol_sha256']}
    if any(file_sha(HERE / name) != expected for name, expected in pins.items()):
        raise ValueError('Pinned experiment or predecessor source differs')
    _, _, pilot = load_paired()
    published = json.loads(PILOT_RESULTS.read_text())
    return protocol, pilot, published


def verify_original(report, published, fold_sha):
    """Check the original score counts and frozen classifier folds against November 25."""
    for seed in published['seed_results']:
        if seed['folds_sha256'] != fold_sha:
            raise ValueError('Classifier folds differ from the November 25 pilot')
        for arm, expected in seed['quadrants']['correct'].items():
            name = RGB_SOURCE if arm == RGB_SOURCE else f"{seed['seed']}/{arm}"
            if report['sources'][name]['original']['correct'] != expected:
                raise ValueError(f'Original readout differs from the November 25 pilot for {name}')


def write_panel(path, identity, labels, features):
    path.parent.mkdir(parents=True, exist_ok=True)
    state = dict(identity=identity, labels=labels, features=features, feature_sha256=_fingerprints(features))
    with TemporaryDirectory(dir=path.parent) as directory:
        draft = Path(directory) / 'readouts.pt'
        torch.save(state, draft)
        try:
            os.link(draft, path)
        except FileExistsError:
            pass


def run(args):
    protocol, pilot, published = load_declaration()
    inputs = ((args.manifest, pilot['manifest_file_sha256']), (args.selection, pilot['selection_file_sha256']),
              (args.exposure, pilot['exposure_file_sha256']))
    verify_inputs(inputs)
    if any(args.directory.resolve().is_relative_to(path.resolve()) for path in (args.root, args.checkpoints)):
        raise ValueError('Choose outputs outside the dataset and source checkpoints')
    cache = args.directory / 'readouts.pt'
    if args.replay and not cache.is_file():
        raise ValueError('Replay requires the original feature cache')

    data = CifarTrainingData(args.root, args.manifest)
    selection = validate_pilot(json.loads(args.selection.read_text()), data.manifest, data.labels)
    indices = selection['partitions']['train']['indices']
    if len(indices) != pilot['fitting_rows']:
        raise ValueError('Fitting panel differs from the pilot')
    labels = torch.tensor([data.labels[index] for index in indices], dtype=torch.long)
    folds = stratified_folds(labels, folds=pilot['folds'], seed=pilot['fold_seed'])
    fold_sha = _digest(folds.tolist())
    if {seed['folds_sha256'] for seed in published['seed_results']} != {fold_sha}:
        raise ValueError('Fitting labels or classifier folds changed')
    identity = dict(protocol_sha256=file_sha(PROTOCOL), pilot_sha256=file_sha(PILOT_RESULTS),
                    selection_sha256=selection['selection_sha256'], folds_sha256=fold_sha)
    if args.preflight or not cache.exists():
        models = reopen_teacher_sources(data, selection, args.checkpoints, pilot, published)
        if args.preflight:
            return dict(preflight=True, rows=len(indices), **identity)
        features = extract_color_readouts(data, indices, models, batch_size=protocol['batch_size'])
        verify_inputs(inputs)
        write_panel(cache, identity, labels, features)

    widths = {f'{seed}/{arm}': 4 * pilot['config']['embedding_dim']
              for seed in pilot['seeds'] for arm in ARMS} | {RGB_SOURCE: 24}
    expected = {f'{name}/{view}': width for name, width in widths.items() for view in VIEWS}
    features = _read_cache(cache, identity, expected, labels)
    report = compare_color_readouts(features, labels, folds, pilot['seeds'], alpha=pilot['ridge_alpha'])
    verify_original(report, published, fold_sha)
    report.update(identity=identity, partition='train', fitting_rows=len(indices),
                  original_counts_reproduced=True, frozen_encoders=True)
    output = args.directory / 'audit.json'
    if output.exists():
        if json.loads(output.read_text()) != report:
            raise ValueError('Replayed readout differs from the saved aggregate')
    else:
        write_report(output, report)
    return dict(report=str(output), mean_accuracy=report['mean_accuracy'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('data/cifar-10-batches-bin'))
    parser.add_argument('--manifest', type=Path, default=Path('runs/cifar10-manifest.json'))
    parser.add_argument('--selection', type=Path, default=Path('runs/pilot-selection-20261009.json'))
    parser.add_argument('--exposure', type=Path,
                        default=Path('runs/multiblock-budget-20261118/observed-exposure.json'))
    parser.add_argument('--checkpoints', type=Path, default=Path('runs/multiblock-position-20261125'))
    parser.add_argument('--directory', type=Path, default=Path('runs/multiblock-readout-20261206'))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--preflight', action='store_true')
    mode.add_argument('--replay', action='store_true')
    torch.set_num_threads(1)
    try:
        print(json.dumps(run(parser.parse_args())))
    except (KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
