"""Evaluate the declared target-block margin on fixed CIFAR-10 fitting rows."""

import argparse
import json
from pathlib import Path
from statistics import mean

import torch

from jepa_lab.compare import write_report
from jepa_lab.model import ModelConfig
from jepa_lab.objective_run import file_sha
from jepa_lab.selection import validate_pilot
from jepa_lab.variants.cifar_batches import CifarTrainingData
from jepa_lab.variants.multiblock_evaluation import evaluate_pair
from jepa_lab.variants.multiblock_pair import pair_spec, train_pair
from jepa_lab.variants.multiblock_train import _digest, _sources


PROTOCOL = Path(__file__).with_name('multiblock-position-protocol-20261125.json')


def declared_specs(protocol, data, selection):
    if protocol['version'] != 1 or protocol['contrast'] != 'position':
        raise ValueError('Expected the target-block position protocol')
    seeds = protocol['seeds']
    if len(seeds) != 3 or len(set(seeds)) != 3:
        raise ValueError('Expected three distinct seeds')
    if len(selection['partitions']['train']['indices']) != protocol['fitting_rows']:
        raise ValueError('Fitting row count differs from the declaration')
    if (protocol['folds'], protocol['fold_seed'], protocol['ridge_alpha']) != (5, 29, .1):
        raise ValueError('Fold or ridge recipe differs from the declaration')
    for seed in seeds:
        spec = pair_spec(data, seed=seed, config=ModelConfig(**protocol['config']),
                         steps=protocol['steps'], batch_size=protocol['batch_size'], contrast='position')
        if any(arm['runtime'] != protocol['runtime'] for arm in spec['arms'].values()):
            raise ValueError('Runtime differs from the declaration')
        if spec['arms']['position_margin']['settings']['position_objective'] != protocol['position_objective']:
            raise ValueError('Position objective differs from the declaration')
        yield seed, spec


def compact_readout(result):
    return {
        'accuracy': {name: row['score']['accuracy'] for name, row in result['scores'].items()},
        'correct': {name: row['score']['correct'] for name, row in result['scores'].items()},
        'position_margin_pairs': {name: {key: pair[key] for key in ('accuracy_delta', 'recovered', 'regressed')}
                                  for name, pair in result['paired'].items() if name.startswith('position_margin-')},
    }


def run(protocol, data, selection, directory, specs, *, replay):
    results = []
    for seed, spec in specs:
        folder = directory / f'seed-{seed}'
        receipt = None if replay else train_pair(data, folder, spec)
        result = evaluate_pair(data, folder, spec, selection)
        if receipt is not None and receipt != result['training']:
            raise ValueError('Training checkpoints changed before evaluation')
        results.append(dict(seed=seed, training=result['training'],
            fitting_encoder_overlap=result['scoring_rows_seen_in_encoder_training'],
            folds_sha256=result['fold_assignments_sha256'],
            mean=compact_readout(result), quadrants=compact_readout(result['regional_readout'])))
    if len({row['folds_sha256'] for row in results}) != 1:
        raise ValueError('Seeds must share the same classifier folds')
    average = {mode: {name: mean(row[mode]['accuracy'][name] for row in results)
                      for name in results[0][mode]['accuracy']}
               for mode in ('mean', 'quadrants')}
    return dict(version=1, contrast='position', partition='train', fitting_rows=protocol['fitting_rows'],
                code_sha256=protocol['code_sha256'], protocol_sha256=file_sha(PROTOCOL),
                manifest_sha256=data.manifest['manifest_sha256'], selection_sha256=selection['selection_sha256'],
                exposure_file_sha256=protocol['exposure_file_sha256'],
                validation_images_indexed=False, test_images_indexed=False,
                seed_results=results, mean_accuracy=average)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('data/cifar-10-batches-bin'))
    parser.add_argument('--manifest', type=Path, default=Path('runs/cifar10-manifest.json'))
    parser.add_argument('--selection', type=Path, default=Path('runs/pilot-selection-20261009.json'))
    parser.add_argument('--exposure', type=Path,
                        default=Path('runs/multiblock-budget-20261118/observed-exposure.json'))
    parser.add_argument('--directory', type=Path, default=Path('runs/multiblock-position-20261125'))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--preflight', action='store_true', help='Verify declarations without image indexing')
    mode.add_argument('--replay', action='store_true', help='Require saved encoders and rescore without training')
    args = parser.parse_args()
    torch.set_num_threads(1)
    try:
        protocol = json.loads(PROTOCOL.read_text())
        if (_digest(_sources()) != protocol['code_sha256']
                or file_sha(__file__) != protocol['driver_sha256']):
            raise ValueError('Source differs from the committed protocol')
        if args.directory.resolve().is_relative_to(args.root.resolve()):
            raise ValueError('Choose an output directory outside the image inputs')
        pins = {args.manifest: protocol['manifest_file_sha256'],
                args.selection: protocol['selection_file_sha256'],
                args.exposure: protocol['exposure_file_sha256']}
        if any(file_sha(path) != digest for path, digest in pins.items()):
            raise ValueError('Manifest, fitting selection or exposure bytes differ from the protocol')
        data = CifarTrainingData(args.root, args.manifest)
        selection = validate_pilot(json.loads(args.selection.read_text()), data.manifest, data.labels)
        specs = tuple(declared_specs(protocol, data, selection))
        if args.preflight:
            print(json.dumps(dict(preflight=True, protocol_sha256=file_sha(PROTOCOL))))
            return
        result = run(protocol, data, selection, args.directory, specs, replay=args.replay)
        if any(file_sha(path) != digest for path, digest in pins.items()):
            raise ValueError('A pinned input changed during the run')
        summary = args.directory / 'summary.json'
        if summary.exists():
            if json.loads(summary.read_text()) != result:
                raise ValueError('Replay differs from the saved aggregate')
        elif args.replay:
            raise ValueError('Replay requires a saved aggregate')
        else:
            write_report(summary, result)
        print(json.dumps(dict(summary=str(summary), mean_accuracy=result['mean_accuracy'])))
    except (KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
