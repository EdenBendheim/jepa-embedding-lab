"""Lock the fitting-only classifiers and register the fixed fresh validation panel."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from experiments.multiblock_edge_comparison import encoder_sources
from experiments.multiblock_edge_confirmation_features import confirmation_inputs
from experiments.multiblock_edge_confirmation_gate import open_registered_rows
from experiments.multiblock_edge_confirmation_heads import lock_fitted_heads
from experiments.multiblock_frozen import register_validation
from experiments.run_multiblock_caliper_20261201 import verify_inputs
from experiments.run_multiblock_edges_20261211 import DEFAULT_DIRECTORY as EDGE_DIRECTORY, DEFAULT_REFERENCE, load_panel
from jepa_lab.objective_run import file_sha
from jepa_lab.ridge import RidgeConfig
from jepa_lab.selection import validate_pilot
from jepa_lab.variants.cifar_batches import CifarTrainingData


HERE = Path(__file__).resolve().parent
PROTOCOL = HERE / 'multiblock-edge-confirmation-protocol-20261212.json'
DIRECTORY = Path('runs/multiblock-edge-confirmation-20261212')


def load_fitting(args):
    settings = json.loads(PROTOCOL.read_text())
    if settings['version'] != 1 or settings['batch_size'] != 16:
        raise ValueError('Use the declared experiment version and inference batch size')
    if any(file_sha(HERE / name) != sha for name, sha in settings['experiment_files'].items()):
        raise ValueError('Pinned confirmation source differs')
    panel, labels, _, edge_identity, pilot, published = load_panel(
        SimpleNamespace(directory=args.edge_directory, reference=args.reference), cache_only=True)
    if (edge_identity['features_sha256'] != settings['edge_features_sha256']
            or settings['alpha'] != pilot['ridge_alpha'] or len(labels) != pilot['fitting_rows']):
        raise ValueError('Use the frozen December 11 edge cache and the original fitting recipe')
    sources = encoder_sources(pilot['seeds'])
    original = {name.removesuffix('/original'): values for name, values in panel.items()
                if name.endswith('/original')}
    identity = dict(protocol_sha256=file_sha(PROTOCOL), edge_identity=edge_identity)
    return settings, confirmation_inputs(original, sources), labels, identity, pilot, published


def load_data(args, pilot, identity):
    pins = ((args.manifest, pilot['manifest_file_sha256']), (args.selection, pilot['selection_file_sha256']),
            (args.exposure, pilot['exposure_file_sha256']))
    verify_inputs(pins)
    data = CifarTrainingData(args.root, args.manifest)
    reference = validate_pilot(json.loads(args.selection.read_text()), data.manifest, data.labels)
    if reference['selection_sha256'] != identity['edge_identity']['reference_identity']['selection_sha256']:
        raise ValueError('Fitting selection differs from the original edge cache')
    return data, reference


def validate_destination(args):
    output = args.directory.resolve()
    if any(output.is_relative_to(path.resolve()) for path in (
            args.root, args.checkpoints, args.edge_directory, args.reference.parent,
            args.selection, args.manifest, args.exposure)):
        raise ValueError('Choose a new directory outside the datasets and source artifacts')


def run(args):
    validate_destination(args)
    config, features, labels, identity, pilot, _ = load_fitting(args)
    data, reference = load_data(args, pilot, identity)
    _, context = lock_fitted_heads(args.directory, features, labels, identity, RidgeConfig(config['alpha']))
    _, exposure = register_validation(data, args.directory, reference, args.exposure,
        per_class=config['validation_per_class'], seed=config['reservation_seed'])
    indices, _ = open_registered_rows(data, args.directory, reference, args.exposure, config)
    return dict(reserved=len(indices), heads=len(context['widths']), **exposure)


def add_paths(parser):
    parser.add_argument('--directory', type=Path, default=DIRECTORY)
    parser.add_argument('--reference', type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument('--edge-directory', type=Path, default=EDGE_DIRECTORY)
    parser.add_argument('--root', type=Path, default=Path('data/cifar-10-batches-bin'))
    parser.add_argument('--manifest', type=Path, default=Path('runs/cifar10-manifest.json'))
    parser.add_argument('--selection', type=Path, default=Path('runs/pilot-selection-20261009.json'))
    parser.add_argument('--exposure', type=Path,
                        default=Path('runs/multiblock-budget-20261118/observed-exposure.json'))
    parser.add_argument('--checkpoints', type=Path, default=Path('runs/multiblock-position-20261125'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_paths(parser)
    torch.set_num_threads(1)
    try:
        print(json.dumps(run(parser.parse_args())))
    except (KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
