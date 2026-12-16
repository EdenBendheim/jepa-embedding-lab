"""Prepare frozen encoder views aligned to the declared patch-edge controls."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from experiments.multiblock_audit_panel import _fingerprints, _read_cache
from experiments.multiblock_color_readout import RGB_SOURCE
from experiments.multiblock_edge_comparison import encoder_sources
from experiments.multiblock_edge_panel import EDGE_SOURCE, VIEWS, extend_edge_panel
from experiments.multiblock_patch_edge_panel import view_names
from experiments.multiblock_teacher_sources import reopen_teacher_sources
from experiments.run_multiblock_caliper_20261201 import verify_inputs
from experiments.run_multiblock_edges_20261211 import DEFAULT_DIRECTORY as EDGE_DIRECTORY
from experiments.run_multiblock_edges_20261211 import DEFAULT_REFERENCE, load_panel
from experiments.run_multiblock_patch_edges_20261213 import DIRECTORY as PATCH_DIRECTORY, load_inputs
from experiments.run_multiblock_readout_20261206 import write_panel
from jepa_lab.objective_run import file_sha
from jepa_lab.selection import validate_pilot
from jepa_lab.variants.cifar_batches import CifarTrainingData
from jepa_lab.variants.multiblock_train import _digest


DIRECTORY = Path('runs/multiblock-patch-transfer-20261215')
PATCH_REPORT_SHA = '21a2ec11ba19a482efe90571bc3df57d5bc0a38f275e0f619f4a1df0ded3d316'
DECLARATION = Path(__file__).with_name('MULTIBLOCK-PATCH-TRANSFER-2026-12-15-PROTOCOL.md')


def extend_encoder_views(data, indices, models, originals, patch_panel, seeds, *, batch_size):
    """Extract only new shuffle views and verify their low-level alignment."""
    features = {}
    for seed, view in zip(seeds, view_names(seeds)[1:], strict=True):
        panel = extend_edge_panel(data, indices, models, originals, batch_size=batch_size, shuffle_seed=seed)
        if not torch.equal(panel[f'{EDGE_SOURCE}/{VIEWS[1]}'], patch_panel[f'{EDGE_SOURCE}/{view}']):
            raise ValueError(f'Encoder extraction differs from the verified edge view {view}')
        for source in models:
            features[f'{source}/{view}'] = panel[f'{source}/{VIEWS[1]}']
    return features


def _extract(args, patch_protocol, patch_panel, reference, labels, pilot, published):
    inputs = ((args.manifest, pilot['manifest_file_sha256']), (args.selection, pilot['selection_file_sha256']),
              (args.exposure, pilot['exposure_file_sha256']))
    verify_inputs(inputs)
    data = CifarTrainingData(args.root, args.manifest)
    selection = validate_pilot(json.loads(args.selection.read_text()), data.manifest, data.labels)
    indices = selection['partitions']['train']['indices']
    if not torch.equal(torch.tensor([data.labels[index] for index in indices]), labels):
        raise ValueError('Fitting labels differ from the verified cache')
    models = reopen_teacher_sources(data, selection, args.checkpoints, pilot, published)
    originals = {name: values for name, values in reference.items() if name.endswith('/original')
                 and name != f'{EDGE_SOURCE}/original'}
    features = extend_encoder_views(data, indices, models, originals, patch_panel, patch_protocol['seeds'][1:],
                                    batch_size=patch_protocol['batch_size'])
    verify_inputs(inputs)
    return features


def prepare_panel(args, *, cache_only=False):
    patch_args = SimpleNamespace(directory=args.patch_directory, edge_directory=args.edge_directory,
                                 reference=args.reference)
    patch_protocol, patch_panel, labels, folds, patch_identity, _ = load_inputs(patch_args, cache_only=True)
    report_path = args.patch_directory / 'audit.json'
    verify_inputs(((report_path, PATCH_REPORT_SHA),))
    baseline_report = json.loads(report_path.read_text())
    if baseline_report['identity'] != patch_identity or patch_protocol['seeds'] != [3002, 3003, 3004]:
        raise ValueError('Use the declared December 13 panel and shuffle seeds')
    edge_args = SimpleNamespace(directory=args.edge_directory, reference=args.reference)
    reference, _, _, _, pilot, published = load_panel(edge_args, cache_only=True)
    sources = encoder_sources(pilot['seeds'])
    original, first_shuffle, *new_views = view_names(patch_protocol['seeds'])
    identity = dict(protocol_sha256=file_sha(DECLARATION), extraction_sha256=file_sha(Path(__file__)),
                    patch_identity=patch_identity,
                    patch_report_sha256=PATCH_REPORT_SHA, manifest_file_sha256=pilot['manifest_file_sha256'])
    cache = args.directory / 'shuffled-encoders.pt'
    if not cache.exists():
        if cache_only:
            raise ValueError('Replay requires the original shuffled encoder cache')
        features = _extract(args, patch_protocol, patch_panel, reference, labels, pilot, published)
        write_panel(cache, identity, labels, features)
    widths = {f'{source}/{view}': 4 * pilot['config']['embedding_dim'] for source in sources for view in new_views}
    additions = _read_cache(cache, identity, widths, labels)
    identity['shuffled_encoders_sha256'] = _digest(_fingerprints(additions))
    prior_encoders = {
        f'{source}/{view}': reference[f'{source}/{prior}']
        for source in sources for view, prior in ((original, VIEWS[0]), (first_shuffle, VIEWS[1]))
    }
    return patch_protocol, patch_panel, prior_encoders | additions, labels, folds, identity, pilot, baseline_report


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root', type=Path, default=Path('data/cifar-10-batches-bin'))
    cli.add_argument('--manifest', type=Path, default=Path('runs/cifar10-manifest.json'))
    cli.add_argument('--selection', type=Path, default=Path('runs/pilot-selection-20261009.json'))
    cli.add_argument('--exposure', type=Path, default=Path('runs/multiblock-budget-20261118/observed-exposure.json'))
    cli.add_argument('--checkpoints', type=Path, default=Path('runs/multiblock-position-20261125'))
    cli.add_argument('--reference', type=Path, default=DEFAULT_REFERENCE)
    cli.add_argument('--edge-directory', type=Path, default=EDGE_DIRECTORY)
    cli.add_argument('--patch-directory', type=Path, default=PATCH_DIRECTORY)
    cli.add_argument('--directory', type=Path, default=DIRECTORY)
    return cli


def verify_output_directory(args):
    if any(args.directory.resolve().is_relative_to(source.resolve()) for source in (
            args.root, args.checkpoints, args.reference.parent, args.edge_directory, args.patch_directory,
            args.exposure.parent)):
        raise ValueError('Use a different output directory outside data and predecessor caches')


def main():
    cli = parser()
    cli.add_argument('--cache-only', action='store_true')
    args = cli.parse_args()
    torch.set_num_threads(1)
    try:
        verify_output_directory(args)
        protocol, _, encoders, labels, _, identity, _, _ = prepare_panel(args, cache_only=args.cache_only)
        print(json.dumps(dict(rows=len(labels), encoder_views=len(encoders), seeds=protocol['seeds'],
                              shuffled_encoders_sha256=identity['shuffled_encoders_sha256'])))
    except (KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
        cli.error(str(exc))


if __name__ == '__main__':
    main()
