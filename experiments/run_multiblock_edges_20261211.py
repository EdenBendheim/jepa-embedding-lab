"""Fit regional RGB and edge readouts on the November 25 fitting panel."""

import argparse
import json
from pathlib import Path

import torch

from experiments.multiblock_audit_panel import _fingerprints, _read_cache
from experiments.multiblock_color_readout import RGB_SOURCE, VIEWS as REFERENCE_VIEWS
from experiments.multiblock_edge_augmentation import augmented_features, compare_edge_augmentation
from experiments.multiblock_edge_comparison import compare_frozen_edges, encoder_sources, frozen_edge_features
from experiments.multiblock_edge_heads import EdgeFoldHeads
from experiments.multiblock_edge_panel import EDGE_SOURCE, VIEWS, extend_edge_panel
from experiments.multiblock_edge_scoring import RGB_EDGES
from experiments.multiblock_teacher_sources import reopen_teacher_sources
from experiments.run_multiblock_caliper_20261201 import verify_inputs
from experiments.run_multiblock_readout_20261206 import load_declaration, verify_original, write_panel
from experiments.run_multiblock_residual_20261207 import PROTOCOL as REFERENCE_PROTOCOL, read_panel
from jepa_lab.analysis.spatial_evaluation import stratified_folds
from jepa_lab.compare import write_report
from jepa_lab.objective_run import file_sha
from jepa_lab.selection import validate_pilot
from jepa_lab.variants.cifar_batches import CifarTrainingData
from jepa_lab.variants.multiblock_train import _digest


HERE = Path(__file__).resolve().parent
PROTOCOL = HERE / 'multiblock-edges-protocol-20261211.json'
DEFAULT_REFERENCE = Path('runs/multiblock-readout-20261206/readouts.pt')
DEFAULT_DIRECTORY = Path('runs/multiblock-edges-20261211')


def verify_controls(panel, originals):
    if any(not torch.equal(panel[name], values) for name, values in originals.items()):
        raise ValueError('Cached original readouts differ from the verified December 6 tensors')
    if not torch.equal(panel[f'{RGB_SOURCE}/original'], panel[f'{RGB_SOURCE}/{VIEWS[1]}']):
        raise ValueError('Cached regional RGB differs between views')


def collect_views(args, protocol, pilot, published, reference_identity, originals, labels):
    inputs = ((args.manifest, pilot['manifest_file_sha256']), (args.selection, pilot['selection_file_sha256']),
              (args.exposure, pilot['exposure_file_sha256']))
    verify_inputs(inputs)
    data = CifarTrainingData(args.root, args.manifest)
    selection = validate_pilot(json.loads(args.selection.read_text()), data.manifest, data.labels)
    indices = selection['partitions']['train']['indices']
    if (selection['selection_sha256'] != reference_identity['selection_sha256']
            or not torch.equal(torch.tensor([data.labels[index] for index in indices]), labels)):
        raise ValueError('Extraction fitting rows or labels differ from the verified December 6 panel')
    models = reopen_teacher_sources(data, selection, args.checkpoints, pilot, published)
    panel = extend_edge_panel(data, indices, models, originals, batch_size=protocol['batch_size'],
                             shuffle_seed=protocol['shuffle_seed'])
    verify_inputs(inputs)
    return panel


def load_panel(args, *, cache_only=False):
    protocol = json.loads(PROTOCOL.read_text())
    if protocol['version'] != 1 or protocol['views'] != list(VIEWS) or protocol['batch_size'] != 16:
        raise ValueError('Use the declared original and within-quadrant shuffled views')
    if any(file_sha(HERE / path) != sha for path, sha in protocol['experiment_files'].items()):
        raise ValueError('Pinned experiment source differs')
    _, pilot, published = load_declaration()
    reference = json.loads(REFERENCE_PROTOCOL.read_text())
    widths = {source: 4 * pilot['config']['embedding_dim'] for source in encoder_sources(pilot['seeds'])}
    widths[RGB_SOURCE] = 24
    expected = {f'{name}/{view}': width for name, width in widths.items() for view in REFERENCE_VIEWS}
    labels, verified = read_panel(args.reference, reference, expected)
    originals = {name: values for name, values in verified.items() if name.endswith('/original')}
    folds = stratified_folds(labels, folds=pilot['folds'], seed=pilot['fold_seed'])
    if _digest(folds.tolist()) != reference['readout_identity']['folds_sha256'] or len(labels) != pilot['fitting_rows']:
        raise ValueError('Classifier folds or row count differ from the verified readout')

    identity = dict(protocol_sha256=file_sha(PROTOCOL), reference_identity=reference['readout_identity'],
                    reference_features_sha256=reference['features_sha256'], shuffle_seed=protocol['shuffle_seed'],
                    manifest_file_sha256=pilot['manifest_file_sha256'], partition='train', rows=len(labels))
    cache = args.directory / 'features.pt'
    if not cache.exists():
        if cache_only:
            raise ValueError('Replay requires the original edge feature cache')
        panel = collect_views(args, protocol, pilot, published, reference['readout_identity'], originals, labels)
        write_panel(cache, identity, labels, panel)

    expected = {f'{name}/{view}': width for name, width in (widths | {EDGE_SOURCE: 24}).items() for view in VIEWS}
    panel = _read_cache(cache, identity, expected, labels)
    verify_controls(panel, originals)
    identity['features_sha256'] = _digest(_fingerprints(panel))
    return (panel, labels, folds, identity, pilot, published)


def score_panel(directory, panel, labels, folds, identity, pilot, published, *, replay=False):
    seeds, alpha = pilot['seeds'], pilot['ridge_alpha']
    features = frozen_edge_features(panel, seeds) | augmented_features(panel, seeds)
    heads = EdgeFoldHeads(directory / 'heads', features, labels, folds, identity, replay=replay)
    frozen, predictions = compare_frozen_edges(panel, labels, folds, seeds, alpha=alpha, head_provider=heads)
    verify_original(frozen, published, identity['reference_identity']['folds_sha256'])
    augmented = compare_edge_augmentation(panel, predictions[RGB_EDGES], labels, folds, seeds, alpha=alpha,
                                          head_provider=heads)
    report = dict(identity=identity, classifier_alpha=alpha, original_counts_reproduced=True,
                  frozen=frozen, augmented=augmented, head_states_sha256=heads.states)
    return report, heads.fitted


def run(args):
    if any(args.directory.resolve().is_relative_to(path.resolve())
           for path in (args.root, args.checkpoints, args.reference.parent)):
        raise ValueError('Choose a new output directory outside dataset, checkpoints, and reference data')
    report, fitted = score_panel(args.directory, *load_panel(args))
    output = args.directory / 'audit.json'
    if output.exists():
        if json.loads(output.read_text()) != report:
            raise ValueError('Existing report differs from the reproduced edge scores')
    else:
        write_report(output, report)
    return dict(report=str(output), heads=len(report['head_states_sha256']), fitted=fitted)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('data/cifar-10-batches-bin'))
    parser.add_argument('--manifest', type=Path, default=Path('runs/cifar10-manifest.json'))
    parser.add_argument('--selection', type=Path, default=Path('runs/pilot-selection-20261009.json'))
    parser.add_argument('--exposure', type=Path,
                        default=Path('runs/multiblock-budget-20261118/observed-exposure.json'))
    parser.add_argument('--checkpoints', type=Path, default=Path('runs/multiblock-position-20261125'))
    parser.add_argument('--reference', type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument('--directory', type=Path, default=DEFAULT_DIRECTORY)
    torch.set_num_threads(1)
    try:
        print(json.dumps(run(parser.parse_args())))
    except (KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
