"""Run the fixed regional RGB kernel comparison from frozen feature tensors."""

import argparse
import json
from pathlib import Path

import torch

from experiments.multiblock_color_readout import RGB_SOURCE, VIEWS
from experiments.multiblock_color_readout_scoring import ARMS
from experiments.multiblock_kernel_scoring import compare_kernel_readouts
from experiments.run_multiblock_readout_20261206 import load_declaration as load_readout
from experiments.run_multiblock_residual_20261207 import PREDECESSOR as READOUT_RESULTS, read_panel
from jepa_lab.analysis.spatial_evaluation import stratified_folds
from jepa_lab.compare import write_report
from jepa_lab.objective_run import file_sha
from jepa_lab.variants.multiblock_train import _digest


HERE = Path(__file__).resolve().parent
PROTOCOL = HERE / 'multiblock-kernel-protocol-20261209.json'
RESIDUAL_PROTOCOL = HERE / 'multiblock-residual-protocol-20261207.json'


def run(cache, output):
    protocol = json.loads(PROTOCOL.read_text())
    if protocol['version'] != 1 or protocol['views'] != list(VIEWS):
        raise ValueError('Use the declared three views')
    if any(file_sha(HERE / name) != sha for name, sha in protocol['experiment_files'].items()):
        raise ValueError('Pinned experiment source differs')
    residual = json.loads(RESIDUAL_PROTOCOL.read_text())
    _, pilot, _ = load_readout()
    published = json.loads(READOUT_RESULTS.read_text())

    widths = {f'{seed}/{arm}': 4 * pilot['config']['embedding_dim']
              for seed in pilot['seeds'] for arm in ARMS} | {RGB_SOURCE: 24}
    expected = {f'{name}/{view}': width for name, width in widths.items() for view in VIEWS}
    labels, panel = read_panel(cache, residual, expected)
    folds = stratified_folds(labels, folds=pilot['folds'], seed=pilot['fold_seed'])
    if _digest(folds.tolist()) != residual['readout_identity']['folds_sha256']:
        raise ValueError('Classifier folds differ from the verified readout')
    if protocol['classifier_alpha'] != pilot['ridge_alpha']:
        raise ValueError('Use the frozen readout classifier penalty')
    views = compare_kernel_readouts(
        panel, labels, folds, pilot['seeds'], projection_alpha=protocol['projection_alpha'],
        classifier_alpha=protocol['classifier_alpha'])
    prior_rgb = published['mean_accuracy'][RGB_SOURCE]
    for view in VIEWS:
        reference_head = 'original_head' if view == 'original' else 'same_view_head'
        if views[view]['linear_to_rbf_rgb']['baseline_correct'] / len(labels) != prior_rgb[view][reference_head]:
            raise ValueError(f'December 6 linear RGB count differs for {view}')

    report = dict(protocol_sha256=file_sha(PROTOCOL), readout_identity=residual['readout_identity'],
                  features_sha256=residual['features_sha256'], rows=len(labels), partition='train',
                  projection_alpha=protocol['projection_alpha'], classifier_alpha=protocol['classifier_alpha'],
                  linear_rgb_counts_reproduced=True, views=views)
    if output.exists():
        if json.loads(output.read_text()) != report:
            raise ValueError('Existing output differs from the reproduced report')
    else:
        write_report(output, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, default=Path('runs/multiblock-readout-20261206/readouts.pt'))
    parser.add_argument('--output', type=Path, default=Path('runs/multiblock-kernel-20261209/audit.json'))
    args = parser.parse_args()
    torch.set_num_threads(1)
    try:
        report = run(args.cache, args.output)
    except (KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(dict(report=str(args.output), rows=report['rows'])))


if __name__ == '__main__':
    main()
