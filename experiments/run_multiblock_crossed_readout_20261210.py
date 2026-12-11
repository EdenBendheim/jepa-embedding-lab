"""Reproduce both prior residual readouts and compare the two crossed settings."""

import argparse
import json
from pathlib import Path

import torch

from experiments.multiblock_color_readout import RGB_SOURCE, VIEWS
from experiments.multiblock_color_readout_scoring import ARMS
from experiments.multiblock_crossed_readout import HEADS, PROJECTIONS
from experiments.multiblock_crossed_readout_summary import compare_crossed_readouts
from experiments.multiblock_kernel_scoring import compare_kernel_readouts
from experiments.multiblock_regional_residual_scoring import compare_regional_residuals
from experiments.run_multiblock_kernel_20261209 import PROTOCOL as KERNEL_PROTOCOL, RESIDUAL_PROTOCOL
from experiments.run_multiblock_readout_20261206 import load_declaration as load_readout
from experiments.run_multiblock_residual_20261207 import read_panel
from jepa_lab.analysis.spatial_evaluation import stratified_folds
from jepa_lab.compare import write_report
from jepa_lab.objective_run import file_sha
from jepa_lab.variants.multiblock_train import _digest


HERE = Path(__file__).resolve().parent
PROTOCOL = HERE / 'multiblock-crossed-readout-protocol-20261210.json'


def verify_diagonals(views, quadratic, kernel):
    """Verify both predecessor cells, down to paired error counts by class."""
    for view in VIEWS:
        q = quadratic[view]
        k = kernel[view]
        original_columns = views[view]['cells']['quadratic']['quadratic_columns']
        original_kernel = views[view]['cells']['rbf']['additive_kernel']
        if (original_columns['vs_rgb'] != {source: row['combined_vs_rgb'] for source, row in q['sources'].items()}
                or original_columns['vs_matched_random'] != q['combined_vs_matched_random']
                or views[view]['color_correct']['quadratic_columns'] != q['linear_to_quadratic_rgb']['candidate_correct']):
            raise ValueError(f'December 7 quadratic readout differs on {view}')
        if (original_kernel['vs_rgb'] != k['combined_vs_rbf_rgb']
                or original_kernel['vs_matched_random'] != k['combined_vs_matched_random']
                or views[view]['color_correct']['additive_kernel'] != k['linear_to_rbf_rgb']['candidate_correct']):
            raise ValueError(f'December 9 kernel readout differs on {view}')


def run(cache, output):
    protocol = json.loads(PROTOCOL.read_text())
    if (protocol['version'] != 1 or protocol['views'] != list(VIEWS)
            or protocol['projections'] != list(PROJECTIONS) or protocol['heads'] != list(HEADS)):
        raise ValueError('Use the declared views, projections, and class heads')
    if any(file_sha(HERE / name) != sha for name, sha in protocol['experiment_files'].items()):
        raise ValueError('Pinned experiment source differs')
    residual = json.loads(RESIDUAL_PROTOCOL.read_text())
    kernel = json.loads(KERNEL_PROTOCOL.read_text())
    _, pilot, _ = load_readout()
    settings = {name: protocol[name] for name in ('projection_alpha', 'classifier_alpha')}
    if (settings['classifier_alpha'] != pilot['ridge_alpha']
            or any(settings[name] != parent[name] for name in settings for parent in (residual, kernel))):
        raise ValueError('Use the same penalties as both predecessor experiments')

    widths = {f'{seed}/{arm}': 4 * pilot['config']['embedding_dim']
              for seed in pilot['seeds'] for arm in ARMS} | {RGB_SOURCE: 24}
    expected = {f'{name}/{view}': width for name, width in widths.items() for view in VIEWS}
    labels, panel = read_panel(cache, residual, expected)
    folds = stratified_folds(labels, folds=pilot['folds'], seed=pilot['fold_seed'])
    if _digest(folds.tolist()) != residual['readout_identity']['folds_sha256']:
        raise ValueError('Classifier folds differ from the verified readout')
    arguments = (panel, labels, folds, pilot['seeds'])
    views = compare_crossed_readouts(*arguments, **settings)
    quadratic = compare_regional_residuals(*arguments, **settings)
    kernel = compare_kernel_readouts(*arguments, **settings)
    verify_diagonals(views, quadratic, kernel)

    report = dict(protocol_sha256=file_sha(PROTOCOL), readout_identity=residual['readout_identity'],
                  features_sha256=residual['features_sha256'], rows=len(labels), partition='train',
                  diagonals_reproduced=True, **settings, views=views)
    if output.exists():
        if json.loads(output.read_text()) != report:
            raise ValueError('Existing output differs from the reproduced report')
    else:
        write_report(output, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, default=Path('runs/multiblock-readout-20261206/readouts.pt'))
    parser.add_argument('--output', type=Path, default=Path('runs/multiblock-crossed-readout-20261210/audit.json'))
    args = parser.parse_args()
    torch.set_num_threads(1)
    try:
        report = run(args.cache, args.output)
    except (KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(dict(report=str(args.output), rows=report['rows'],
                          diagonals_reproduced=report['diagonals_reproduced'])))


if __name__ == '__main__':
    main()
