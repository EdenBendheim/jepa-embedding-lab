"""Measure an additive encoder correction on fixed low-level scores."""

import json
from pathlib import Path

import torch

from experiments.immutable_report import publish_report
from experiments.multiblock_edge_comparison import encoder_sources
from experiments.multiblock_edge_heads import EdgeFoldHeads
from experiments.multiblock_patch_distribution_panel import distribution_parser, verify_destination
from experiments.multiblock_patch_edge_scoring import RGB_INTERIOR
from experiments.multiblock_score_correction import fit_score_correction
from experiments.run_multiblock_head_ablation_20261221 import load_verified_panel
from experiments.run_multiblock_patch_controls_20261216 import FULL
from experiments.run_multiblock_patch_transfer_20261215 import compare_additions
from jepa_lab.analysis.spatial_cache import tensor_sha
from jepa_lab.objective_run import file_sha
from jepa_lab.probe_artifacts import STATE_FIELDS
from jepa_lab.ridge import RidgeConfig


HERE = Path(__file__).parent
OUTPUT = Path('runs/multiblock-score-correction-20261221/correction.json')
PENALTIES = (.1, 6.4)


def recipe():
    files = ('MULTIBLOCK-SCORE-CORRECTION-2026-12-21-PROTOCOL.md',
             'multiblock_score_correction.py', 'run_multiblock_head_ablation_20261221.py',
             'run_multiblock_patch_transfer_20261215.py', 'multiblock_edge_heads.py',
             'run_multiblock_score_correction_20261221.py')
    return dict(files={name: file_sha(HERE / name) for name in files},
                torch=str(torch.__version__), cpu_threads=torch.get_num_threads())


def evaluate(args):
    panel = load_verified_panel(args)
    sources = encoder_sources(panel.seeds)
    key = f'{FULL}/original'
    control_heads = EdgeFoldHeads(args.directory / 'control-heads', panel.controls, panel.labels, panel.folds,
                                  panel.control_report['identity'], replay=True)
    baseline = panel.controls[key]
    candidates, states = {}, {}
    for alpha in PENALTIES:
        config = RidgeConfig(alpha)
        predictions = {view: {source: torch.empty_like(panel.labels) for source in sources}
                       for view in panel.views}
        for fold in panel.folds.unique().tolist():
            held = panel.folds == fold
            y_fit = panel.labels[~held]
            head = control_heads(key, fold, baseline[~held], y_fit, panel.config)
            fitting_scores = head.logits(baseline[~held])
            held_scores = head.logits(baseline[held])
            if not torch.equal(held_scores.argmax(1), panel.control[held]):
                raise ValueError('Control head does not reproduce its held-fold decisions')
            for source in sources:
                correction = fit_score_correction(panel.encoders[f'{source}/original'][~held], y_fit,
                                                  fitting_scores, config)
                states[f'{alpha}/{source}/fold{fold}'] = {
                    field: tensor_sha(getattr(correction, field)) for field in STATE_FIELDS
                }
                for view, candidates_by_source in predictions.items():
                    scores = held_scores + correction.logits(panel.encoders[f'{source}/{view}'][held])
                    candidates_by_source[source][held] = scores.argmax(1)

        comparisons = {}
        for view, rows in predictions.items():
            result = compare_additions(panel.labels, rows | {RGB_INTERIOR: panel.control}, panel.seeds)
            result['vs_full_control'] = result.pop('vs_within_patch')
            comparisons[view] = result
        candidates[str(alpha)] = comparisons

    states_expected = {name: sha for name, sha in panel.control_report['control_heads'].items()
                       if name.startswith(key + '/fold')}
    if control_heads.states != states_expected or control_heads.fitted:
        raise ValueError('Original low-level classifier states differ from the archive')
    return dict(rows=len(panel.labels), control_accuracy=panel.prior['control_accuracy'],
                main_views=list(panel.views), seeds=panel.seeds, candidates=candidates,
                correction_states=states, control_states=control_heads.states, recipe=recipe())


def main():
    cli = distribution_parser()
    cli.description = __doc__
    cli.add_argument('--output', default=OUTPUT, type=Path)
    cli.add_argument('--verify', action='store_true')
    args = cli.parse_args()
    torch.set_num_threads(1)
    try:
        verify_destination(args)
        if args.verify:
            previous = json.loads(args.output.read_text())
            if previous.get('recipe') != recipe():
                raise ValueError('The correction recipe or runtime changed')
        result = evaluate(args)
        publish_report(args.output, result, verify=args.verify)
        print(json.dumps(dict(output=str(args.output), rows=result['rows'],
                              fitted=len(result['correction_states']), verified=args.verify)))
    except (KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
        cli.error(str(exc))


if __name__ == '__main__':
    main()
