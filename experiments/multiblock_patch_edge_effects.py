"""Summarize the same paired comparisons across a fixed set of patch shuffles."""

from statistics import mean

from experiments.multiblock_color_readout import RGB_SOURCE
from experiments.multiblock_edge_scoring import RGB_EDGES
from experiments.multiblock_patch_edge_panel import view_names
from experiments.multiblock_patch_edge_scoring import READOUTS, RGB_BOUNDARY, RGB_INTERIOR, RGB_SPLIT
from experiments.multiblock_spatial_scoring import _pair


PAIRS = {
    'interior_vs_rgb': (RGB_SOURCE, RGB_INTERIOR),
    'boundary_vs_rgb': (RGB_SOURCE, RGB_BOUNDARY),
    'pooled_vs_rgb': (RGB_SOURCE, RGB_EDGES),
    'add_boundary_to_interior': (RGB_INTERIOR, RGB_SPLIT),
    'add_interior_to_boundary': (RGB_BOUNDARY, RGB_SPLIT),
    'split_vs_pooled': (RGB_EDGES, RGB_SPLIT),
}


def _spread(counts, rows):
    return dict(min_net=min(counts), max_net=max(counts),
                mean_accuracy_delta=mean(counts)/rows)


def summarize_patch_effects(labels, predictions, seeds):
    """Pair per-view decisions and describe sensitivity to the declared permutations."""
    def compare(pick):
        return {name: _pair(labels, pick(predictions[before]), pick(predictions[after]))
                for name, (before, after) in PAIRS.items()}

    views = view_names(seeds)[1:]
    original = compare(lambda values: values['original'])
    shuffled = {mode: {view: compare(lambda values: values[view][mode]) for view in views}
                for mode in ('transfer', 'refit')}
    summaries = {
        mode: {name: _spread([pairs[name]['recovered'] - pairs[name]['regressed']
                             for pairs in shuffled[mode].values()], len(labels))
               for name in PAIRS}
        for mode in shuffled
    }
    transfer_change = {}
    for source in READOUTS:
        predictions_by_view = predictions[source]
        original_predictions = predictions_by_view['original']
        paired = [_pair(labels, original_predictions, predictions_by_view[view]['transfer']) for view in views]
        transfer_change[source] = _spread([row['recovered'] - row['regressed'] for row in paired], len(labels))
    return dict(original=original, shuffled=shuffled, across_shuffle_effects=summaries,
                original_head_transfer_change=transfer_change)
